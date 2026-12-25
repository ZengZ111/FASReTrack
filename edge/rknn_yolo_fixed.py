#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Frozen RK3588 YOLOv8n-INT8 runtime used by the ECCT final evaluator.

Policies kept for reproducibility:
  D0: direct resize 640x640; five-class argmax, then keep class-0 people.
  D1: letterbox 640x640; score the people channel (class 0) directly.
  D2: D1; if the full frame returns no people candidate, run 2x2 tiled
      detection with 20% overlap and apply global NMS.

The formal ECCT held-out test freezes D2 with:
  confidence=0.05, NMS IoU=0.45, overlap=0.20, max_candidates=10.

Returned detections:
  [x1, y1, x2, y2, score] in original-image pixel coordinates.
"""

from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
from rknnlite.api import RKNNLite


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    order = np.argsort(-scores)
    keep: List[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = max(0.0, boxes[i, 2] - boxes[i, 0]) * max(0.0, boxes[i, 3] - boxes[i, 1])
        area_r = (
            np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0])
            * np.maximum(0.0, boxes[rest, 3] - boxes[rest, 1])
        )
        iou = inter / np.maximum(area_i + area_r - inter, 1e-12)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def _letterbox(img: np.ndarray, size: int):
    h, w = img.shape[:2]
    ratio = min(size / float(w), size / float(h))
    nw, nh = int(round(w * ratio)), int(round(h * ratio))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = size - nw, size - nh
    left, top = dw // 2, dh // 2
    right, bottom = dw - left, dh - top
    out = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    return out, float(ratio), (left, top)


def _decode_feature_maps(outputs, imgsz: int, num_classes: int):
    boxes_by_shape = {}
    cls_by_shape = {}
    for out in outputs:
        if out is None:
            continue
        arr = np.asarray(out)
        if arr.ndim != 4:
            continue
        if arr.shape[1] in (64, num_classes):
            t = arr
            channels = arr.shape[1]
        elif arr.shape[-1] in (64, num_classes):
            t = arr.transpose(0, 3, 1, 2)
            channels = t.shape[1]
        else:
            continue
        key = (t.shape[2], t.shape[3])
        if channels == 64:
            boxes_by_shape[key] = t
        else:
            cls_by_shape[key] = t

    common = sorted(set(boxes_by_shape) & set(cls_by_shape), reverse=True)
    if not common:
        raise RuntimeError("Could not pair RKNN box/class feature maps")

    proj = np.arange(16, dtype=np.float32)
    all_boxes, all_cls = [], []
    for h, w in common:
        bf = boxes_by_shape[(h, w)]
        cf = cls_by_shape[(h, w)]
        stride = imgsz / float(h)

        xv, yv = np.meshgrid(
            np.arange(w, dtype=np.float32),
            np.arange(h, dtype=np.float32),
        )
        grid = np.stack([xv, yv], -1).reshape(-1, 2)

        box_flat = bf.reshape(64, -1).T.astype(np.float32, copy=False)
        cls_flat = cf.reshape(num_classes, -1).T.astype(np.float32, copy=False)

        logits = box_flat.reshape(-1, 4, 16)
        logits = logits - logits.max(axis=2, keepdims=True)
        probs = np.exp(logits)
        probs /= np.maximum(probs.sum(axis=2, keepdims=True), 1e-12)
        dist = (probs * proj).sum(axis=2)

        x1 = (grid[:, 0] + 0.5 - dist[:, 0]) * stride
        y1 = (grid[:, 1] + 0.5 - dist[:, 1]) * stride
        x2 = (grid[:, 0] + 0.5 + dist[:, 2]) * stride
        y2 = (grid[:, 1] + 0.5 + dist[:, 3]) * stride

        all_boxes.append(np.stack([x1, y1, x2, y2], axis=1))
        all_cls.append(cls_flat)

    return np.concatenate(all_boxes, 0), np.concatenate(all_cls, 0)


def _select_person_channel(
    boxes: np.ndarray,
    cls: np.ndarray,
    conf: float,
    nms_iou: float,
    person_class: int,
    max_det: int,
):
    scores = cls[:, person_class]
    mask = scores >= conf
    boxes = boxes[mask]
    scores = scores[mask]
    keep = _nms_xyxy(boxes, scores, nms_iou)
    if max_det > 0:
        keep = keep[:max_det]
    return boxes[keep], scores[keep]


def _select_argmax_person(
    boxes: np.ndarray,
    cls: np.ndarray,
    conf: float,
    nms_iou: float,
    person_class: int,
    max_det: int,
):
    max_scores = cls.max(axis=1)
    class_ids = cls.argmax(axis=1)
    mask = (max_scores >= conf) & (class_ids == person_class)
    boxes = boxes[mask]
    scores = max_scores[mask]
    keep = _nms_xyxy(boxes, scores, nms_iou)
    if max_det > 0:
        keep = keep[:max_det]
    return boxes[keep], scores[keep]


def _map_direct_resize_back(boxes: np.ndarray, orig_shape, imgsz: int):
    if len(boxes) == 0:
        return boxes.reshape(0, 4)
    h, w = orig_shape[:2]
    out = boxes.astype(np.float32, copy=True)
    out[:, [0, 2]] *= w / float(imgsz)
    out[:, [1, 3]] *= h / float(imgsz)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, w)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, h)
    return out


def _map_letterbox_back(boxes: np.ndarray, orig_shape, ratio: float, pad: Tuple[int, int]):
    if len(boxes) == 0:
        return boxes.reshape(0, 4)
    h, w = orig_shape[:2]
    px, py = pad
    out = boxes.astype(np.float32, copy=True)
    out[:, [0, 2]] = (out[:, [0, 2]] - px) / ratio
    out[:, [1, 3]] = (out[:, [1, 3]] - py) / ratio
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, w)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, h)
    return out


def _tile_bounds(length: int, overlap: float):
    tile = int(math.ceil(length / max(2.0 - overlap, 1e-6)))
    tile = min(length, max(1, tile))
    return (0, tile), (max(0, length - tile), length)


def _make_2x2_tiles(img: np.ndarray, overlap: float):
    h, w = img.shape[:2]
    xs = _tile_bounds(w, overlap)
    ys = _tile_bounds(h, overlap)
    for y1, y2 in ys:
        for x1, x2 in xs:
            yield img[y1:y2, x1:x2], (x1, y1, x2, y2)


class RKNNYOLO:
    def __init__(
        self,
        model_path: str,
        conf_thres: float = 0.05,
        iou_thres: float = 0.45,
        imgsz: int = 640,
        num_classes: int = 5,
        person_class: int = 0,
        max_det: int = 10,
        slice_overlap: float = 0.20,
        device_id=None,
    ):
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.imgsz = int(imgsz)
        self.num_classes = int(num_classes)
        self.person_class = int(person_class)
        self.max_det = int(max_det)
        self.slice_overlap = float(slice_overlap)

        self.rknn = RKNNLite()
        if self.rknn.load_rknn(str(model_path)) != 0:
            raise RuntimeError(f"Failed to load RKNN model: {model_path}")
        if self.rknn.init_runtime(
            device_id=device_id,
            core_mask=RKNNLite.NPU_CORE_0_1_2,
        ) != 0:
            raise RuntimeError("Failed to initialize RKNN runtime")

    def _infer(self, input_data: np.ndarray):
        return self.rknn.inference(inputs=[input_data])

    def _infer_direct_resize(self, img: np.ndarray, conf: float):
        t0 = time.perf_counter()
        resized = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        x = np.ascontiguousarray(np.expand_dims(rgb.astype(np.uint8), 0))
        t1 = time.perf_counter()
        outputs = self._infer(x)
        t2 = time.perf_counter()
        raw_boxes, raw_cls = _decode_feature_maps(outputs, self.imgsz, self.num_classes)
        boxes, scores = _select_argmax_person(
            raw_boxes, raw_cls, conf, self.iou_thres,
            self.person_class, self.max_det,
        )
        boxes = _map_direct_resize_back(boxes, img.shape, self.imgsz)
        t3 = time.perf_counter()
        return boxes, scores, {
            "preprocess_ms": (t1 - t0) * 1000.0,
            "inference_ms": (t2 - t1) * 1000.0,
            "postprocess_ms": (t3 - t2) * 1000.0,
            "total_ms": (t3 - t0) * 1000.0,
        }

    def _infer_letterbox(self, img: np.ndarray, conf: float):
        t0 = time.perf_counter()
        lb, ratio, pad = _letterbox(img, self.imgsz)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        x = np.ascontiguousarray(np.expand_dims(rgb.astype(np.uint8), 0))
        t1 = time.perf_counter()
        outputs = self._infer(x)
        t2 = time.perf_counter()
        raw_boxes, raw_cls = _decode_feature_maps(outputs, self.imgsz, self.num_classes)
        boxes, scores = _select_person_channel(
            raw_boxes, raw_cls, conf, self.iou_thres,
            self.person_class, self.max_det,
        )
        boxes = _map_letterbox_back(boxes, img.shape, ratio, pad)
        t3 = time.perf_counter()
        return boxes, scores, {
            "preprocess_ms": (t1 - t0) * 1000.0,
            "inference_ms": (t2 - t1) * 1000.0,
            "postprocess_ms": (t3 - t2) * 1000.0,
            "total_ms": (t3 - t0) * 1000.0,
        }

    @staticmethod
    def _format(boxes, scores):
        return [
            [float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s)]
            for b, s in zip(boxes, scores)
        ]

    def detect_d0(self, img: np.ndarray, conf_thres: Optional[float] = None,
                  return_timing: bool = False):
        conf = self.conf_thres if conf_thres is None else float(conf_thres)
        boxes, scores, timing = self._infer_direct_resize(img, conf)
        dets = self._format(boxes, scores)
        if return_timing:
            timing = dict(timing)
            timing.update({"sliced": False, "npu_calls": 1})
            return dets, timing
        return dets

    def detect_d1(self, img: np.ndarray, conf_thres: Optional[float] = None,
                  return_timing: bool = False):
        conf = self.conf_thres if conf_thres is None else float(conf_thres)
        boxes, scores, timing = self._infer_letterbox(img, conf)
        dets = self._format(boxes, scores)
        if return_timing:
            timing = dict(timing)
            timing.update({"sliced": False, "npu_calls": 1})
            return dets, timing
        return dets

    def detect_d2(
        self,
        img: np.ndarray,
        conf_thres: Optional[float] = None,
        overlap: Optional[float] = None,
        return_timing: bool = False,
    ):
        conf = self.conf_thres if conf_thres is None else float(conf_thres)
        overlap = self.slice_overlap if overlap is None else float(overlap)

        full_boxes, full_scores, timing = self._infer_letterbox(img, conf)
        if len(full_boxes) > 0:
            dets = self._format(full_boxes, full_scores)
            if return_timing:
                timing = dict(timing)
                timing.update({"sliced": False, "npu_calls": 1})
                return dets, timing
            return dets

        all_boxes, all_scores = [], []
        total_pre = timing["preprocess_ms"]
        total_inf = timing["inference_ms"]
        total_post = timing["postprocess_ms"]
        total_ms = timing["total_ms"]
        npu_calls = 1

        for tile_img, (tx1, ty1, _, _) in _make_2x2_tiles(img, overlap):
            boxes, scores, t = self._infer_letterbox(tile_img, conf)
            npu_calls += 1
            total_pre += t["preprocess_ms"]
            total_inf += t["inference_ms"]
            total_post += t["postprocess_ms"]
            total_ms += t["total_ms"]
            if len(boxes):
                mapped = boxes.copy()
                mapped[:, [0, 2]] += tx1
                mapped[:, [1, 3]] += ty1
                all_boxes.append(mapped)
                all_scores.append(scores)

        if all_boxes:
            boxes = np.concatenate(all_boxes, axis=0)
            scores = np.concatenate(all_scores, axis=0)
            keep = _nms_xyxy(boxes, scores, self.iou_thres)
            if self.max_det > 0:
                keep = keep[:self.max_det]
            boxes = boxes[keep]
            scores = scores[keep]
            dets = self._format(boxes, scores)
        else:
            dets = []

        if return_timing:
            return dets, {
                "preprocess_ms": total_pre,
                "inference_ms": total_inf,
                "postprocess_ms": total_post,
                "total_ms": total_ms,
                "sliced": True,
                "npu_calls": npu_calls,
            }
        return dets

    def detect(self, img: np.ndarray):
        """Formal ECCT alias: D2 only."""
        return self.detect_d2(img)

    def release(self):
        self.rknn.release()
