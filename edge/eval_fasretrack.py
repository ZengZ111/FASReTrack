#!/usr/bin/env python3
# ECCT weak-network evaluator (derived from frozen no-GT score070 evaluator)
"""ECCT-only RK3588 evaluator for the CanoECCT-60 development/test protocol.

CloudTrack requests are routed through the same failure-aware RPC wrapper used by ECCT,
so socket timeouts are recorded instead of crashing the whole experiment.

Use ``--b0_trace_dir`` to activate the guarded export protocol. The command
then accepts only the frozen 12-sequence development split and writes one
ordered JSONL record per natural frame, followed by a SHA-256 run manifest.
The original evaluation modes remain available when this option is omitted.
"""
import os
import sys
import time
import json
import hashlib
import csv
import cv2
import numpy as np
import argparse
import socket
from loguru import logger
from pathlib import Path

# Preserve original board model/tracker dependencies.
sys.path.append(str(Path(__file__).resolve().parent.parent))

from rknn_yolo_fixed import RKNNYOLO
from rknn_tracker import RKNNTracker
from rknn_client_ecct_weaknet_v2 import VLMClient
from kalman_tracker import KalmanBoxTracker
# Use frozen, verified S4 selected implementation on RK3588.
from importlib.util import spec_from_file_location, module_from_spec
_fusion_file = Path(__file__).resolve().parent / "fusion.py"
if hashlib.sha256(_fusion_file.read_bytes()).hexdigest() != "a7ce035b0c6c0cd7b4d4ec053f521536b6776c8e0884244e7776e9c3788ab7a0":
    raise RuntimeError("S4 fusion source hash mismatch")
_spec = spec_from_file_location("s9_frozen_fusion", str(_fusion_file))
_fusion = module_from_spec(_spec)
_spec.loader.exec_module(_fusion)
_WEIGHTED = os.getenv("S9_WEIGHTED") == "1"


# Step-4 formal B0 trace protocol. These IDs are frozen by
# canoecct60_split.json (seed=20260909); never re-sample them from results.
B0_TRACE_SCHEMA_VERSION = 1
B0_SCORE_THRESHOLD = 0.70
B0_KALMAN_FACTOR = 4.0
B0_ANOMALY_FRAMES = 4
B0_FORMAL_DEVELOPMENT_IDS = (
    "dtb70__BMX2",
    "dtb70__ManRunning1",
    "dtb70__MountainBike6",
    "dtb70__SUP4",
    "dtb70__Wakeboarding1",
    "uav123__person22",
    "uav123__person3",
    "uav123__person4",
    "uav123__person9",
    "uav123__wakeboard8",
    "uav123__wakeboard9",
    "uav20l__person20",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_jsonl_atomic(path, records):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temporary, path)

# ================== 辅助函数 ==================
def resolve_manifest_sequences(data_root, manifest_path, split):
    """
    Resolve CanoECCT-60 v2 manifest.

    Supports:
      data_root=/workspace/datasets/CanoECCT-60
    or
      data_root=/workspace/datasets/CanoECCT-60/sequences
    """

    data_root = Path(data_root).resolve()
    manifest_path = Path(manifest_path).resolve()

    with manifest_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        manifest = json.load(f)

    if split not in ("development", "test"):
        raise ValueError(
            f"Unsupported split: {split}"
        )

    sequence_ids = manifest.get(split, [])

    if not sequence_ids:
        raise RuntimeError(
            f"No sequences in split '{split}'"
        )

    # Determine dataset root and sequence root.
    if (data_root / "sequences").is_dir():
        dataset_root = data_root
        sequence_root = data_root / "sequences"
    elif data_root.name == "sequences":
        sequence_root = data_root
        dataset_root = data_root.parent
    else:
        sequence_root = data_root
        dataset_root = data_root.parent

    metadata = manifest.get(
        "sequences",
        {},
    )

    resolved = []

    for sequence_id in sequence_ids:

        info = metadata.get(
            sequence_id,
            {},
        )

        rel = info.get(
            "relative_path"
        )

        candidates = []

        if rel:
            rel_path = Path(rel)

            # manifest relative to dataset root
            candidates.append(
                dataset_root / rel_path
            )

            # fallback using only directory basename
            candidates.append(
                sequence_root
                / rel_path.name
            )

        # Additional conservative fallbacks.
        candidates.extend(
            [
                sequence_root / sequence_id,
                sequence_root
                / sequence_id.replace(
                    "__",
                    "_",
                    1,
                ),
            ]
        )

        seq_path = None

        for p in candidates:
            if (
                p.is_dir()
                and (p / "color").is_dir()
                and (p / "groundtruth.txt").exists()
            ):
                seq_path = p.resolve()
                break

        if seq_path is None:
            raise FileNotFoundError(
                f"Cannot resolve sequence "
                f"{sequence_id!r}; "
                f"tried: "
                + ", ".join(
                    str(p)
                    for p in candidates
                )
            )

        resolved.append(
            (
                sequence_id,
                seq_path,
                info,
            )
        )

    return (
        manifest,
        resolved,
    )

def xywh_to_xyxy(box):
    x, y, w, h = box
    return [float(x), float(y), float(x + w), float(y + h)]

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

def normalize_bbox(bbox, h, w):
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, w - 1))
    x2 = max(x1 + 1, min(x2, w))
    y1 = max(0, min(y1, h - 1))
    y2 = max(y1 + 1, min(y2, h))
    return [float(x1), float(y1), float(x2), float(y2)]

def target_size_group(area_ratio):
    if area_ratio < 0.0001:
        return "ultra-tiny"
    if area_ratio < 0.0005:
        return "tiny"
    if area_ratio < 0.0025:
        return "small"
    return "normal"

def select_best_candidate(candidates, last_bbox, img_shape):
    if not candidates:
        return None
    H, W = img_shape[:2]
    if last_bbox is None:
        return max(candidates, key=lambda x: x[4])[:4]
    best = None
    best_cost = float('inf')
    for (x1, y1, x2, y2, conf) in candidates:
        iou = compute_iou([x1, y1, x2, y2], last_bbox)
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        lcx = (last_bbox[0] + last_bbox[2]) / 2
        lcy = (last_bbox[1] + last_bbox[3]) / 2
        dist = np.hypot(cx - lcx, cy - lcy) / max(H, W)
        cost = 0.4 * (1 - iou) + 0.3 * dist + 0.3 * (1 - conf)
        if cost < best_cost:
            best_cost = cost
            best = (x1, y1, x2, y2)
    return best

def read_groundtruth(seq_dir):
    gt_path = os.path.join(seq_dir, "groundtruth.txt")
    if not os.path.exists(gt_path):
        logger.warning(f"groundtruth.txt not found in {seq_dir}")
        return []
    boxes = []
    with open(gt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = list(map(float, line.split(',')))
            if len(parts) == 4:
                x, y, w, h = parts
                if any(np.isnan(value) for value in parts) or w <= 0 or h <= 0:
                    boxes.append([np.nan, np.nan, np.nan, np.nan])
                else:
                    # OTB/UAV ground truth uses one-based MATLAB xywh.
                    boxes.append([x - 1.0, y - 1.0, x + w - 1.0, y + h - 1.0])
            elif len(parts) == 8:
                xs = parts[0::2]
                ys = parts[1::2]
                x1, x2 = min(xs) - 1.0, max(xs) - 1.0
                y1, y2 = min(ys) - 1.0, max(ys) - 1.0
                boxes.append([x1, y1, x2, y2])
            else:
                logger.warning(f"Unknown GT format in {gt_path}")
    return boxes

def read_language_prompt(seq_dir):
    lang_path = os.path.join(seq_dir, "language.txt")
    if not os.path.exists(lang_path):
        return "object"
    with open(lang_path, 'r') as f:
        lines = f.readlines()
        if lines:
            return lines[0].strip()
    return "object"

# ================== 单序列评估类 ==================
class SingleSequenceEvaluator:
    def __init__(self, seq_path, text_prompt, pc_ip,
                 yolo_model_path, tracker_model_paths,
                 score_threshold=0.3, overscan=50,
                 max_frames=None,
                 kalman_factor=2.5, anomaly_frames=2,
                 mode='ours', fallback_category=None, disable_fallback=False,
                 save_video=False, video_output_dir="/workspace",
                 cano_encoder_onnx=None,
                 cano_model_id="MobileCLIP2-S0-OpenCLIP",
                 cano_score_threshold=0.25, cano_margin_threshold=0.05,
                 cano_pixel_score_threshold=-1.0,
                 cano_pixel_margin_threshold=0.0,
                 cano_pixel_policy="adaptive", cano_pixel_top_k=2,
                 cano_disable_pixel_fallback=False, network_timeout=5.0,
                 cano_event_log_dir=None, cano_image_size=256,
                 event_recovery_window=30, init_from_gt=False,
                 frame_log_dir=None, b0_trace_dir=None, trigger_policy=None,
                 sequence_id=None, dataset_source=None,
                 yolo_conf_threshold=0.10, yolo_nms_iou=0.45,
                 max_candidates=10, degradation_policy="safe_defer",
                 detector_policy="D1", weaknet_resilience=False,
                 transport_probe_timeout=1.0, network_probe_interval=30):
        self.seq_path = seq_path
        self.sequence_id = sequence_id or os.path.basename(seq_path)
        self.dataset_source = dataset_source or (
            self.sequence_id.split("__", 1)[0]
            if "__" in self.sequence_id else None
        )
        self.text_prompt = text_prompt
        self.score_threshold = score_threshold
        self.overscan = overscan
        self.max_frames = max_frames
        self.kalman_factor = kalman_factor
        self.anomaly_frames = anomaly_frames
        self.mode = mode
        self.fallback_category = fallback_category
        self.disable_fallback = disable_fallback

        # 根据模式设置标志
        self.cloudtrack_mode = (mode == 'cloudtrack')
        # Clean ablation: keep ECCT's dual trigger, but replace edge D2 candidate
        # screening with CloudTrack-style full-frame cloud re-detection.
        self.fullframe_dual_mode = (mode == 'fullframe_dual')
        self.fullframe_recovery_mode = self.cloudtrack_mode or self.fullframe_dual_mode
        self.edge_only_mode = (mode == 'edge_only')
        self.event_bank_mode = False  # disabled in ECCT-only final evaluator
        self.cloud_only_mode = (mode == 'cloud_only')
        self.no_reid_mode = (mode == 'no_reid')
        # no-GT protocol:
        # - edge_only has no semantic capability and remains fully local;
        # - no_reid STILL uses the same ECCT semantic initialization as Full ECCT,
        #   then disables every later re-acquisition trigger.
        self.local_baseline_mode = self.edge_only_mode or self.event_bank_mode
        self.formal_cloud_mode = mode in (
            "ours", "no_anomaly", "no_score", "no_reid", "fullframe_dual"
        )
        self.no_anomaly_mode = (mode == 'no_anomaly')
        self.no_score_mode = (mode == 'no_score')
        self.canoecct_mode = False  # disabled in ECCT-only final evaluator
        self.qwen_all_pixel_mode = False  # disabled in ECCT-only final evaluator

        self.cano_model_id = cano_model_id
        self.cano_score_threshold = cano_score_threshold
        self.cano_margin_threshold = cano_margin_threshold
        if cano_disable_pixel_fallback:
            cano_pixel_policy = "never"
        if cano_pixel_policy not in ("adaptive", "always", "never"):
            raise ValueError("cano_pixel_policy must be adaptive, always, or never")
        self.cano_pixel_score_threshold = float(cano_pixel_score_threshold)
        self.cano_pixel_margin_threshold = float(cano_pixel_margin_threshold)
        self.cano_pixel_policy = cano_pixel_policy
        self.cano_pixel_top_k = int(cano_pixel_top_k)
        self.cano_disable_pixel_fallback = cano_pixel_policy == "never"
        self.cano_event_log_dir = cano_event_log_dir
        self.cano_events = []
        self.event_recovery_window = int(event_recovery_window)
        self.yolo_conf_threshold = float(yolo_conf_threshold)
        self.yolo_nms_iou = float(yolo_nms_iou)
        self.max_candidates = int(max_candidates)
        if not 0.0 <= self.yolo_conf_threshold <= 1.0:
            raise ValueError("yolo_conf_threshold must be in [0, 1]")
        if not 0.0 <= self.yolo_nms_iou <= 1.0:
            raise ValueError("yolo_nms_iou must be in [0, 1]")
        if self.max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
        self.detector_policy = str(detector_policy).upper()
        if self.detector_policy not in ("D0", "D1", "D2"):
            raise ValueError("detector_policy must be D0, D1, or D2")
        if degradation_policy not in ("safe_defer", "yolo_reinit"):
            raise ValueError("degradation_policy must be safe_defer or yolo_reinit")
        self.degradation_policy = degradation_policy
        # Weak-network experiment only: allow formal ECCT to gracefully degrade
        # instead of aborting on RPC/socket failures. Keep False for the frozen
        # healthy-network ablation protocol.
        self.weaknet_resilience = bool(weaknet_resilience)
        self.pc_ip = str(pc_ip)
        self.pc_port = 9999
        self.transport_probe_timeout = float(transport_probe_timeout)
        self.network_probe_interval = int(network_probe_interval)
        if self.transport_probe_timeout <= 0:
            raise ValueError("transport_probe_timeout must be > 0")
        if self.network_probe_interval <= 0:
            raise ValueError("network_probe_interval must be > 0")
        self.event_window_remaining = 0
        self.previous_gt_iou = None
        self.pre_recovery_iou = None
        self.recorded_event_frames = set()
        self.last_detection_frame_index = None
        self.last_detections = None
        self.init_from_gt = bool(init_from_gt)
        if trigger_policy is None:
            if self.no_anomaly_mode:
                trigger_policy = "confidence"
            elif self.no_score_mode:
                trigger_policy = "kalman"
            elif self.no_reid_mode:
                trigger_policy = "none"
            else:
                trigger_policy = "dual"
        if trigger_policy not in ("dual", "confidence", "kalman", "none"):
            raise ValueError("Invalid trigger_policy")
        self.trigger_policy = trigger_policy
        self.frame_log_dir = frame_log_dir
        self.b0_trace_dir = b0_trace_dir
        self.frame_records = []
        self.current_frame_index = -1
        self.current_track_score = None
        self.current_trigger_reasons = []
        self.current_pre_recovery_iou = None
        self.cano_status_counts = {
            "accepted": 0,
            "ambiguous": 0,
            "incompatible_source_model": 0,
            "other": 0,
        }

        # 加载模型
        self.yolo = RKNNYOLO(
            yolo_model_path,
            conf_thres=self.yolo_conf_threshold,
            iou_thres=self.yolo_nms_iou,
            max_det=self.max_candidates,
        )
        self.tracker = RKNNTracker(*tracker_model_paths)

        self.network_fail_count = 0
        self.network_available = not self.local_baseline_mode
        self.max_failures = 1
        self.probe_counter = 0
        self.probe_interval = self.network_probe_interval
        self.degradation_count = 0
        self.recovery_count = 0
        self.transport_probe_attempts = 0
        self.transport_probe_successes = 0
        self.transport_probe_failures = 0
        self.transport_probe_latency_ms = []

        # Weak-network v2 deliberately separates transport availability from
        # semantic-RPC execution time.  The semantic socket gets a long safety
        # timeout, while health/recovery is decided by a tiny 0x7F gateway probe.
        self.vlm_client = VLMClient(
            pc_ip,
            timeout_seconds=network_timeout,
            connect_timeout_seconds=self.transport_probe_timeout,
        )
        if not self.local_baseline_mode:
            if self.weaknet_resilience and not self._gateway_transport_healthy(log_failure=True):
                self.network_available = False
                self.degradation_count = 1
                logger.warning(
                    "Initial lightweight gateway probe failed; weak-network run "
                    "starts in degraded edge-only state."
                )
            else:
                try:
                    self.vlm_client.connect()
                except Exception as exc:
                    self.network_available = False
                    self.degradation_count = 1
                    self.vlm_client.close()
                    if self.formal_cloud_mode and not self.weaknet_resilience:
                        raise RuntimeError(
                            f"{self.mode} requires a healthy cloud connection in the "
                            f"no-GT ablation protocol; initial gateway connection failed: {exc}"
                        ) from exc
                    logger.warning(
                        f"Initial gateway connection failed: {exc}; "
                        "weak-network run starts in degraded edge-only state."
                    )

        # ECCT final evaluator has no canonical/Qwen encoder dependency.
        # The formal ECCT modes never instantiate an auxiliary image encoder.
        self.canonical_encoder = None

        # 状态
        self.current_bbox = None
        self.last_success_bbox = None
        self.tracker_initialized = False
        self.iou_list = []
        self.pred_boxes = []
        self.re_detection_count = 0
        self.lost_count = 0
        self.actual_frames = 0
        self.start_time = None
        self.total_upload_bytes = 0
        self.total_upload_crops = 0
        self.upload_frames = 0
        self.yolo_time_total = 0.0
        self.yolo_call_count = 0
        self.tracker_time_total = 0.0
        self.tracker_call_count = 0
        self.total_frame_time = 0.0
        self.kalman = None
        self.anomaly_counter = 0

        self.vlm_call_count = 0
        self.total_vlm_time = 0.0
        self.embedding_query_count = 0
        self.embedding_encode_time = 0.0
        self.embedding_payload_bytes = 0
        self.pixel_fallback_count = 0
        self.pixel_fallback_candidates = 0
        self.pixel_fallback_bytes = 0
        self.embedding_latency_ms = []
        self.pixel_latency_ms = []
        self.network_roundtrip_ms = []
        # Formal ECCT paper profiling. These values are measurement-only and
        # never feed back into tracking/recovery decisions.
        self.cloud_profiled_requests = 0
        self.cloud_model_ms = []
        self.cloud_vlm_ms = []
        self.cloud_detector_ms = []
        self.cloud_crop_ms = []
        self.rpc_server_ms = []
        self.pc_cloud_rpc_ms = []
        self.gateway_total_ms = []
        self.edge_gateway_rtt_ms = []
        self.response_download_bytes = 0
        self.semantic_request_candidate_counts = []

        self.gt_boxes = read_groundtruth(seq_path)
        color_dir = os.path.join(seq_path, "color")
        self.image_files = sorted(
            [
                f for f in os.listdir(color_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ],
            key=lambda name: (
                not Path(name).stem.isdigit(),
                int(Path(name).stem) if Path(name).stem.isdigit() else 0,
                name,
            ),
        )
        self.total_available_frames = len(self.image_files)
        if self.total_available_frames != len(self.gt_boxes):
            logger.warning(f"GT length ({len(self.gt_boxes)}) != frames ({self.total_available_frames}) in {seq_path}")

        self.save_video = save_video
        self.video_output_dir = video_output_dir
        if self.save_video:
            os.makedirs(video_output_dir, exist_ok=True)
            video_path = os.path.join(video_output_dir, f"{Path(seq_path).name}.avi")
            self.video_writer = None
            self.video_path = video_path
        else:
            self.video_writer = None

    def _detect_candidates(self, frame):
        """Return the frozen, confidence-sorted person candidate budget."""
        if self.detector_policy == "D0":
            detections = self.yolo.detect_d0(frame)
        elif self.detector_policy == "D2":
            detections = self.yolo.detect_d2(frame)
        else:
            detections = self.yolo.detect_d1(frame)
        return sorted(
            detections,
            key=lambda candidate: float(candidate[4]),
            reverse=True,
        )[: self.max_candidates]

    def _new_semantic_event(self, candidates, semantic_method):
        """Create the common auditable record used by every semantic baseline."""
        event = {
            "schema_version": "ecct-system-event-1.0",
            "event_id": f"{self.sequence_id}__{self.current_frame_index + 1:06d}",
            "sequence_id": self.sequence_id,
            "dataset": self.dataset_source,
            "frame_index": self.current_frame_index,
            "frame_number": self.current_frame_index + 1,
            "semantic_method": semantic_method,
            "target_description": self.text_prompt,
            "candidate_count": len(candidates),
            "candidate_boxes": [
                [float(value) for value in candidate[:5]]
                for candidate in candidates
            ],
            "embedding_bytes": 0,
            "pixel_fallback_bytes": 0,
            "pixel_fallback_used": False,
            "track_score_before_trigger": (
                float(self.current_track_score)
                if self.current_track_score is not None else None
            ),
            "trigger_reasons": list(self.current_trigger_reasons),
            "pre_recovery_iou": (
                float(self.current_pre_recovery_iou)
                if self.current_pre_recovery_iou is not None else None
            ),
        }
        if 0 <= self.current_frame_index < len(self.gt_boxes):
            ground_truth = self.gt_boxes[self.current_frame_index]
            if ground_truth is not None and not np.isnan(ground_truth).any():
                ious = [
                    compute_iou(candidate[:4], ground_truth)
                    for candidate in candidates
                ]
                positives = [i for i, value in enumerate(ious) if value >= 0.5]
                event["ground_truth_box"] = [float(value) for value in ground_truth]
                event["candidate_ious"] = [float(value) for value in ious]
                event["true_candidate_index"] = (
                    max(positives, key=lambda i: ious[i]) if positives else None
                )
                event["no_positive_candidate"] = not positives
        return event

    @staticmethod
    def _candidate_index(candidates, selected_box):
        if selected_box is None:
            return None
        for index, candidate in enumerate(candidates):
            if np.allclose(candidate[:4], selected_box[:4], atol=1e-4):
                return index
        return None

    def _record_degraded_yolo_accept(self, candidates, selected_box):
        """Record the deliberately unsafe no-degradation ablation decision."""
        if self.cano_events and self.cano_events[-1].get("frame_index") == self.current_frame_index:
            event = self.cano_events[-1]
            event["final_decision"] = "degraded_yolo_accept"
        else:
            event = self._new_semantic_event(candidates, "degraded_yolo")
            event["final_decision"] = "degraded_yolo_accept"
            self.cano_events.append(event)
        event["selected_index"] = self._candidate_index(candidates, selected_box)

    def run(self):
        self.start_time = time.time()
        total_available = len(self.image_files)
        if self.max_frames is not None:
            actual_total = min(total_available, self.max_frames)
        else:
            actual_total = total_available

        for idx, img_file in enumerate(self.image_files):
            self.current_frame_index = idx
            frame_start = time.time()
            if idx >= actual_total:
                break
            img_path = os.path.join(self.seq_path, "color", img_file)
            frame = cv2.imread(img_path)
            if frame is None:
                logger.error(f"Cannot read {img_path}")
                continue
            h, w = frame.shape[:2]
            frame_track_score = None
            s4_trace = None
            frame_trigger_reasons = []
            self.current_track_score = None
            self.current_trigger_reasons = frame_trigger_reasons
            self.current_pre_recovery_iou = None

            if idx < len(self.gt_boxes):
                gt = self.gt_boxes[idx]
            else:
                gt = None

            # ---------- 核心处理 ----------
            if idx == 0:
                self._handle_first_frame(frame)
            else:
                if self.tracker_initialized and not self.cloud_only_mode:
                    # 正常跟踪
                    start_tracker = time.time()
                    result = self.tracker.track(frame)
                    self.tracker_time_total += time.time() - start_tracker
                    self.tracker_call_count += 1
                    pred_xywh = result['bbox']
                    track_score = result['score']
                    frame_track_score = float(track_score)
                    self.current_track_score = frame_track_score
                    pred_xyxy = xywh_to_xyxy(pred_xywh)
                    pred_xyxy = normalize_bbox(pred_xyxy, h, w)

                    if gt is not None and not np.isnan(gt).any():
                        self.pre_recovery_iou = compute_iou(pred_xyxy, gt)
                        self.current_pre_recovery_iou = float(self.pre_recovery_iou)
                        if (
                            self.event_bank_mode
                            and self.previous_gt_iou is not None
                            and self.previous_gt_iou >= 0.5
                            and self.pre_recovery_iou < 0.2
                        ):
                            self.event_window_remaining = max(
                                self.event_window_remaining,
                                self.event_recovery_window,
                            )

                    # 卡尔曼
                    is_anomaly = False
                    motion_ratio = 0.0
                    if self.kalman is not None:
                        self.kalman.predict()
                        is_anomaly = self.kalman.is_anomaly(pred_xyxy, threshold_factor=self.kalman_factor)
                        if _WEIGHTED:
                            motion_ratio = _fusion.s4_motion_ratio(self.kalman, pred_xyxy, self.kalman_factor, is_anomaly)
                        _, _ = self.kalman.update(pred_xyxy)

                    # 决策
                    if _WEIGHTED:
                        self.anomaly_counter = self.anomaly_counter + 1 if is_anomaly else 0
                        rc, rm, risk, trigger = _fusion.s4_weighted_decision(track_score, motion_ratio, self.anomaly_counter, self.anomaly_frames, self.score_threshold, .6, .1)
                        s4_trace = dict(confidence_risk=rc, motion_ratio=motion_ratio, motion_risk=rm, anomaly_counter=self.anomaly_counter, fusion_risk=risk, triggered=trigger)
                        if trigger:
                            frame_trigger_reasons.append("weighted_fusion")
                    else:
                        use_score = self.trigger_policy in ("dual", "confidence")
                        use_anomaly = self.trigger_policy in ("dual", "kalman")
                        if self.cloudtrack_mode:
                            use_anomaly = False
                        trigger = False
                        if use_score and track_score < self.score_threshold:
                            trigger = True
                            frame_trigger_reasons.append("low_confidence")
                        if use_anomaly and is_anomaly:
                            self.anomaly_counter += 1
                            if self.anomaly_counter >= self.anomaly_frames:
                                trigger = True
                                frame_trigger_reasons.append("kalman_anomaly")
                        else:
                            if not is_anomaly:
                                self.anomaly_counter = 0

                    if trigger:
                        self.lost_count += 1
                        self._handle_re_detection(frame)
                    else:
                        self.current_bbox = pred_xyxy
                        self.last_success_bbox = self.current_bbox
                        if not is_anomaly:
                            self.anomaly_counter = 0
                else:
                    # 跟踪器未初始化 或 cloud_only模式每帧都调用重检
                    if self.cloud_only_mode:
                        self._handle_re_detection(frame)
                    else:
                        self._handle_re_detection(frame)

            gt_valid = False
            if gt is not None:
                gt_valid = not (np.isnan(gt).any() or (gt[0] == 1 and gt[1] == 1 and gt[2] == 0 and gt[3] == 0))
                if gt_valid:
                    if self.current_bbox is not None:
                        iou = compute_iou(self.current_bbox, gt)
                        self.iou_list.append(iou)
                        self.pred_boxes.append(self.current_bbox)
                    else:
                        self.iou_list.append(0.0)
                        self.pred_boxes.append(None)

            if self.event_bank_mode and self.event_window_remaining > 0:
                self._record_event_bank_frame(frame, gt)
                self.event_window_remaining -= 1
            if gt_valid:
                self.previous_gt_iou = (
                    compute_iou(self.current_bbox, gt)
                    if self.current_bbox is not None else 0.0
                )
            else:
                self.previous_gt_iou = None

            center_error = None
            if gt_valid and self.current_bbox is not None:
                pred_center = (
                    0.5 * (self.current_bbox[0] + self.current_bbox[2]),
                    0.5 * (self.current_bbox[1] + self.current_bbox[3]),
                )
                gt_center = (0.5 * (gt[0] + gt[2]), 0.5 * (gt[1] + gt[3]))
                center_error = float(np.hypot(
                    pred_center[0] - gt_center[0], pred_center[1] - gt_center[1]
                ))
            self.frame_records.append({
                "schema_version": "ecct-frame-1.0",
                "sequence_id": self.sequence_id,
                "frame_index": idx,
                "frame_number": idx + 1,
                "frame_file": img_file,
                "width": w,
                "height": h,
                "gt_valid": bool(gt_valid),
                "ground_truth_box": [float(v) for v in gt] if gt_valid else None,
                "predicted_box": (
                    [float(v) for v in self.current_bbox]
                    if self.current_bbox is not None else None
                ),
                "iou": (
                    float(compute_iou(self.current_bbox, gt))
                    if gt_valid and self.current_bbox is not None else 0.0
                ) if gt_valid else None,
                "center_error_pixels": center_error,
                "track_score": frame_track_score,
                "s4_trigger": s4_trace,
                "trigger_reasons": frame_trigger_reasons,
                "pre_recovery_iou": self.current_pre_recovery_iou,
                "network_available": bool(self.network_available),
            })

            # 保存视频（略，保持原有逻辑不变）
            if self.save_video and frame is not None:
                if self.video_writer is None:
                    h, w = frame.shape[:2]
                    self.video_writer = cv2.VideoWriter(
                        self.video_path,
                        cv2.VideoWriter_fourcc(*'XVID'),
                        30,
                        (w, h)
                    )
                vis_frame = frame.copy()
                if gt is not None and gt_valid:
                    gt_int = [int(c) for c in gt]
                    cv2.rectangle(vis_frame, (gt_int[0], gt_int[1]), (gt_int[2], gt_int[3]), (0, 255, 0), 2)
                    cv2.putText(vis_frame, "GT", (gt_int[0], gt_int[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
                if self.current_bbox is not None:
                    track_int = [int(c) for c in self.current_bbox]
                    cv2.rectangle(vis_frame, (track_int[0], track_int[1]), (track_int[2], track_int[3]), (0, 0, 255), 2)
                    cv2.putText(vis_frame, "Track", (track_int[0], track_int[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
                iou_text = "IoU: N/A"
                if gt is not None and gt_valid and self.current_bbox is not None:
                    iou_val = compute_iou(self.current_bbox, gt)
                    iou_text = f"IoU: {iou_val:.3f}"
                cv2.putText(vis_frame, f"Frame: {idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.putText(vis_frame, iou_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                self.video_writer.write(vis_frame)

            self.actual_frames += 1
            self.total_frame_time += time.time() - frame_start
            if not self.network_available and not self.local_baseline_mode:
                self.probe_counter += 1
                if self.probe_counter >= self.probe_interval:
                    self.probe_counter = 0
                    self._probe_network(frame)
            if idx % 50 == 0:
                logger.info(f"  Frame {idx+1}/{actual_total} done.")

        elapsed = time.time() - self.start_time
        miou = np.mean(self.iou_list) if self.iou_list else 0.0
        fps = self.actual_frames / elapsed if elapsed > 0 else 0
        success_rate = sum(1 for i in self.iou_list if i > 0.5) / len(self.iou_list) if self.iou_list else 0
        success_auc = (
            float(np.mean([
                np.mean(np.asarray(self.iou_list) >= threshold)
                for threshold in np.linspace(0.0, 1.0, 101)
            ])) if self.iou_list else 0.0
        )
        center_errors = [
            row["center_error_pixels"]
            if row["center_error_pixels"] is not None else float("inf")
            for row in self.frame_records if row["gt_valid"]
        ]
        precision_20px = (
            float(np.mean(np.asarray(center_errors) <= 20.0))
            if center_errors else 0.0
        )

        if self.video_writer is not None:
            self.video_writer.release()
            logger.info(f"Video saved to {self.video_path}")

        stats = {
            'seq_name': self.sequence_id,
            'dataset': self.dataset_source,
            'miou': miou,
            'fps': fps,
            'success_rate': success_rate,
            'success_auc': success_auc,
            'precision_20px': precision_20px,
            'total_frames': self.actual_frames,
            'iou_count': len(self.iou_list),
            're_detections': self.re_detection_count,
            'lost_count': self.lost_count,
            'elapsed': elapsed,
            'vlm_calls': self.vlm_call_count,
            'vlm_time': self.total_vlm_time,
            'total_upload_mb': self.total_upload_bytes / (1024 * 1024),
            'avg_upload_per_frame_kb': (self.total_upload_bytes / self.actual_frames) / 1024 if self.actual_frames else 0,
            'avg_crops_per_frame': self.total_upload_crops / self.upload_frames if self.upload_frames else 0,
            'avg_yolo_ms': (self.yolo_time_total / self.yolo_call_count * 1000) if self.yolo_call_count else 0,
            'avg_tracker_ms': (self.tracker_time_total / self.tracker_call_count * 1000) if self.tracker_call_count else 0,
            'avg_vlm_ms': (self.total_vlm_time / self.vlm_call_count * 1000) if self.vlm_call_count else 0,
            'embedding_queries': self.embedding_query_count,
            'embedding_encode_ms': (self.embedding_encode_time / self.embedding_query_count * 1000) if self.embedding_query_count else 0,
            'embedding_payload_bytes': self.embedding_payload_bytes,
            'pixel_fallback_count': self.pixel_fallback_count,
            'pixel_fallback_candidates': self.pixel_fallback_candidates,
            'pixel_fallback_bytes': self.pixel_fallback_bytes,
            'pixel_fallback_rate': (
                self.pixel_fallback_count / self.embedding_query_count
                if self.embedding_query_count else 0
            ),
            'embedding_latency_p50_ms': (
                float(np.percentile(self.embedding_latency_ms, 50))
                if self.embedding_latency_ms else 0
            ),
            'embedding_latency_p95_ms': (
                float(np.percentile(self.embedding_latency_ms, 95))
                if self.embedding_latency_ms else 0
            ),
            'pixel_latency_p50_ms': (
                float(np.percentile(self.pixel_latency_ms, 50))
                if self.pixel_latency_ms else 0
            ),
            'pixel_latency_p95_ms': (
                float(np.percentile(self.pixel_latency_ms, 95))
                if self.pixel_latency_ms else 0
            ),
            'query_roundtrip_p50_ms': (
                float(np.percentile(self.network_roundtrip_ms, 50))
                if self.network_roundtrip_ms else 0
            ),
            'query_roundtrip_p95_ms': (
                float(np.percentile(self.network_roundtrip_ms, 95))
                if self.network_roundtrip_ms else 0
            ),
            'avg_frame_ms': (self.total_frame_time / self.actual_frames * 1000) if self.actual_frames else 0,
            'degradation_count': self.degradation_count,
            'recovery_count': self.recovery_count,
            'transport_probe_attempts': self.transport_probe_attempts,
            'transport_probe_successes': self.transport_probe_successes,
            'transport_probe_failures': self.transport_probe_failures,
            'transport_probe_p50_ms': (
                float(np.percentile(self.transport_probe_latency_ms, 50))
                if self.transport_probe_latency_ms else 0
            ),
            'transport_probe_p95_ms': (
                float(np.percentile(self.transport_probe_latency_ms, 95))
                if self.transport_probe_latency_ms else 0
            ),
            'network_degraded_frames': sum(
                1 for row in self.frame_records if not row['network_available']
            ),
            'network_degraded_fraction': (
                sum(1 for row in self.frame_records if not row['network_available'])
                / len(self.frame_records) if self.frame_records else 0
            ),
            # ECCT systems-paper communication / cloud-compute accounting.
            'cloud_profiled_requests': self.cloud_profiled_requests,
            'response_download_mb': self.response_download_bytes / (1024 * 1024),
            'cloud_model_time_s': sum(self.cloud_model_ms) / 1000.0,
            'cloud_vlm_time_s': sum(self.cloud_vlm_ms) / 1000.0,
            'cloud_detector_time_s': sum(self.cloud_detector_ms) / 1000.0,
            'cloud_crop_time_s': sum(self.cloud_crop_ms) / 1000.0,
            'cloud_model_p50_ms': (
                float(np.percentile(self.cloud_model_ms, 50))
                if self.cloud_model_ms else 0
            ),
            'cloud_model_p95_ms': (
                float(np.percentile(self.cloud_model_ms, 95))
                if self.cloud_model_ms else 0
            ),
            'cloud_vlm_p95_ms': (
                float(np.percentile(self.cloud_vlm_ms, 95))
                if self.cloud_vlm_ms else 0
            ),
            'pc_cloud_rpc_p50_ms': (
                float(np.percentile(self.pc_cloud_rpc_ms, 50))
                if self.pc_cloud_rpc_ms else 0
            ),
            'pc_cloud_rpc_p95_ms': (
                float(np.percentile(self.pc_cloud_rpc_ms, 95))
                if self.pc_cloud_rpc_ms else 0
            ),
            'edge_gateway_rtt_p50_ms': (
                float(np.percentile(self.edge_gateway_rtt_ms, 50))
                if self.edge_gateway_rtt_ms else 0
            ),
            'edge_gateway_rtt_p95_ms': (
                float(np.percentile(self.edge_gateway_rtt_ms, 95))
                if self.edge_gateway_rtt_ms else 0
            ),
            'semantic_candidates_per_request_mean': (
                float(np.mean(self.semantic_request_candidate_counts))
                if self.semantic_request_candidate_counts else 0
            ),
            'semantic_candidates_per_request_p95': (
                float(np.percentile(self.semantic_request_candidate_counts, 95))
                if self.semantic_request_candidate_counts else 0
            ),
            'cano_accepted': self.cano_status_counts['accepted'],
            'cano_ambiguous': self.cano_status_counts['ambiguous'],
            'cano_incompatible_model': self.cano_status_counts['incompatible_source_model'],
        }
        if self.cano_event_log_dir:
            os.makedirs(self.cano_event_log_dir, exist_ok=True)
            event_path = os.path.join(
                self.cano_event_log_dir,
                f"{self.sequence_id}.jsonl",
            )
            with open(event_path, "w", encoding="utf-8") as event_file:
                for event in self.cano_events:
                    event_file.write(json.dumps(event, ensure_ascii=False) + "\n")
            stats['cano_event_log'] = event_path
        if self.frame_log_dir:
            os.makedirs(self.frame_log_dir, exist_ok=True)
            frame_path = os.path.join(
                self.frame_log_dir, f"{self.sequence_id}.jsonl"
            )
            with open(frame_path, "w", encoding="utf-8") as frame_file:
                for record in self.frame_records:
                    frame_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["frame_log"] = frame_path
        if self.b0_trace_dir:
            # A formal B0 trace must contain every natural frame exactly once.
            # Missing/decode-failed frames invalidate the entire sequence.
            if len(self.frame_records) != actual_total:
                raise RuntimeError(
                    f"{self.sequence_id}: B0 trace has {len(self.frame_records)} "
                    f"records, expected {actual_total}; no trace was written"
                )
            b0_records = []
            for record in self.frame_records:
                b0_records.append({
                    "schema_version": B0_TRACE_SCHEMA_VERSION,
                    "sequence_id": self.sequence_id,
                    "dataset": self.dataset_source,
                    # Step-4 consumer uses a one-based natural-frame index.
                    "frame_index": int(record["frame_number"]),
                    "frame_index_zero_based": int(record["frame_index"]),
                    "image_file": record["frame_file"],
                    "image_width": int(record["width"]),
                    "image_height": int(record["height"]),
                    "gt_visible": bool(record["gt_valid"]),
                    "gt_box_xyxy": record["ground_truth_box"],
                    "pred_box_xyxy": record["predicted_box"],
                    "tracker_iou": record["iou"],
                    "tracker_score": record["track_score"],
                    "trigger_reasons": record["trigger_reasons"],
                })
            trace_root = Path(self.b0_trace_dir)
            trace_root.mkdir(parents=True, exist_ok=True)
            trace_path = trace_root / f"{self.sequence_id}.jsonl"
            if trace_path.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing B0 trace: {trace_path}"
                )
            write_jsonl_atomic(trace_path, b0_records)
            stats["b0_trace"] = str(trace_path)
            stats["b0_trace_frames"] = len(b0_records)
            stats["b0_trace_sha256"] = sha256_file(trace_path)
        stats.update(self.vlm_client.audit_stats())
        self.vlm_client.close()
        return stats

    # ---------- 首帧：no-GT end-to-end initialization ----------
    def _handle_first_frame(self, frame):
        """Initialize without GT.

        edge_only:
            D2 -> highest-confidence person -> NanoTrack.

        ours / no_anomaly / no_score / no_reid:
            D2 -> ECCT binary semantic verification -> verified candidate -> NanoTrack.

        fullframe_dual (w/o Edge Screening):
            full-frame upload -> cloud detector -> ECCT binary semantic verification
            -> verified candidate -> NanoTrack.

        Ground truth is never consulted here. It remains evaluation-only.
        """
        h, w = frame.shape[:2]

        # Clean w/o Edge Screening ablation.  Do NOT run edge D2 here; otherwise
        # the latency/computation measurement would still include edge screening.
        if self.fullframe_dual_mode:
            short_cat = self.fallback_category or "person"
            started = time.time()
            result, success = self._call_vlm(
                self.vlm_client.detect_and_filter_ecct,
                frame, short_cat, self.text_prompt, self.overscan
            )
            if not success or result is None:
                raise RuntimeError("fullframe_dual initialization RPC failed")

            boxes, justifications, sent_bytes = result
            self.vlm_call_count += 1
            self.total_vlm_time += time.time() - started
            self.total_upload_bytes += sent_bytes
            self.upload_frames += 1
            self.total_upload_crops += 1

            event = self._new_semantic_event(
                boxes, "ecct_fullframe_binary_init"
            )
            event["upload_bytes"] = int(sent_bytes)
            event["response_bytes"] = int(
                getattr(self.vlm_client, "last_response_bytes", 0) or 0
            )
            event["cloud_profile"] = dict(
                getattr(self.vlm_client, "last_profile", {}) or {}
            )

            if boxes:
                best_box = select_best_candidate(boxes, None, (h, w))
                if best_box is not None:
                    event["final_decision"] = "llava_accept"
                    event["selected_index"] = self._candidate_index(boxes, best_box)
                    self.cano_events.append(event)
                    self._init_tracker_from_box(frame, best_box)
                    logger.info(
                        "Full-frame dual no-GT init: cloud candidate verified by "
                        "ECCT binary semantic gate."
                    )
                    return

            event["final_decision"] = "llava_defer"
            self.cano_events.append(event)
            self.tracker_initialized = False
            self.current_bbox = None
            logger.warning(
                "Full-frame dual no-GT init: no semantically verified candidate."
            )
            return

        # All other modes begin with the frozen edge D2 candidate generator.
        started_yolo = time.time()
        dets = self._detect_candidates(frame)
        self.yolo_time_total += time.time() - started_yolo
        self.yolo_call_count += 1

        # Pure edge baseline has no language understanding.
        if self.edge_only_mode:
            if dets:
                best = max(dets, key=lambda x: float(x[4]))
                self._init_tracker_from_box(frame, best[:4])
                logger.info(
                    "Edge-only no-GT init: highest-confidence D2 person candidate."
                )
            else:
                self.tracker_initialized = False
                self.current_bbox = None
                logger.warning("Edge-only no-GT init: no D2 candidate.")
            return

        # Every remaining formal semantic variant, INCLUDING no_reid, uses the
        # exact same ECCT semantic initialization.
        if self.formal_cloud_mode:
            if not dets:
                self.tracker_initialized = False
                self.current_bbox = None
                logger.warning("ECCT no-GT init: no D2 candidate.")
                return

            event = self._new_semantic_event(dets, "llava_13b_init")
            started = time.time()
            result, success = self._call_vlm(
                self.vlm_client.filter_boxes,
                frame, dets, self.text_prompt, self.overscan
            )
            if not success or result is None:
                if not self.weaknet_resilience:
                    raise RuntimeError(f"{self.mode} semantic initialization RPC failed")
                # Under weak-network testing the cloud is not allowed to become
                # a single point of failure. Initialize from the frozen D2 edge
                # candidates and keep probing the cloud every probe_interval frames.
                best = max(dets, key=lambda x: float(x[4]))
                event["final_decision"] = "degraded_yolo_accept_init"
                event["selected_index"] = self._candidate_index(dets, best)
                self.cano_events.append(event)
                self._init_tracker_from_box(frame, best[:4])
                logger.warning(
                    f"{self.mode} weak-network init: semantic RPC unavailable; "
                    "initialized from highest-confidence D2 candidate."
                )
                return

            matches, justifications, sent_bytes = result
            self.vlm_call_count += 1
            self.total_vlm_time += time.time() - started
            self.total_upload_bytes += sent_bytes
            self.total_upload_crops += len(dets)
            self.upload_frames += 1

            event["upload_bytes"] = int(sent_bytes)
            event["response_bytes"] = int(
                getattr(self.vlm_client, "last_response_bytes", 0) or 0
            )
            event["cloud_profile"] = dict(
                getattr(self.vlm_client, "last_profile", {}) or {}
            )

            valid = [
                dets[i] for i, match in enumerate(matches)
                if match and i < len(dets)
            ]
            if valid:
                best_box = select_best_candidate(valid, None, (h, w))
                if best_box is not None:
                    event["final_decision"] = "llava_accept"
                    event["selected_index"] = self._candidate_index(dets, best_box)
                    self.cano_events.append(event)
                    self._init_tracker_from_box(frame, best_box)
                    logger.info(
                        f"{self.mode} no-GT init: ECCT semantic candidate accepted."
                    )
                    return

            event["final_decision"] = "llava_defer"
            self.cano_events.append(event)
            self.tracker_initialized = False
            self.current_bbox = None
            logger.warning(
                f"{self.mode} no-GT init: semantic gate rejected all D2 candidates."
            )
            return

        raise RuntimeError(f"Unsupported no-GT ablation mode: {self.mode}")

    def _init_tracker_from_box(self, frame, box_xyxy):
        h, w = frame.shape[:2]
        self.current_bbox = normalize_bbox(box_xyxy, h, w)
        init_xywh = [
            self.current_bbox[0],
            self.current_bbox[1],
            self.current_bbox[2] - self.current_bbox[0],
            self.current_bbox[3] - self.current_bbox[1]
        ]
        self.tracker.init(frame, init_xywh)
        self.tracker_initialized = True
        self.last_success_bbox = self.current_bbox
        self.kalman = KalmanBoxTracker(self.current_bbox)
        self.anomaly_counter = 0

    # ---------- 重检测 ----------
    def _handle_re_detection(self, frame):
        h, w = frame.shape[:2]

        # no_reid means exactly no re-acquisition after the one semantic
        # initialization attempt. If initialization failed, later frames remain
        # uninitialized but are NOT counted as re-detection attempts.
        if self.no_reid_mode:
            if self.kalman is not None:
                pred_box = self.kalman.get_predicted_bbox()
                self.current_bbox = normalize_bbox(pred_box, h, w)
                self.tracker_initialized = False
            else:
                self.current_bbox = None
                self.tracker_initialized = False
            return

        self.re_detection_count += 1

        if self.cloud_only_mode:
            short_cat = self.fallback_category if self.fallback_category else "people"
            start_vlm = time.time()
            boxes, _, sent_bytes = self.vlm_client.detect_and_filter(
                frame, short_cat, self.text_prompt, self.overscan
            )
            self._record_cloud_profile()
            vlm_elapsed = time.time() - start_vlm
            self.vlm_call_count += 1
            self.total_vlm_time += vlm_elapsed
            self.total_upload_bytes += sent_bytes
            self.upload_frames += 1
            self.total_upload_crops += 1

            if boxes:
                best_box = select_best_candidate(boxes, self.last_success_bbox, (h, w))
                if best_box:
                    self.current_bbox = normalize_bbox(best_box, h, w)
                    self.tracker_initialized = False
                    self.last_success_bbox = self.current_bbox
                    logger.info("Cloud-Only: got box from cloud.")
                    return
            self.current_bbox = None
            self.tracker_initialized = False
            logger.warning("Cloud-Only: no boxes from cloud.")
            return

        if not self.fullframe_recovery_mode:
            start_yolo = time.time()
            dets = self._detect_candidates(frame)
            self.yolo_time_total += time.time() - start_yolo
            self.yolo_call_count += 1
        else:
            dets = []

        self.last_detection_frame_index = self.current_frame_index
        self.last_detections = dets

        if self.local_baseline_mode:
            if dets:
                best_box = select_best_candidate(dets, self.last_success_bbox, (h, w))
                if best_box:
                    self._reinit_tracker(frame, best_box)
                    logger.info("Edge-only re-init with YOLO box.")
                    return
            self._fallback_to_kalman(h, w)
            return

        if self.fullframe_dual_mode:
            short_cat = self.fallback_category if self.fallback_category else "person"
            start_vlm = time.time()
            result, success = self._call_vlm(
                self.vlm_client.detect_and_filter_ecct,
                frame, short_cat, self.text_prompt, self.overscan
            )
            vlm_elapsed = time.time() - start_vlm

            if not success or result is None:
                event_kind = "ecct_fullframe_dual"
                event = self._new_semantic_event([], event_kind)
                event["final_decision"] = "llava_request_failed"
                event["upload_bytes"] = 0
                event["response_bytes"] = 0
                event["cloud_profile"] = dict(
                    getattr(self.vlm_client, "last_profile", {}) or {}
                )
                self.cano_events.append(event)
                self.current_bbox = None
                self.tracker_initialized = False
                logger.warning(
                    "CloudTrack request failed or timed out; waiting for a later "
                    "re-detection instead of terminating the formal run."
                )
                return

            boxes, _, sent_bytes = result
            self.vlm_call_count += 1
            self.total_vlm_time += vlm_elapsed
            self.total_upload_bytes += sent_bytes
            self.upload_frames += 1
            self.total_upload_crops += 1
            event_kind = "ecct_fullframe_dual"
            event = self._new_semantic_event(boxes, event_kind)
            event["upload_bytes"] = int(sent_bytes)
            event["response_bytes"] = int(
                getattr(self.vlm_client, "last_response_bytes", 0) or 0
            )
            event["cloud_profile"] = dict(
                getattr(self.vlm_client, "last_profile", {}) or {}
            )
            if boxes:
                best_box = select_best_candidate(
                    boxes, self.last_success_bbox, (h, w)
                )
                if best_box:
                    event["final_decision"] = "llava_accept"
                    event["selected_index"] = self._candidate_index(boxes, best_box)
                    self.cano_events.append(event)
                    self._reinit_tracker(frame, best_box)
                    logger.info("Full-frame dual re-init via ECCT binary semantic gate.")
                    return
            event["final_decision"] = "llava_defer"
            self.cano_events.append(event)
            self.current_bbox = None
            self.tracker_initialized = False
            logger.warning("Full-frame dual: no ECCT-verified cloud candidate; waiting for next frame.")
            return

        # ---------- ours 模式 ----------
        if not dets:
            if self.canoecct_mode or self.qwen_all_pixel_mode:
                event = self._new_semantic_event(
                    [],
                    "canoecct_qwen512" if self.canoecct_mode else "qwen_native_4096",
                )
                event["no_positive_candidate"] = True
                event["final_decision"] = "no_positive_candidate"
                self.cano_events.append(event)
                self._fallback_to_kalman(h, w)
                return
            if (not self.disable_fallback) and self.network_available:
                fallback_cat = self.fallback_category or "person"
                fallback_start = time.time()
                result, success = self._call_vlm(
                    self.vlm_client.detect_and_filter,
                    frame, fallback_cat, self.text_prompt, self.overscan
                )
                if success and result is not None:
                    boxes, _, sent_bytes = result
                    event = self._new_semantic_event(boxes, "llava_13b_full_frame")
                    event["pixel_fallback_used"] = True
                    event["pixel_fallback_bytes"] = sent_bytes
                    event["upload_bytes"] = int(sent_bytes)
                    event["response_bytes"] = int(getattr(self.vlm_client, "last_response_bytes", 0) or 0)
                    event["cloud_profile"] = dict(getattr(self.vlm_client, "last_profile", {}) or {})
                    self.vlm_call_count += 1
                    self.total_vlm_time += time.time() - fallback_start
                    self.total_upload_bytes += sent_bytes
                    self.upload_frames += 1
                    self.total_upload_crops += 1
                    if boxes:
                        best_box = select_best_candidate(boxes, self.last_success_bbox, (h, w))
                        if best_box:
                            event["final_decision"] = "llava_accept"
                            event["selected_index"] = self._candidate_index(boxes, best_box)
                            self.cano_events.append(event)
                            self._reinit_tracker(frame, best_box)
                            logger.info("Fallback CloudTrack re-init success.")
                            return
                    event["final_decision"] = "llava_defer"
                    self.cano_events.append(event)
            self._fallback_to_kalman(h, w)
            return

        if self.qwen_all_pixel_mode:
            best_box, request_succeeded = self._qwen_all_pixel_select_candidate(
                frame, dets
            )
            if best_box is not None:
                self._reinit_tracker(frame, best_box)
                logger.info("Qwen-AllPixel re-initialization succeeded.")
            elif not request_succeeded and self.degradation_policy == "yolo_reinit":
                best_box = select_best_candidate(dets, self.last_success_bbox, (h, w))
                if best_box is not None:
                    self._record_degraded_yolo_accept(dets, best_box)
                    self._reinit_tracker(frame, best_box)
                    logger.warning("No-degradation ablation accepted a YOLO candidate.")
                else:
                    self._fallback_to_kalman(h, w)
            else:
                self._fallback_to_kalman(h, w)
            return

        if self.canoecct_mode:
            best_box, request_succeeded = self._cano_select_candidate(frame, dets)
            if best_box is not None:
                self._reinit_tracker(frame, best_box)
                logger.info("CanoECCT re-initialization succeeded.")
            elif not request_succeeded and self.degradation_policy == "yolo_reinit":
                best_box = select_best_candidate(dets, self.last_success_bbox, (h, w))
                if best_box is not None:
                    self._record_degraded_yolo_accept(dets, best_box)
                    self._reinit_tracker(frame, best_box)
                    logger.warning("No-degradation ablation accepted a YOLO candidate.")
                else:
                    self._fallback_to_kalman(h, w)
            else:
                self._fallback_to_kalman(h, w)
                if request_succeeded:
                    logger.info("CanoECCT deferred an ambiguous re-detection.")
                else:
                    logger.warning("CanoECCT request failed; using Kalman prediction.")
            return

        event = self._new_semantic_event(dets, "llava_13b")
        if self.network_available:
            start_vlm = time.time()
            result, success = self._call_vlm(
                self.vlm_client.filter_boxes,
                frame, dets, self.text_prompt, self.overscan
            )
            if success and result is not None:
                matches, _, sent_bytes = result
                event["upload_bytes"] = int(sent_bytes)
                event["response_bytes"] = int(getattr(self.vlm_client, "last_response_bytes", 0) or 0)
                event["cloud_profile"] = dict(getattr(self.vlm_client, "last_profile", {}) or {})
                vlm_elapsed = time.time() - start_vlm
                self.vlm_call_count += 1
                self.total_vlm_time += vlm_elapsed
                self.total_upload_bytes += sent_bytes
                self.total_upload_crops += len(dets)
                self.upload_frames += 1
                event["pixel_fallback_used"] = True
                event["pixel_fallback_bytes"] = sent_bytes
                event["llava_matches"] = [bool(value) for value in matches]

                valid_candidates = [dets[i] for i, m in enumerate(matches) if m and i < len(dets)]
                if valid_candidates:
                    best_box = select_best_candidate(valid_candidates, self.last_success_bbox, (h, w))
                    if best_box:
                        event["final_decision"] = "llava_accept"
                        event["selected_index"] = self._candidate_index(dets, best_box)
                        self.cano_events.append(event)
                        self._reinit_tracker(frame, best_box)
                        logger.info("Re-init with VLM-verified box.")
                        return
                event["final_decision"] = "llava_defer"
                self.cano_events.append(event)
                logger.warning("No VLM match, fallback to Kalman prediction.")
                self._fallback_to_kalman(h, w)
                return
            logger.warning("VLM call failed, fallback to YOLO-only.")
            best_box = select_best_candidate(dets, self.last_success_bbox, (h, w))
            if best_box:
                event["final_decision"] = "degraded_yolo_accept"
                event["selected_index"] = self._candidate_index(dets, best_box)
                self.cano_events.append(event)
                self._reinit_tracker(frame, best_box)
                logger.info("Re-init with YOLO-only (VLM failed).")
                return
            event["final_decision"] = "fallback_failed"
            self.cano_events.append(event)
            self._fallback_to_kalman(h, w)
        else:
            best_box = select_best_candidate(dets, self.last_success_bbox, (h, w))
            if best_box:
                event = self._new_semantic_event(dets, "llava_13b")
                event["final_decision"] = "degraded_yolo_accept"
                event["selected_index"] = self._candidate_index(dets, best_box)
                self.cano_events.append(event)
                self._reinit_tracker(frame, best_box)
                logger.info("Re-init with YOLO-only (network degraded).")
                return
            self._fallback_to_kalman(h, w)

    def _cano_select_candidate(self, frame, dets, force=False):
        """Run embedding-first verification and optional pixel/VLM fallback."""
        if self.canonical_encoder is None or not dets:
            return None, False

        encode_start = time.time()
        embeddings, valid_indices = self.canonical_encoder.encode_candidates(
            frame, dets, self.overscan
        )
        self.embedding_encode_time += time.time() - encode_start
        if not valid_indices:
            event = self._new_semantic_event(dets, "canoecct_qwen512")
            event["status"] = "encoding_failed"
            event["final_decision"] = "fallback_failed"
            self.cano_events.append(event)
            return None, True
        valid_dets = [dets[i] for i in valid_indices]

        result, success = self._call_vlm(
            self.vlm_client.query_embeddings,
            embeddings,
            valid_dets,
            self.text_prompt,
            self.cano_model_id,
            self.cano_score_threshold,
            self.cano_margin_threshold,
            force=force,
        )
        if not success or result is None:
            event = self._new_semantic_event(valid_dets, "canoecct_qwen512")
            event["status"] = "request_failed"
            event["final_decision"] = "fallback_failed"
            self.cano_events.append(event)
            return None, False

        response, sent_bytes = result
        self.embedding_query_count += 1
        self.embedding_payload_bytes += sent_bytes
        self.total_upload_bytes += sent_bytes
        self.upload_frames += 1
        status = str(response.get("status", "other"))
        if response.get("embedding_latency_ms") is not None:
            self.embedding_latency_ms.append(
                float(response["embedding_latency_ms"])
            )
        status_key = status if status in self.cano_status_counts else "other"
        self.cano_status_counts[status_key] += 1
        event = self._new_semantic_event(valid_dets, "canoecct_qwen512")
        event.update({
            "status": status,
            "scores": response.get("scores", []),
            "top2_margin": response.get("top2_margin"),
            "top1_score": response.get("top1_score"),
            "embedding_latency_ms": response.get("embedding_latency_ms"),
            "embedding_bytes": sent_bytes,
            "fallback_indices": response.get("fallback_indices", []),
            "pixel_fallback_used": False,
        })
        selected_index = response.get("selected_index")
        if (
            self.cano_pixel_policy != "always"
            and selected_index is not None
            and 0 <= selected_index < len(valid_dets)
        ):
            event["final_decision"] = "embedding_accept"
            event["selected_index"] = int(selected_index)
            self.cano_events.append(event)
            return valid_dets[selected_index][:4], True

        should_fallback = self.cano_pixel_policy == "always" or (
            self.cano_pixel_policy == "adaptive"
            and response.get("need_pixel_fallback", False)
        )
        if not should_fallback:
            event["final_decision"] = "deferred"
            self.cano_events.append(event)
            return None, True

        ranked_indices = response.get(
            "top2_indices", response.get("fallback_indices", [])
        )
        fallback_indices = [
            int(i) for i in ranked_indices if 0 <= int(i) < len(valid_dets)
        ]
        if self.cano_pixel_top_k > 0:
            fallback_indices = fallback_indices[:self.cano_pixel_top_k]
        if not fallback_indices:
            event["final_decision"] = "deferred"
            self.cano_events.append(event)
            return None, True

        fallback_start = time.time()
        fallback_result, fallback_success = self._call_vlm(
            self.vlm_client.qwen_pixel_match_subset,
            frame,
            valid_dets,
            fallback_indices,
            self.text_prompt,
            self.overscan,
            self.cano_pixel_score_threshold,
            self.cano_pixel_margin_threshold,
            force=force,
        )
        if not fallback_success or fallback_result is None:
            event["pixel_fallback_used"] = True
            event["final_decision"] = "fallback_failed"
            self.cano_events.append(event)
            return None, False

        subset, pixel_response, fallback_bytes = fallback_result
        self.pixel_fallback_count += 1
        self.pixel_fallback_candidates += len(subset)
        self.pixel_fallback_bytes += fallback_bytes
        self.total_upload_bytes += fallback_bytes
        self.total_upload_crops += len(subset)
        self.vlm_call_count += 1
        self.total_vlm_time += time.time() - fallback_start
        event["pixel_fallback_used"] = True
        event["pixel_fallback_bytes"] = fallback_bytes
        event["pixel_status"] = pixel_response.get("status")
        event["pixel_scores"] = pixel_response.get("scores", [])
        event["pixel_top1_score"] = pixel_response.get("top1_score")
        event["pixel_top2_margin"] = pixel_response.get("top2_margin")
        event["pixel_latency_ms"] = pixel_response.get("pixel_latency_ms")
        if pixel_response.get("pixel_latency_ms") is not None:
            self.pixel_latency_ms.append(float(pixel_response["pixel_latency_ms"]))
        subset_index = pixel_response.get("selected_index")
        if subset_index is not None and 0 <= int(subset_index) < len(subset):
            subset_index = int(subset_index)
            event["final_decision"] = "pixel_accept"
            event["selected_index"] = fallback_indices[subset_index]
            self.cano_events.append(event)
            return subset[subset_index][:4], True
        event["final_decision"] = "pixel_defer"
        self.cano_events.append(event)
        return None, True

    def _record_event_bank_frame(self, frame, ground_truth):
        """Persist one automatically labelled recovery opportunity."""
        if self.current_frame_index in self.recorded_event_frames:
            return
        self.recorded_event_frames.add(self.current_frame_index)

        if self.last_detection_frame_index == self.current_frame_index:
            dets = self.last_detections or []
        else:
            started = time.time()
            dets = self._detect_candidates(frame)
            self.yolo_time_total += time.time() - started
            self.yolo_call_count += 1
            self.last_detection_frame_index = self.current_frame_index
            self.last_detections = dets

        sequence_id = self.sequence_id
        event_id = f"{sequence_id}__{self.current_frame_index + 1:06d}"
        event = {
            "schema_version": "canoecct-event-1.0",
            "event_id": event_id,
            "sequence_id": sequence_id,
            "dataset": self.dataset_source,
            "frame_index": self.current_frame_index,
            "frame_number": self.current_frame_index + 1,
            "frame_file": self.image_files[self.current_frame_index],
            "target_description": self.text_prompt,
            "candidate_boxes": [
                [float(value) for value in candidate[:5]] for candidate in dets
            ],
            "pre_recovery_iou": self.pre_recovery_iou,
            "window_remaining": self.event_window_remaining,
        }

        gt_valid = (
            ground_truth is not None
            and not np.isnan(ground_truth).any()
            and len(ground_truth) == 4
        )
        if gt_valid:
            candidate_ious = [
                compute_iou(candidate[:4], ground_truth) for candidate in dets
            ]
            height, width = frame.shape[:2]
            gt_area_ratio = (
                max(0.0, ground_truth[2] - ground_truth[0])
                * max(0.0, ground_truth[3] - ground_truth[1])
                / float(width * height)
            )
            positives = [i for i, value in enumerate(candidate_ious) if value >= 0.5]
            event["ground_truth_box"] = [float(value) for value in ground_truth]
            event["frame_width"] = width
            event["frame_height"] = height
            event["target_area_ratio"] = float(gt_area_ratio)
            event["size_group"] = target_size_group(gt_area_ratio)
            event["candidate_ious"] = [float(value) for value in candidate_ious]
            event["true_candidate_index"] = (
                max(positives, key=lambda i: candidate_ious[i]) if positives else None
            )
            event["no_positive_candidate"] = not positives
        else:
            event["ground_truth_box"] = None
            event["candidate_ious"] = []
            event["true_candidate_index"] = None
            event["no_positive_candidate"] = True

        if self.cano_event_log_dir and dets:
            event_dir = os.path.join(self.cano_event_log_dir, "events", event_id)
            os.makedirs(event_dir, exist_ok=True)
            embeddings, valid_indices = self.canonical_encoder.encode_candidates(
                frame, dets, self.overscan
            )
            valid_dets = [dets[i] for i in valid_indices]
            embedding_path = os.path.join(event_dir, "s0_embeddings.npz")
            np.savez_compressed(
                embedding_path,
                embeddings=embeddings.astype(np.float32),
                candidate_indices=np.asarray(valid_indices, dtype=np.int32),
                candidate_boxes=np.asarray(valid_dets, dtype=np.float32),
            )
            crop_paths = []
            height, width = frame.shape[:2]
            for local_index, candidate_index in enumerate(valid_indices):
                x1, y1, x2, y2 = dets[candidate_index][:4]
                crop = frame[
                    int(max(0, y1 - self.overscan)):int(min(height, y2 + self.overscan)),
                    int(max(0, x1 - self.overscan)):int(min(width, x2 + self.overscan)),
                ]
                crop_path = os.path.join(event_dir, f"candidate_{local_index:02d}.jpg")
                cv2.imwrite(crop_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
                crop_paths.append(os.path.relpath(crop_path, self.cano_event_log_dir))
            event["embedding_path"] = os.path.relpath(
                embedding_path, self.cano_event_log_dir
            )
            event["candidate_indices"] = [int(i) for i in valid_indices]
            event["crop_paths"] = crop_paths
        self.cano_events.append(event)

    def _qwen_all_pixel_select_candidate(self, frame, dets, force=False):
        """Upload every candidate crop and rank it in native Qwen space."""
        if not dets:
            return None, True
        event = self._new_semantic_event(dets, "qwen_native_4096")
        started = time.time()
        result, success = self._call_vlm(
            self.vlm_client.qwen_pixel_match_subset,
            frame,
            dets,
            list(range(len(dets))),
            self.text_prompt,
            self.overscan,
            self.cano_pixel_score_threshold,
            self.cano_pixel_margin_threshold,
            force=force,
        )
        if not success or result is None:
            event["final_decision"] = "fallback_failed"
            self.cano_events.append(event)
            return None, False
        subset, response, sent_bytes = result
        self.pixel_fallback_count += 1
        self.pixel_fallback_candidates += len(subset)
        self.pixel_fallback_bytes += sent_bytes
        self.total_upload_bytes += sent_bytes
        self.total_upload_crops += len(subset)
        self.upload_frames += 1
        self.vlm_call_count += 1
        self.total_vlm_time += time.time() - started
        event["pixel_fallback_used"] = True
        event["pixel_fallback_bytes"] = sent_bytes
        event["pixel_status"] = response.get("status")
        event["pixel_scores"] = response.get("scores", [])
        event["pixel_top1_score"] = response.get("top1_score")
        event["pixel_top2_margin"] = response.get("top2_margin")
        event["pixel_latency_ms"] = response.get("pixel_latency_ms")
        if response.get("pixel_latency_ms") is not None:
            self.pixel_latency_ms.append(float(response["pixel_latency_ms"]))
        selected = response.get("selected_index")
        if selected is None or not 0 <= int(selected) < len(subset):
            event["final_decision"] = "pixel_defer"
            self.cano_events.append(event)
            return None, True
        selected = int(selected)
        event["final_decision"] = "pixel_accept"
        event["selected_index"] = self._candidate_index(dets, subset[selected])
        self.cano_events.append(event)
        return subset[selected][:4], True

    def _reinit_tracker(self, frame, box_xyxy):
        h, w = frame.shape[:2]
        self.current_bbox = normalize_bbox(box_xyxy, h, w)
        init_xywh = [self.current_bbox[0], self.current_bbox[1],
                     self.current_bbox[2]-self.current_bbox[0],
                     self.current_bbox[3]-self.current_bbox[1]]
        self.tracker.init(frame, init_xywh)
        self.tracker_initialized = True
        self.last_success_bbox = self.current_bbox
        self.kalman = KalmanBoxTracker(self.current_bbox)
        self.anomaly_counter = 0

    def _fallback_to_kalman(self, h, w):
        if self.kalman is not None:
            pred_box = self.kalman.get_predicted_bbox()
            self.current_bbox = normalize_bbox(pred_box, h, w)
            self.tracker_initialized = False
            logger.debug("Using Kalman prediction.")
        else:
            self.current_bbox = None
            self.tracker_initialized = False

    def _record_cloud_profile(self):
        profile = dict(getattr(self.vlm_client, "last_profile", {}) or {})
        response_bytes = int(getattr(self.vlm_client, "last_response_bytes", 0) or 0)
        self.response_download_bytes += response_bytes
        if not profile:
            return
        self.cloud_profiled_requests += 1

        def add(key, target):
            value = profile.get(key)
            if value is not None:
                try:
                    target.append(float(value))
                except (TypeError, ValueError):
                    pass

        add("cloud_model_ms", self.cloud_model_ms)
        add("vlm_total_ms", self.cloud_vlm_ms)
        add("detector_ms", self.cloud_detector_ms)
        add("crop_ms", self.cloud_crop_ms)
        add("rpc_server_total_ms", self.rpc_server_ms)
        add("pc_cloud_rpc_ms", self.pc_cloud_rpc_ms)
        add("gateway_total_ms", self.gateway_total_ms)
        add("edge_gateway_rtt_ms", self.edge_gateway_rtt_ms)
        num_crops = profile.get("num_crops")
        if num_crops is not None:
            try:
                self.semantic_request_candidate_counts.append(int(num_crops))
            except (TypeError, ValueError):
                pass

    def _gateway_transport_healthy(self, log_failure=False):
        """Lightweight edge->gateway health probe; never invokes the cloud VLM."""
        self.transport_probe_attempts += 1
        started = time.perf_counter()
        probe_sock = None
        try:
            probe_sock = socket.create_connection(
                (self.pc_ip, self.pc_port), timeout=self.transport_probe_timeout
            )
            probe_sock.settimeout(self.transport_probe_timeout)
            probe_sock.sendall((0xCAFEBABE).to_bytes(4, "big") + bytes([0x7F]))

            def recv_exact(n):
                data = bytearray()
                while len(data) < n:
                    chunk = probe_sock.recv(n - len(data))
                    if not chunk:
                        raise ConnectionError("probe connection closed")
                    data.extend(chunk)
                return bytes(data)

            raw_len = recv_exact(4)
            msg_len = int.from_bytes(raw_len, "big")
            if msg_len <= 0 or msg_len > 4096:
                raise ValueError(f"invalid probe response length: {msg_len}")
            body = recv_exact(msg_len)
            response = json.loads(body.decode("utf-8"))
            if not response.get("ok"):
                raise ValueError(f"gateway probe rejected: {response}")
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.transport_probe_latency_ms.append(elapsed_ms)
            self.transport_probe_successes += 1
            return True
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.transport_probe_latency_ms.append(elapsed_ms)
            self.transport_probe_failures += 1
            if log_failure:
                logger.warning(
                    "Lightweight gateway probe failed after {:.1f} ms: {}",
                    elapsed_ms, exc,
                )
            return False
        finally:
            if probe_sock is not None:
                try:
                    probe_sock.close()
                except Exception:
                    pass

    def _enter_weaknet_degraded(self, reason):
        if not self.network_available:
            return
        self.network_available = False
        self.degradation_count += 1
        self.probe_counter = 0
        self.network_fail_count = 0
        self.vlm_client.close()
        logger.error(
            "Network/RPC unavailable ({}). Switching to degraded edge-only "
            "execution; lightweight cloud probe interval={} frames.",
            reason, self.probe_interval,
        )

    def _call_vlm(self, func, *args, force=False, **kwargs):
        if not self.network_available and not force:
            return None, False

        started = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            self._record_cloud_profile()
            self.network_roundtrip_ms.append(
                (time.perf_counter() - started) * 1000.0
            )
            self.network_fail_count = 0
            return result, True
        except Exception as e:
            self.network_roundtrip_ms.append(
                (time.perf_counter() - started) * 1000.0
            )
            if self.formal_cloud_mode and not self.weaknet_resilience:
                raise RuntimeError(
                    f"{self.mode} cloud/RPC failure in the formal no-GT ablation; "
                    f"aborting instead of changing semantics: {e}"
                ) from e

            logger.warning(f"VLM call failed: {e}")
            # The client invalidates its TCP stream on any send/recv failure.
            # Under weak-network v2, this is treated as an RPC failure, while
            # periodic recovery checks remain lightweight transport probes.
            self.vlm_client.close()
            if self.weaknet_resilience and self.network_available:
                self._enter_weaknet_degraded(
                    reason=f"semantic_rpc_failure:{type(e).__name__}"
                )
            return None, False

    def _probe_network(self, frame):
        if self.network_available:
            return

        if not self._gateway_transport_healthy(log_failure=True):
            logger.warning(
                "Recovery probe failed; keeping degraded edge-only state."
            )
            return

        # Transport/application framing is healthy again.  Do not immediately
        # upload candidate images here: the next genuine semantic event will
        # establish a fresh VLM socket and use the cloud normally.
        self.network_available = True
        self.network_fail_count = 0
        self.probe_counter = 0
        self.recovery_count += 1
        self.vlm_client.close()
        logger.info(
            "Lightweight gateway probe succeeded. Network recovered; switching "
            "back to cloud-assisted mode."
        )


# ================== 主程序 ==================
def main():
    parser = argparse.ArgumentParser(description="RKNN evaluation with multiple modes")
    parser.add_argument("--pc_ip", type=str, required=True)
    parser.add_argument("--data_root", type=str, default="/workspace/UAV123/sequences")
    parser.add_argument("--yolo_model", type=str, default="/workspace/best.rknn")
    parser.add_argument("--backbone_127", type=str, default="/workspace/nano_rknn_models/backbone_127.rknn")
    parser.add_argument("--backbone_255", type=str, default="/workspace/nano_rknn_models/backbone_255.rknn")
    parser.add_argument("--head_model", type=str, default="/workspace/nano_rknn_models/head.rknn")
    parser.add_argument("--yolo_conf_threshold", type=float, default=0.10)
    parser.add_argument("--yolo_nms_iou", type=float, default=0.45)
    parser.add_argument("--max_candidates", type=int, default=10)
    parser.add_argument(
        "--detector_policy",
        choices=("D0", "D1", "D2", "d0", "d1", "d2"),
        default="D1",
    )
    parser.add_argument("--score_threshold", type=float, default=0.7)
    parser.add_argument("--overscan", type=int, default=50)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--output_csv", type=str, default="/workspace/eval_results.csv")
    parser.add_argument(
        "--refuse_existing_output",
        action="store_true",
        help="Abort instead of appending to an existing formal result CSV.",
    )
    parser.add_argument("--kalman_factor", type=float, default=4)
    parser.add_argument("--anomaly_frames", type=int, default=4)
    parser.add_argument(
        "--trigger_policy",
        choices=("dual", "confidence", "kalman", "none"),
        default=None,
        help="Controlled redetection trigger ablation; defaults from --mode.",
    )
    parser.add_argument("--seq_indices", type=str, default=None,
                        help="Comma-separated list of sequence indices")
    parser.add_argument(
        "--sequence_manifest",
        type=str,
        default=None,
        help="JSON manifest generated by tools/make_sequence_split.py.",
    )
    parser.add_argument(
        "--split",
        choices=("development", "test"),
        default="test",
        help="Manifest split to evaluate.",
    )
    parser.add_argument("--mode", type=str, default="ours",
                        choices=["ours", "no_reid", "no_anomaly", "no_score",
                                 "fullframe_dual", "edge_only"],
                        help="Experiment mode")
    parser.add_argument("--fallback_category", type=str, default='people',
                    help="Short category for GroundingDINO fallback (e.g., 'person', 'car'). "
                         "If not provided, defaults to 'person'.")
    parser.add_argument("--disable_fallback", action="store_true",
                    help="Disable CloudTrack fallback when YOLO has no detections.")
    parser.add_argument("--save_video", action="store_true",
                    help="Save output video with GT and tracking boxes for each sequence.")
    parser.add_argument("--video_output_dir", type=str, default="/workspace",
                        help="Directory to save output videos.")
    parser.add_argument(
        "--cano_encoder_model",
        "--cano_encoder_onnx",
        dest="cano_encoder_onnx",
        type=str,
        default=None,
        help="MobileCLIP image encoder (.rknn on RK3588, or .onnx for CPU).",
    )
    parser.add_argument(
        "--cano_model_id",
        type=str,
        default="MobileCLIP2-S0-OpenCLIP",
    )
    parser.add_argument("--cano_score_threshold", type=float, default=0.25)
    parser.add_argument("--cano_margin_threshold", type=float, default=0.05)
    parser.add_argument("--cano_pixel_score_threshold", type=float, default=-1.0)
    parser.add_argument("--cano_pixel_margin_threshold", type=float, default=0.0)
    parser.add_argument(
        "--cano_pixel_policy",
        choices=("adaptive", "always", "never"),
        default="adaptive",
    )
    parser.add_argument("--cano_pixel_top_k", type=int, default=2)
    parser.add_argument("--cano_disable_pixel_fallback", action="store_true")
    parser.add_argument(
        "--network_timeout", type=float, default=30.0,
        help="Long semantic-RPC safety timeout; NOT the weak-network failover timer.",
    )
    parser.add_argument(
        "--transport_probe_timeout", type=float, default=1.0,
        help="Deadline for the lightweight 0x7F edge-to-gateway health probe.",
    )
    parser.add_argument(
        "--network_probe_interval", type=int, default=30,
        help="Frames between lightweight recovery probes while degraded.",
    )
    parser.add_argument(
        "--degradation_policy",
        choices=("safe_defer", "yolo_reinit"),
        default="safe_defer",
        help="Safe full method defers on cloud failure; yolo_reinit is the no-degradation ablation.",
    )
    parser.add_argument(
        "--weaknet_resilience",
        action="store_true",
        help=(
            "Enable weak-network degradation/recovery semantics for formal ECCT: "
            "RPC failure becomes an edge-only degraded interval instead of aborting."
        ),
    )
    parser.add_argument(
        "--event_log_dir", "--cano_event_log_dir",
        dest="cano_event_log_dir",
        type=str,
        default=None,
        help="Write one auditable ECCT JSONL event log per sequence.",
    )
    parser.add_argument("--cano_image_size", type=int, default=256)
    parser.add_argument("--event_recovery_window", type=int, default=30)
    parser.add_argument(
        "--init_from_gt",
        action="store_true",
        help="Use first-frame GT for protocol-compatible tracker comparisons.",
    )
    parser.add_argument(
        "--frame_log_dir",
        type=str,
        default=None,
        help="Write per-frame predictions and GT metrics as JSONL.",
    )
    parser.add_argument(
        "--b0_trace_dir",
        type=str,
        default=None,
        help=(
            "Write the formal Step-4 B0 frame trace. This activates strict "
            "edge_only/development/D2/full-sequence safety checks."
        ),
    )
    args = parser.parse_args()

    if args.init_from_gt:
        parser.error(
            "This evaluator is the no-GT ablation protocol; do not pass --init_from_gt."
        )

    formal_b0_trace = args.b0_trace_dir is not None
    if formal_b0_trace:
        if args.mode != "edge_only":
            parser.error("--b0_trace_dir requires --mode edge_only")
        if args.sequence_manifest is None:
            parser.error("--b0_trace_dir requires --sequence_manifest")
        if args.split != "development":
            parser.error("--b0_trace_dir requires --split development")
        if args.max_frames is not None:
            parser.error("Formal B0 trace must cover full sequences; remove --max_frames")
        if not args.init_from_gt:
            parser.error("Formal B0 trace requires --init_from_gt")
        if not args.disable_fallback:
            parser.error("Formal B0 trace requires --disable_fallback")
        if str(args.detector_policy).upper() != "D2":
            parser.error("Formal B0 trace requires --detector_policy D2")
        if abs(float(args.yolo_conf_threshold) - 0.05) > 1e-12:
            parser.error("Formal B0 trace requires --yolo_conf_threshold 0.05")
        if abs(float(args.yolo_nms_iou) - 0.45) > 1e-12:
            parser.error("Formal B0 trace requires --yolo_nms_iou 0.45")
        if int(args.max_candidates) != 10:
            parser.error("Formal B0 trace requires --max_candidates 10")
        if args.trigger_policy not in (None, "dual"):
            parser.error("Formal B0 trace requires the dual trigger policy")
        if abs(float(args.score_threshold) - B0_SCORE_THRESHOLD) > 1e-12:
            parser.error(
                f"Formal B0 trace requires --score_threshold {B0_SCORE_THRESHOLD}"
            )
        if abs(float(args.kalman_factor) - B0_KALMAN_FACTOR) > 1e-12:
            parser.error(
                f"Formal B0 trace requires --kalman_factor {B0_KALMAN_FACTOR}"
            )
        if int(args.anomaly_frames) != B0_ANOMALY_FRAMES:
            parser.error(
                f"Formal B0 trace requires --anomaly_frames {B0_ANOMALY_FRAMES}"
            )
        trace_root = Path(args.b0_trace_dir).expanduser().resolve()
        if trace_root.exists() and any(trace_root.iterdir()):
            parser.error(
                f"Formal B0 trace directory is not empty: {trace_root}. "
                "Use a new directory for every run."
            )
        if os.path.exists(args.output_csv):
            parser.error(
                f"Formal B0 output CSV already exists: {args.output_csv}. "
                "Use a new path for every run."
            )

    if args.refuse_existing_output and os.path.exists(args.output_csv):
        parser.error(f"Refusing to overwrite existing result: {args.output_csv}")

    seq_root = Path(args.data_root)
    if (seq_root / "sequences").is_dir():
        seq_root = seq_root / "sequences"
    seq_dirs = [p for p in seq_root.iterdir() if p.is_dir() and (p / "color").exists() and (p / "groundtruth.txt").exists()]
    seq_dirs.sort()
    total_seqs = len(seq_dirs)
    logger.info(f"Found {total_seqs} sequences.")

    if args.sequence_manifest is not None:
        manifest, selected = resolve_manifest_sequences(
            args.data_root, args.sequence_manifest, args.split
        )
        logger.info(
            f"Processing manifest split {args.split}: {len(selected)} sequences"
        )
    elif args.seq_indices is not None:
        selected_indices = [int(x.strip()) for x in args.seq_indices.split(",")]
        selected = [
            (seq_dirs[i].name, seq_dirs[i], {})
            for i in selected_indices if 0 <= i < total_seqs
        ]
        if not selected:
            logger.error("No valid indices in --seq_indices")
            return
        logger.info(f"Processing specified indices: {selected_indices} (total {len(selected)})")
    else:
        start_idx = args.start
        end_idx = args.end if args.end is not None else total_seqs
        if start_idx < 0 or start_idx >= total_seqs:
            logger.error(f"start index {start_idx} out of range (0-{total_seqs-1})")
            return
        if end_idx > total_seqs or end_idx <= start_idx:
            logger.error(f"end index {end_idx} invalid")
            return
        selected = [(path.name, path, {}) for path in seq_dirs[start_idx:end_idx]]
        logger.info(f"Processing sequences {start_idx} to {end_idx-1} (total {len(selected)})")

    b0_run_entries = []
    if formal_b0_trace:
        selected_ids = tuple(sequence_id for sequence_id, _, _ in selected)
        if selected_ids != B0_FORMAL_DEVELOPMENT_IDS:
            parser.error(
                "The manifest development split is not the frozen CanoECCT-60 "
                "12-sequence list (seed=20260909), or its order has changed"
            )

        for sequence_id, sequence_path, sequence_meta in selected:
            if sequence_meta.get("split") != "development":
                parser.error(
                    f"{sequence_id}: manifest metadata split must be development"
                )
            expected_frames = sequence_meta.get("frame_count")
            if expected_frames is None or int(expected_frames) <= 0:
                parser.error(f"{sequence_id}: manifest frame_count is missing")
            frame_files = [
                path for path in (sequence_path / "color").iterdir()
                if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png")
            ]
            ground_truth_rows = read_groundtruth(str(sequence_path))
            if len(frame_files) != int(expected_frames):
                parser.error(
                    f"{sequence_id}: found {len(frame_files)} image frames, "
                    f"manifest requires {expected_frames}"
                )
            if len(ground_truth_rows) != int(expected_frames):
                parser.error(
                    f"{sequence_id}: found {len(ground_truth_rows)} GT rows, "
                    f"manifest requires {expected_frames}"
                )
            for filename, hash_key in (
                ("groundtruth.txt", "groundtruth_sha256"),
                ("language.txt", "language_sha256"),
            ):
                expected_hash = sequence_meta.get(hash_key)
                target = sequence_path / filename
                if not target.is_file():
                    parser.error(f"{sequence_id}: missing required file: {target}")
                if not expected_hash:
                    parser.error(f"{sequence_id}: manifest is missing {hash_key}")
                actual_hash = sha256_file(target)
                if actual_hash != expected_hash:
                    parser.error(
                        f"{sequence_id}: {filename} SHA-256 differs from manifest "
                        f"(expected {expected_hash}, got {actual_hash})"
                    )

        model_paths = {
            "yolo": Path(args.yolo_model).expanduser().resolve(),
            "nanotrack_backbone_127": Path(args.backbone_127).expanduser().resolve(),
            "nanotrack_backbone_255": Path(args.backbone_255).expanduser().resolve(),
            "nanotrack_head": Path(args.head_model).expanduser().resolve(),
        }
        for model_name, model_path in model_paths.items():
            if not model_path.is_file():
                parser.error(f"Missing {model_name} RKNN model: {model_path}")

        trace_root.mkdir(parents=True, exist_ok=True)
        output_csv_path = Path(args.output_csv).expanduser().resolve()
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Formal Step-4 B0 export enabled: frozen 12-sequence development "
            "split, D2/conf=0.05/NMS=0.45/max=10, dual trigger, GT init"
        )

    for seq_name, seq_path, seq_meta in selected:
        logger.info(f"===== Evaluating sequence: {seq_name} (mode={args.mode}) =====")
        prompt = read_language_prompt(seq_path)
        logger.info(f"  Prompt: {prompt}")

        evaluator = SingleSequenceEvaluator(
            seq_path=str(seq_path),
            text_prompt=prompt,
            pc_ip=args.pc_ip,
            yolo_model_path=args.yolo_model,
            tracker_model_paths=(args.backbone_127, args.backbone_255, args.head_model),
            score_threshold=args.score_threshold,
            overscan=args.overscan,
            max_frames=args.max_frames,
            kalman_factor=args.kalman_factor,
            anomaly_frames=args.anomaly_frames,
            mode=args.mode,
            fallback_category=args.fallback_category,
            disable_fallback=args.disable_fallback,
            save_video=args.save_video,
            video_output_dir=args.video_output_dir,
            cano_encoder_onnx=args.cano_encoder_onnx,
            cano_model_id=args.cano_model_id,
            cano_score_threshold=args.cano_score_threshold,
            cano_margin_threshold=args.cano_margin_threshold,
            cano_pixel_score_threshold=args.cano_pixel_score_threshold,
            cano_pixel_margin_threshold=args.cano_pixel_margin_threshold,
            cano_pixel_policy=args.cano_pixel_policy,
            cano_pixel_top_k=args.cano_pixel_top_k,
            cano_disable_pixel_fallback=args.cano_disable_pixel_fallback,
            network_timeout=args.network_timeout,
            cano_event_log_dir=args.cano_event_log_dir,
            cano_image_size=args.cano_image_size,
            event_recovery_window=args.event_recovery_window,
            init_from_gt=args.init_from_gt,
            frame_log_dir=args.frame_log_dir,
            b0_trace_dir=args.b0_trace_dir,
            trigger_policy=args.trigger_policy,
            sequence_id=seq_name,
            dataset_source=seq_meta.get("source"),
            yolo_conf_threshold=args.yolo_conf_threshold,
            yolo_nms_iou=args.yolo_nms_iou,
            max_candidates=args.max_candidates,
            degradation_policy=args.degradation_policy,
            detector_policy=args.detector_policy,
            weaknet_resilience=args.weaknet_resilience,
            transport_probe_timeout=args.transport_probe_timeout,
            network_probe_interval=args.network_probe_interval,
        )
        stats = evaluator.run()

        if formal_b0_trace:
            expected_frames = int(seq_meta["frame_count"])
            if int(stats.get("b0_trace_frames", -1)) != expected_frames:
                raise RuntimeError(
                    f"{seq_name}: exported {stats.get('b0_trace_frames')} B0 "
                    f"frames, manifest requires {expected_frames}"
                )
            b0_run_entries.append({
                "sequence_id": seq_name,
                "source": seq_meta.get("source"),
                "frame_count": expected_frames,
                "trace_file": Path(stats["b0_trace"]).name,
                "trace_sha256": stats["b0_trace_sha256"],
            })

        logger.info(f"  {seq_name}: MIoU={stats['miou']:.4f}, FPS={stats['fps']:.2f}, "
                    f"SR={stats['success_rate']:.4f}, ValidGT={stats['iou_count']}/{stats['total_frames']}, "
                    f"VLM_calls={stats['vlm_calls']}, VLM_time={stats['vlm_time']:.2f}s, "
                    f"ReDet={stats['re_detections']}, Lost={stats['lost_count']}")

        # The formal RK3588 export must not depend on pandas being installed.
        if formal_b0_trace:
            output_exists = os.path.exists(args.output_csv)
            with open(args.output_csv, "a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(stats.keys()))
                if not output_exists:
                    writer.writeheader()
                writer.writerow(stats)
        else:
            try:
                import pandas as pd
                df_seq = pd.DataFrame([stats])
                if os.path.exists(args.output_csv):
                    df_existing = pd.read_csv(args.output_csv)
                    df_combined = pd.concat([df_existing, df_seq], ignore_index=True)
                    df_combined.to_csv(args.output_csv, index=False)
                else:
                    df_seq.to_csv(args.output_csv, index=False)
            except ImportError:
                logger.warning("pandas not installed, cannot save CSV")
            except Exception as e:
                logger.error(f"Failed to save CSV: {e}")

    if formal_b0_trace:
        manifest_path = Path(args.sequence_manifest).expanduser().resolve()
        script_path = Path(__file__).resolve()
        b0_manifest = {
            "schema_version": "canoecct-step4-b0-trace-1.0",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "purpose": "Step-4 recovery-event discovery from the frozen B0 tracker",
            "coordinate_system": "zero-based half-open xyxy",
            "frame_indexing": "one-based natural-frame order",
            "protocol": {
                "split": "development",
                "split_seed": 20260909,
                "mode": "edge_only",
                "initialization": "first-frame ground truth",
                "trigger_policy": "dual",
                "score_threshold": B0_SCORE_THRESHOLD,
                "kalman_factor": B0_KALMAN_FACTOR,
                "anomaly_frames": B0_ANOMALY_FRAMES,
                "detector_policy": "D2",
                "yolo_confidence": 0.05,
                "yolo_nms_iou": 0.45,
                "max_candidates": 10,
                "cloud_fallback": False,
                "full_sequences": True,
            },
            "input_manifest": {
                "path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
            },
            "models": {
                model_name: {
                    "path": str(model_path),
                    "sha256": sha256_file(model_path),
                }
                for model_name, model_path in model_paths.items()
            },
            "exporter": {
                "path": str(script_path),
                "sha256": sha256_file(script_path),
            },
            "sequence_count": len(b0_run_entries),
            "total_frame_count": sum(
                entry["frame_count"] for entry in b0_run_entries
            ),
            "sequences": b0_run_entries,
            "summary_csv": str(Path(args.output_csv).expanduser().resolve()),
        }
        b0_manifest_path = trace_root / "b0_trace_manifest.json"
        write_json_atomic(b0_manifest_path, b0_manifest)
        checksum_path = trace_root / "b0_trace_manifest.sha256"
        checksum_path.write_text(
            f"{sha256_file(b0_manifest_path)}  {b0_manifest_path.name}\n",
            encoding="ascii",
        )
        logger.info(f"B0 trace manifest: {b0_manifest_path}")
        logger.info(
            f"Formal B0 export complete: {len(b0_run_entries)} sequences, "
            f"{b0_manifest['total_frame_count']} frames"
        )

    logger.info("Finished processing sequences.")

if __name__ == "__main__":
    main()
