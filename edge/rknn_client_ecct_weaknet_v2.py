#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ECCT-only RK3588 client with measurement metadata.

Decision semantics are unchanged. Profiling fields are stored in attributes and
are never used to choose candidates.
"""
import json
import socket
import time
import cv2


class VLMClient:
    def __init__(self, pc_ip, pc_port=9999, timeout_seconds=30.0, connect_timeout_seconds=1.0):
        self.pc_ip = pc_ip
        self.pc_port = int(pc_port)
        self.timeout_seconds = float(timeout_seconds)
        self.connect_timeout_seconds = float(connect_timeout_seconds)
        self.sock = None
        self.rpc_attempts = self.rpc_completed = self.rpc_failed = 0
        self.sent_complete_bytes = self.completed_payload_bytes = self.attempt_payload_bytes = 0
        self.last_rpc_failed = False
        self.last_profile = {}
        self.last_response_bytes = 0
        self.last_edge_gateway_rtt_ms = 0.0

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def connect(self):
        self.close()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # Keep TCP establishment bounded independently from the semantic RPC
        # safety timeout.  A weak link must not stall the tracking loop for
        # tens of seconds merely while opening a socket.
        self.sock.settimeout(self.connect_timeout_seconds)
        try:
            self.sock.connect((self.pc_ip, self.pc_port))
        except Exception:
            self.close()
            raise
        # Once connected, semantic send/receive may use the longer safety bound.
        self.sock.settimeout(self.timeout_seconds)

    def _ensure_connected(self):
        if self.sock is None:
            self.connect()

    def _begin_request(self):
        self.last_profile = {}
        self.last_response_bytes = 0
        self.last_edge_gateway_rtt_ms = 0.0
        return time.perf_counter()

    def _finish_request(self, started, resp):
        self.last_edge_gateway_rtt_ms = (time.perf_counter() - started) * 1000.0
        self.last_profile = dict((resp or {}).get("profile", {}))
        self.last_profile["edge_gateway_rtt_ms"] = self.last_edge_gateway_rtt_ms

    def _request_roundtrip(self, payload):
        """Send one framed request; invalidate the TCP socket on any I/O failure."""
        self.rpc_attempts += 1
        self.attempt_payload_bytes += len(payload)
        self.last_rpc_failed = False
        started = self._begin_request()
        try:
            self._ensure_connected()
            self.sock.sendall(payload)
            self.sent_complete_bytes += len(payload)
            resp = self._recv_json()
            key = "matches" if payload[4] == 1 else "boxes"
            if not isinstance(resp, dict) or resp.get("error") or not isinstance(resp.get(key), list):
                raise ValueError("invalid semantic response")
            self._finish_request(started, resp)
            self.rpc_completed += 1
            self.completed_payload_bytes += len(payload)
            return resp
        except (OSError, ValueError, ConnectionError):
            self.rpc_failed += 1
            self.last_rpc_failed = True
            self.close()
            raise

    def audit_stats(self):
        return dict(rpc_attempts=self.rpc_attempts, rpc_completed=self.rpc_completed,
                    rpc_failed=self.rpc_failed, fully_sent_payload_bytes=self.sent_complete_bytes,
                    completed_payload_bytes=self.completed_payload_bytes,
                    attempted_payload_bytes=self.attempt_payload_bytes)

    def filter_boxes(self, image, boxes, description, overscan=50):
        crops_jpegs = []
        h, w = image.shape[:2]
        for box in boxes:
            if len(box) < 4:
                continue
            x1, y1, x2, y2 = box[:4]
            x1_e = int(max(0, x1 - overscan))
            y1_e = int(max(0, y1 - overscan))
            x2_e = int(min(w, x2 + overscan))
            y2_e = int(min(h, y2 + overscan))
            crop = image[y1_e:y2_e, x1_e:x2_e]
            if crop.size == 0:
                continue
            ok, jpeg_buf = cv2.imencode(
                ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85]
            )
            if ok:
                crops_jpegs.append(jpeg_buf.tobytes())
        if not crops_jpegs:
            self.last_profile = {"num_crops": 0, "request_kind": "candidate_batch"}
            self.last_response_bytes = 0
            self.last_edge_gateway_rtt_ms = 0.0
            return [], [], 0

        desc_bytes = description.encode("utf-8")
        payload = bytearray()
        payload += (0xCAFEBABE).to_bytes(4, "big")
        payload += (0x01).to_bytes(1, "big")
        payload += len(desc_bytes).to_bytes(4, "big")
        payload += desc_bytes
        payload += len(crops_jpegs).to_bytes(4, "big")
        for jpg_data in crops_jpegs:
            payload += len(jpg_data).to_bytes(4, "big")
            payload += jpg_data

        sent_bytes = len(payload)
        resp = self._request_roundtrip(payload)
        return (
            resp.get("matches", []) if resp else [],
            resp.get("justifications", []) if resp else [],
            sent_bytes,
        )

    def detect_and_filter(self, image, category, description, overscan=50):
        ok, jpeg_buf = cv2.imencode(
            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
        if not ok:
            return [], [], 0
        jpg_data = jpeg_buf.tobytes()
        cat_bytes = category.encode("utf-8")
        desc_bytes = description.encode("utf-8")
        payload = bytearray()
        payload += (0xCAFEBABE).to_bytes(4, "big")
        payload += (0x00).to_bytes(1, "big")
        payload += len(cat_bytes).to_bytes(4, "big")
        payload += cat_bytes
        payload += len(desc_bytes).to_bytes(4, "big")
        payload += desc_bytes
        payload += len(jpg_data).to_bytes(4, "big")
        payload += jpg_data

        sent_bytes = len(payload)
        resp = self._request_roundtrip(payload)
        if resp is None:
            return [], [], sent_bytes
        return resp.get("boxes", []), resp.get("justifications", []), sent_bytes

    def _recv_exact(self, n):
        chunks = []
        received = 0
        while received < n:
            chunk = self.sock.recv(n - received)
            if not chunk:
                raise ConnectionError("Connection closed while receiving response")
            chunks.append(chunk)
            received += len(chunk)
        return b"".join(chunks)

    def _recv_json(self):
        raw_len = self._recv_exact(4)
        msg_len = int.from_bytes(raw_len, "big")
        if msg_len <= 0 or msg_len > 16 * 1024 * 1024:
            raise ValueError(f"invalid gateway JSON length: {msg_len}")
        body = self._recv_exact(msg_len)
        self.last_response_bytes = msg_len + 4
        return json.loads(body.decode("utf-8"))
