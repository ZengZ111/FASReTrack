#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ECCT-only profiled PC gateway.

0x00: full-frame cloud detector + original CloudTrack-style LLaVA path
0x01: RK3588 D2 candidate crops + ECCT binary LLaVA verification
0x04: full-frame cloud detector + ECCT binary LLaVA verification (w/o edge screening)

The response profile is measurement-only and never participates in decisions.
"""
import argparse
import io
import json
import socket
import time
import threading
from PIL import Image, UnidentifiedImageError
from loguru import logger

from cloud_track.rpc_communication.rpc_wrapper import RpcWrapper


class VLMGateway:
    def __init__(self, backend_ip, backend_port=3000, listen_ip="0.0.0.0",
                 listen_port=9999, socket_timeout=30.0):
        self.backend = RpcWrapper(backend_ip, int(backend_port))
        self.listen_ip = listen_ip
        self.listen_port = int(listen_port)
        self.socket_timeout = float(socket_timeout)
        self.server_socket = None
        # The original gateway served one persistent edge connection inline.
        # Under severe loss, a stale connection could therefore prevent accept()
        # from servicing recovery probes.  v2 handles connections concurrently.
        # Cloud/backend calls remain serialized because RpcWrapper/model serving
        # is not assumed to be thread-safe.
        self.backend_lock = threading.Lock()

    def _recv_exact(self, conn, n):
        if n < 0:
            raise ValueError(f"negative receive length: {n}")
        data = bytearray()
        while len(data) < n:
            chunk = conn.recv(n - len(data))
            if not chunk:
                raise ConnectionError(
                    f"connection closed with {len(data)}/{n} bytes received"
                )
            data.extend(chunk)
        return bytes(data)

    def _recv_u32(self, conn):
        return int.from_bytes(self._recv_exact(conn, 4), "big")

    def _recv_blob(self, conn, n, label, max_bytes):
        if n <= 0 or n > max_bytes:
            raise ValueError(f"invalid {label} length: {n}")
        return self._recv_exact(conn, n)

    def _decode_image(self, payload, label):
        # JPEG normally starts FF D8; PNG starts 89 50 4E 47.  Do not rely on
        # packet-loss behaviour to validate framing: TCP should deliver an intact
        # byte stream or fail the connection.
        if not (payload.startswith(b"\xff\xd8") or payload.startswith(b"\x89PNG")):
            raise ValueError(
                f"{label} payload does not start with a supported image signature "
                f"(len={len(payload)})"
            )
        try:
            image = Image.open(io.BytesIO(payload))
            image.load()
            return image.convert("RGB")
        except UnidentifiedImageError as exc:
            raise ValueError(f"invalid encoded image in {label} (len={len(payload)})") from exc

    def _send_json(self, conn, data):
        body = json.dumps(data).encode("utf-8")
        conn.sendall(len(body).to_bytes(4, "big") + body)
        return len(body) + 4

    def start(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.listen_ip, self.listen_port))
        self.server_socket.listen(32)
        logger.info(
            f"ECCT weak-net v2 gateway listening on {self.listen_ip}:{self.listen_port}; "
            f"threaded connections, idle socket timeout={self.socket_timeout:.1f}s"
        )

        while True:
            conn, addr = self.server_socket.accept()
            worker = threading.Thread(
                target=self._handle_connection, args=(conn, addr), daemon=True
            )
            worker.start()

    def _handle_connection(self, conn, addr):
        logger.info(f"Connection from {addr}")
        conn.settimeout(self.socket_timeout)
        with conn:
            while True:
                try:
                    header = self._recv_exact(conn, 5)
                    if not header:
                        break
                    request_started = time.perf_counter()
                    magic = int.from_bytes(header[:4], "big")
                    req_type = header[4]
                    if magic != 0xCAFEBABE:
                        raise ValueError(f"invalid magic {hex(magic)}")

                    if req_type == 0x00:
                        cat_len = self._recv_u32(conn)
                        category = self._recv_blob(conn, cat_len, "category", 64 * 1024).decode("utf-8")
                        desc_len = self._recv_u32(conn)
                        description = self._recv_blob(conn, desc_len, "description", 1024 * 1024).decode("utf-8")
                        img_len = self._recv_u32(conn)
                        img_bytes = self._recv_blob(conn, img_len, "full-frame image", 32 * 1024 * 1024)
                        image = self._decode_image(img_bytes, "full-frame image")

                        with self.backend_lock:
                            result = self.backend.run_inference_profiled(
                                image, category, description, False
                            )
                        profile = dict(result.get("profile", {}))
                        profile["gateway_total_ms"] = (
                            time.perf_counter() - request_started
                        ) * 1000.0
                        boxes = []
                        for box, score in zip(
                            result.get("boxes", []), result.get("scores", [])
                        ):
                            vals = [float(v) for v in box[:4]]
                            vals.append(float(score))
                            boxes.append(vals)
                        self._send_json(conn, {
                            "boxes": boxes,
                            "justifications": result.get("justifications", []),
                            "profile": profile,
                        })

                    elif req_type == 0x01:
                        desc_len = self._recv_u32(conn)
                        description = self._recv_blob(conn, desc_len, "description", 1024 * 1024).decode("utf-8")
                        num_crops = self._recv_u32(conn)
                        if num_crops > 64:
                            raise ValueError(f"invalid crop count: {num_crops}")
                        images = []
                        for crop_index in range(num_crops):
                            crop_len = self._recv_u32(conn)
                            crop_bytes = self._recv_blob(
                                conn, crop_len, f"crop[{crop_index}]", 8 * 1024 * 1024
                            )
                            images.append(
                                self._decode_image(crop_bytes, f"crop[{crop_index}]")
                            )
                        if images:
                            with self.backend_lock:
                                result = self.backend.run_vlm_only_batch_profiled(
                                    images, description
                                )
                        else:
                            result = {"results": [], "profile": {}}
                        pairs = result.get("results", [])
                        profile = dict(result.get("profile", {}))
                        profile["gateway_total_ms"] = (
                            time.perf_counter() - request_started
                        ) * 1000.0
                        self._send_json(conn, {
                            "matches": [bool(r[0]) for r in pairs],
                            "justifications": [str(r[1]) for r in pairs],
                            "profile": profile,
                        })
                    elif req_type == 0x7F:
                        # Lightweight transport/application health probe.
                        # No image payload and no cloud/VLM inference.
                        self._send_json(conn, {"ok": True, "probe": "ecct_gateway"})

                    elif req_type == 0x04:
                        # Full-frame ECCT ablation: upload the full frame once,
                        # generate candidate boxes in the cloud, but verify them
                        # with the same ECCT binary semantic prompt as req 0x01.
                        cat_len = self._recv_u32(conn)
                        category = self._recv_blob(conn, cat_len, "category", 64 * 1024).decode("utf-8")
                        desc_len = self._recv_u32(conn)
                        description = self._recv_blob(conn, desc_len, "description", 1024 * 1024).decode("utf-8")
                        img_len = self._recv_u32(conn)
                        img_bytes = self._recv_blob(conn, img_len, "full-frame image", 32 * 1024 * 1024)
                        image = self._decode_image(img_bytes, "full-frame image")

                        with self.backend_lock:
                            result = self.backend.run_fullframe_ecct_profiled(
                                image, category, description, False
                            )
                        profile = dict(result.get("profile", {}))
                        profile["gateway_total_ms"] = (
                            time.perf_counter() - request_started
                        ) * 1000.0

                        boxes = []
                        for box, score in zip(
                            result.get("boxes", []), result.get("scores", [])
                        ):
                            vals = [float(v) for v in box[:4]]
                            vals.append(float(score))
                            boxes.append(vals)

                        self._send_json(conn, {
                            "boxes": boxes,
                            "justifications": [
                                str(x) for x in result.get("justifications", [])
                            ],
                            "profile": profile,
                        })
                    else:
                        raise ValueError(f"unsupported ECCT request type {req_type}")

                except socket.timeout:
                    logger.warning(f"Socket timeout from {addr}")
                    break
                except (ConnectionResetError, BrokenPipeError, ConnectionError) as exc:
                    logger.warning(f"Connection ended: {exc}")
                    break
                except (ValueError, UnicodeDecodeError, UnidentifiedImageError) as exc:
                    logger.warning(f"Gateway rejected incomplete/invalid request from {addr}: {exc}")
                    break
                except Exception as exc:
                    logger.exception(f"Gateway request failed: {exc}")
                    break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend-ip", required=True, help="e.g. http://192.168.0.10")
    p.add_argument("--backend-port", type=int, default=3000)
    p.add_argument("--listen-ip", default="0.0.0.0")
    p.add_argument("--listen-port", type=int, default=9999)
    p.add_argument("--socket-timeout", type=float, default=30.0)
    args = p.parse_args()
    VLMGateway(
        args.backend_ip, args.backend_port, args.listen_ip,
        args.listen_port, args.socket_timeout,
    ).start()


if __name__ == "__main__":
    main()
