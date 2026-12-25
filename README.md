# FASReTrack
Failure-Aware Semantic Target Re-acquisition for UAV Visual Tracking via Edge–Cloud Collaboration

Core research implementation: RK3588 candidate detection and tracking, Dual-OR and Weighted Fusion failure triggers, cloud semantic verification, and network-aware degradation/recovery. This is a source-release candidate, not a verified end-to-end installation. GPU-edge baselines, parameter sweeps, and experiment archives are excluded.

## Setup
Use the original board-compatible RKNN Lite2 runtime (RK3588), and install `edge/requirements.txt`. On the cloud host install `cloud/requirements.txt` with mutually compatible CUDA/PyTorch/Transformers versions and official GroundingDINO. The original cloud launcher retains its model and source hash checks and initializes GroundingDINO even for candidate-only verification. Place `groundingdino_swint_ogc.pth` in `third_party/CloudTrack/models/groundingdino/`. Place the original LLaVA-1.5-13B-HF snapshot in `<model-root>/llava-1.5-13b-hf`; the launcher requires the exact config/index hashes and six weight shards. Model weights are not included. Obtain the exact RKNN detector and three NanoTrack RKNN models from the authors; generic weights are not guaranteed equivalent.

## Launch (from repository root on each host)
Cloud:
```bash
python cloud/start_s4_cloud.py --cloud-root third_party/CloudTrack --model-root /path/to/models --out results/cloud --port 3000
```
Gateway (Linux shell; set CLOUD_HOST to your cloud address):
```bash
export PYTHONPATH="$PWD/third_party/CloudTrack:$PYTHONPATH"
python gateway/server.py --backend-ip "http://$CLOUD_HOST" --backend-port 3000 --listen-port 9999
```
Install gateway requirements separately. Use a trusted private network; these research services are not hardened for public Internet exposure.

Edge (set GATEWAY_HOST and DATA_ROOT to actual values):
```bash
mkdir -p results
S9_WEIGHTED=0 python edge/eval_fasretrack.py --pc_ip "$GATEWAY_HOST" --data_root "$DATA_ROOT" --sequence_manifest datasets/FASReTrack-60/split.json --split test --mode ours --yolo_model /path/to/best.rknn --backbone_127 /path/to/backbone_127.rknn --backbone_255 /path/to/backbone_255.rknn --head_model /path/to/head.rknn --detector_policy D2 --yolo_conf_threshold 0.05 --yolo_nms_iou 0.45 --max_candidates 10 --score_threshold 0.70 --kalman_factor 3.5 --anomaly_frames 3 --trigger_policy dual --overscan 50 --network_timeout 30 --fallback_category person --disable_fallback --degradation_policy safe_defer --transport_probe_timeout 1 --network_probe_interval 30 --weaknet_resilience --output_csv results/dual_or.csv --refuse_existing_output
```
For Weighted Fusion use the same command with `S9_WEIGHTED=1` and `--output_csv results/weighted_fusion.csv`. The frozen fusion implementation uses weight 0.60, threshold 0.10 and a strict greater-than comparison. This entry point supports NL initialization; it does not implement the BB+NL or GPU-edge evaluation protocols.

## Dataset
See `datasets/FASReTrack-60/`. The 12 development and 48 validation sequences are fixed; the internal split key `test` denotes validation. Original video frames and ground truth must be obtained separately. Use the manifest relative paths, `color/`, `groundtruth.txt` and `language.txt` layout. The 60 language files match the frozen SHA-256 records. Check redistribution permissions before making the descriptions public.

## Provenance and limitations
The evaluator is derived from the final unified weak-network source. Only its fusion import path and gateway address default were changed. Seven frozen cloud files and the fusion module are byte-identical to the supplied sources. The bundled CloudTrack subset supports the intended launcher path, not the full upstream CLI or unrelated detectors. Static syntax and hash checks are not hardware execution tests. Exact dependencies and model availability remain to be verified. See THIRD_PARTY_NOTICES.md. Author-code licensing is pending author approval.
