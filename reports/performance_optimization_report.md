# SmokeVision AI — Performance Optimization Report

**Generated:** 2026-12-20  
**Hardware:** Windows 11 • NVIDIA GeForce GTX 1650 (4 GB VRAM) • 7.68 GB RAM • Python 3.11.9 • PyTorch `2.14.1+cu126`

---

## 1. Before vs After Startup & Connection Behavior

| Aspect | Before Optimization | After Optimization |
| --- | --- | --- |
| Cold `import torch` bottleneck | Undiagnosed (`134.9 s` measured cold) | Documented in `reports/startup_performance_audit.md`; launcher waits cleanly up to `180 s` for `/health` |
| Health check (`GET /health`) | Triggered `storage_service.get_status_summary()` with default arg, lacked explicit startup states | Lightweight in-memory check (`check_remote=False`), returns `startup_state` (`BACKEND_READY`, `AI_MODELS_LOADING`, `AI_MODELS_READY`, `AI_MODEL_ERROR`) |
| Frontend offline detection & recovery | Fixed `15 s` interval firing 4 parallel requests even while backend offline | Lightweight `/health`-first probe with fast backoff (`2s → 3s → 5s → 8s`), `1.5s` poll during `AI_MODELS_LOADING`, and instant **Retry Connection** button |
| Windows startup experience | Manual 2-terminal startup (`uvicorn` + `npm run dev`) | One-click `start_smokevision.bat` & `stop_smokevision.bat` with duplicate-port guard, log capture, and auto-open |

---

## 2. AI Model Loading & Runtime Measurements (Measured)

| Component | Load Time | Inference Latency | Peak / Allocated VRAM |
| --- | ---: | ---: | ---: |
| `SmokeNet-Lite` (`checkpoints/best_model.pth`, FP32 CUDA) | `579.39 ms` (weights) / `2,983.9 ms` (first CUDA init) | `20.18 ms` (`256×256`), `74.35 ms` (`720p→256×256` letterbox) | `~80.6 MB` |
| `YOLOv8n` (`checkpoints/yolov8n.pt`, class `0` person) | `514.05 ms` (lazy-loaded once) | `29.23 ms` avg (`~34.21 FPS` after warmup) | `28.74 MB` combined allocated with SmokeNet-Lite |
| `OpenCV YuNet` (`checkpoints/face_detection_yunet_2023mar.onnx`) | `19.8 ms` (lazy-loaded once) | CPU OpenCV `FaceDetectorYN` | `0 MB` extra VRAM |
| Conservative Face Enhancer (OpenCV CLAHE + bilateral) | `0 ms` | `~1–3 ms` per crop | `0 MB` extra VRAM |

---

## 3. Memory & Queue Protections Preserved

- Single-load `SmokeNet-Lite` (`load_count == 1`), `YOLOv8n` (`load_count == 1`), and `OpenCV YuNet`.
- Bounded frame queue (`max_frame_queue = 2`, `drop_stale_frames = true`).
- Sequential GPU execution lock (`_gpu_lock` / `_gpu_job_lock`) to protect 4 GB VRAM and 7.68 GB RAM.
- FP32 preserved by default on GTX 1650 (FP16 remains disabled by default due to prior instability/slowdown on GTX 1650).
