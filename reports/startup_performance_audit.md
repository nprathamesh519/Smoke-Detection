# SmokeVision AI — Startup Performance Audit (Phase 1)

**Generated:** 2026-12-20  
**Hardware:** Windows 11 • NVIDIA GeForce GTX 1650 (4 GB VRAM) • 7.68 GB RAM (`0.29 GB` free during cold measurement) • Python 3.11.9 • PyTorch `2.14.1+cu126`

---

## 1. Actual Measured Cold Startup Breakdown

Measured sequentially in `.\venv\Scripts\python.exe` before optimization:

| Startup Stage | Measured Duration | Percentage of Total | Notes |
| --- | ---: | ---: | --- |
| `import torch` (CUDA DLLs + paging) | **134,921.0 ms (134.9 s)** | **91.9%** | Dominant bottleneck on 8 GB RAM Windows when CUDA DLLs are cold-loaded from disk |
| `import cv2` | 3,209.9 ms (3.2 s) | 2.2% | OpenCV binary load |
| `from backend.main import create_app` | 2,545.7 ms (2.5 s) | 1.7% | FastAPI + routers + services import |
| `ModelService.load_model()` (`SmokeNet-Lite`) | 2,983.9 ms (3.0 s) | 2.0% | Weight load itself took `579.39 ms` once CUDA context initialized |
| First `SmokeNet-Lite` inference (`640×480`) | 1,404.9 ms (1.4 s) | 1.0% | First CUDA kernel JIT / allocation |
| `PersonDetectionService.ensure_loaded()` (`YOLOv8n`) | 1,055.5 ms (1.1 s) | 0.7% | Lazy-loaded only when needed |
| First `YOLOv8n` inference (`640×480`) | 732.1 ms (0.7 s) | 0.5% | Subsequent inferences drop to `29.23 ms` (`~34 FPS`) |
| `FaceDetectionService.ensure_loaded()` (`YuNet`) | 19.8 ms | < 0.1% | `0.22 MB` ONNX model |
| **Total Cold End-to-End** | **146,872.7 ms (146.9 s)** | **100%** | — |

---

## 2. Root Causes Identified

1. **Why the Frontend Showed "AI Server Offline":**
   - On this 8 GB RAM laptop, cold-importing PyTorch CUDA DLLs takes ~20–135 seconds depending on Windows standby memory cache.
   - Because `backend/lifespan.py` loaded `SmokeNet-Lite` synchronously before Uvicorn signaled startup completion, `/health` could not respond until all imports and model loading completed.
2. **Slow Frontend Reconnection (`App.tsx`):**
   - `App.tsx` polled `refreshAll()` only once every **15 seconds**, had no fast exponential backoff retry (`2s → 4s → 6s → 10s`), and fired 4 parallel requests (`/api/system/status`, `/system/gpu`, `/storage/status`, `/api/results`) even while the backend was offline.
   - It also lacked distinct states for `Backend Offline`, `Backend Starting`, `AI Models Loading`, `AI Models Ready`, and `AI Model Error`.
3. **No Single-Command Windows Launcher:**
   - Users had to manually open two separate terminals and start `uvicorn` and `vite` in the right order. If the backend wasn't started first (or took >15s), the browser immediately showed **AI Server Offline**.
4. **Heavy Startup Calls:**
   - `storage_service.get_status_summary()` is already non-blocking (`verify_cloud=false` by default), and `YOLOv8n` + `YuNet` are already lazy-loaded. Ensuring `ModelService` tracks explicit startup states (`BACKEND_STARTING` / `AI_MODELS_LOADING` / `AI_MODELS_READY` / `AI_MODEL_ERROR`) and `/health` stays ultra-lightweight (`< 5 ms` without reloading models) fixes the remaining backend visibility gap.
