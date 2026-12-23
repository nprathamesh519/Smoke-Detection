# SmokeVision AI — Complete System Audit (Phase A)

**Generated:** 2026-12-20  
**Workspace:** `C:\Users\prath\OneDrive\Desktop\Smoke`  
**Status:** Phase A Complete — **No large models downloaded yet; `checkpoints/best_model.pth` untouched.**

---

## 1. Live Hardware & Environment Snapshot

| Resource | Measured Value | Notes |
| --- | --- | --- |
| GPU | NVIDIA GeForce GTX 1650 | CUDA active (`PyTorch 2.14.1+cu126`) |
| GPU VRAM | **3,296.5 MB free / 4,095.7 MB total** | Enough for sequential lightweight models |
| System RAM | **0.29 GB free / 7.68 GB total** | **Critical bottleneck** — heavy parallel model loading risks Windows `WinError 1455` paging-file exhaustion |
| Disk Free | **196.28 GB** | Sufficient for lightweight model weights and test outputs |
| Java | `jdk-17.0.18.8-hotspot` | Installed |
| `mkcert` | Installed (WinGet package) | Available for local HTTPS mobile camera setup |
| Android SDK | `ANDROID_HOME` / `ANDROID_SDK_ROOT` empty | Not installed; `mobile/android/gradlew.bat` missing |

---

## 2. What Already Works

### Trained Smoke Enhancement (`SmokeNet-Lite`)
- **Checkpoint:** `checkpoints/best_model.pth` (`13,840,453` bytes, Epoch 21, `1,135,611` parameters, FP32).
- **Latest checkpoint:** `checkpoints/latest_checkpoint.pth` (`13,847,843` bytes).
- **Verified Phase 5 Evaluation Results (`outputs/evaluation/validation_summary.json`):**
  - **RESIDE ITS validation (1,400 pairs):** Input PSNR `14.48 dB` → Enhanced `25.77 dB` (`+11.29 dB`), Input SSIM `0.7686` → Enhanced `0.9350`.
  - **HCGAN validation (44 pairs):** Input SSIM `0.5673` → Enhanced `0.8059` (`+0.2386`).
  - **Fo-Haze held-out test (200 pairs):** Input PSNR `10.19 dB` → Enhanced `21.90 dB` (`+11.71 dB`), Input SSIM `0.4620` → Enhanced `0.7617`.
- **Measured GTX 1650 Inference Speed (`outputs/evaluation/inference_benchmark.md`):**
  - `256×256`: `20.18 ms` avg infer (`45.27` single-frame FPS, `80.59 MB` peak VRAM)
  - `512×512`: `47.97 ms` avg infer (`16.21` single-frame FPS, `306.36 MB` peak VRAM)
  - `720p → 256×256` letterbox pipeline: `74.35 ms` (`~13.45` single-frame FPS)

### FastAPI Backend (`backend/`)
- **Services:** `camera_service.py`, `frame_processor.py`, `model_service.py`, `performance_monitor.py`, `storage_service.py`, `stream_manager.py`, `video_job_service.py`, `video_service.py`.
- **API Routers:** `camera.py`, `evaluation.py`, `frames.py`, `model.py`, `security.py`, `streams.py`, `system.py`, `videos.py`.
- **Strengths:** Single-load model lifecycle (`load_count == 1`), bounded queue (`max_frame_queue = 2`), LAN token authentication (`X-API-Token`), MJPEG streams (`/api/stream/original`, `/enhanced`, `/compare`), video enhancement jobs, and single-image enhancement.

### React Frontend (`frontend/`)
- **Pages:** `Dashboard.tsx`, `ImproveVideo.tsx`, `LiveCamera.tsx`, `MobileCamera.tsx` (`/mobile-camera`), `Results.tsx`, `ModelPerformance.tsx`, `Settings.tsx`, `Help.tsx`.
- **Strengths:** White/ice-blue UI, camera device selector, dark/blocked-frame warning, real latency reporting (`sync=true`), offline QR code for phone HTTPS URL, Vite HTTPS proxy (`vite.config.ts`).

### Legacy & Mobile
- **Streamlit fallback (`dashboard/`):** Preserved.
- **Android Kotlin project (`mobile/android/`):** Source preserved; **APK not built yet** (missing Android SDK / Gradle wrapper).

---

## 3. Installed vs Missing Python Dependencies

| Package | Status | Needed For |
| --- | --- | --- |
| `fastapi`, `uvicorn`, `websockets`, `cv2`, `PIL`, `torch`, `streamlit` | **Installed** | Existing backend, WebSocket alerts, OpenCV, SmokeNet-Lite |
| `ultralytics` | **Missing** | Person detection (YOLOv8n / YOLO11n) & ByteTrack |
| `scipy` | **Missing** | Optional tracker matching / evaluation utilities |
| `onnxruntime`, `mediapipe`, `facenet_pytorch`, `insightface` | **Missing** | Face detection candidates (OpenCV YuNet/Haar works with `cv2` alone!) |
| `gfpgan`, `basicsr`, `realesrgan` | **Missing** | Face enhancement (heavy; `basicsr` has known PyTorch/torchvision compatibility risk on Python 3.11 + Torch 2.14) |
| `lap`, `filterpy`, `supervision` | **Missing** | Optional tracking helpers |

---

## 4. Datasets & Annotation Gap

- **Available manifests (`dataset/metadata/`):**
  - `paired_manifest.csv`, `processed_paired_manifest.csv`, `unpaired_manifest.csv`, `dataset_splits.json`, `archive_inventory.json`.
- **Critical Limitation:** A recursive scan of `dataset/` found **0 `.txt` or `.xml` bounding-box annotation files**. Existing datasets (`RESIDE ITS`, `HCGAN`, `Fo-Haze`, `SMOKE_unpaired_training`) contain image-restoration pairs/unpaired images, **not** person or face bounding-box ground truth.
- **Impact:** Computing honest **Precision, Recall, F1, mAP@50, and mAP@50:95** requires a separate annotated test dataset (for example, a small licensed person-detection validation subset or user-provided annotated smoke/haze video). Existing unannotated images must **not** be treated as ground truth.

---

## 5. Recommended Hardware-Safe Additional Models (Not Downloaded Yet)

Given **4 GB VRAM** and **7.68 GB RAM** (`0.29 GB` free during audit):

| Module | Recommended Lightweight Option | Est. Weight Size | Runtime Notes |
| --- | --- | --- | --- |
| Smoke Enhancement | Existing `SmokeNet-Lite` (`best_model.pth`) | `13.2 MB` (already on disk) | Keep untouched; `~81 MB` VRAM at `256×256` |
| Person Detection | **YOLOv8n** (`yolov8n.pt`, via `ultralytics`) | `~6.2 MB` | Filters to `class == 0` (`person`), runs cleanly on GTX 1650 |
| People Tracking | **Lightweight ByteTrack-style / IoU+Kalman tracker** (pure NumPy/SciPy, zero extra model weights) OR `ultralytics` built-in ByteTrack | `0 MB` | Distinguishes visible count, unique session IDs, and total events |
| Face Detection | **OpenCV YuNet** (`face_detection_yunet_2023mar.onnx`, MIT/Apache-safe) or OpenCV Haar fallback | `~0.23 MB` | Runs directly in existing `cv2` (`opencv-python 5.1`), near-zero extra RAM/VRAM |
| Face Enhancement | **Lightweight conservative restoration / GFPGAN evaluation** (check `basicsr` + Torch 2.14 compatibility first!) | `~330 MB` (GFPGAN v1.4) | **High risk** on `0.29 GB` free RAM + Torch `2.14.1`; recommend verifying free RAM and testing standalone ONNX/lightweight enhancer before committing to `basicsr` |
| Real-Time Alerts | Existing `websockets` + FastAPI WebSocket endpoint | `0 MB` | Deduplicated per tracked ID; zero fake alerts |

---

## 6. Required Additive Backend & Frontend Changes (Phases B–L)

- **New Backend Services (`backend/services/`):**
  - `smoke_enhancement_service.py` (thin wrapper reusing existing `FrameProcessor`/`ModelService`)
  - `person_detection_service.py`
  - `person_tracking_service.py`
  - `face_detection_service.py`
  - `face_enhancement_service.py`
  - `alert_service.py`
  - `unified_ai_pipeline.py` (lazy model loading, sequential GPU execution, 3 operating modes)
- **New Backend API Routers (`backend/api/`):**
  - `detection.py`, `tracking.py`, `faces.py`, `alerts.py` (including WebSocket `/api/alerts/ws`)
- **React Pages (`frontend/src/pages/`):**
  - Update `Dashboard`, `LiveCamera`, `ModelPerformance`, `Settings` (add real feature toggles & mode selector).
  - Add `Detection Results` and `Alerts` views.
- **Android (`mobile/android/`):**
  - Blocked for APK compilation until Android Studio / SDK Platform 35 / `gradlew.bat` are installed; browser `/mobile-camera` remains available.

---

## 7. Key Risks Identified

1. **Critically low free RAM (`0.29 GB` free during audit):** Close unused heavy apps before running multi-model inference or installing Python packages.
2. **No person/face bounding-box annotations in `dataset/`:** mAP/Precision/Recall evaluation cannot be computed honestly until an annotated dataset is supplied.
3. **`gfpgan` / `basicsr` compatibility risk:** `basicsr` relies on older `torchvision` APIs that commonly fail with PyTorch `2.14.1` and Python `3.11` without patching or an ONNX alternative.
4. **Real-world dense smoke limitation:** SmokeNet-Lite improves light haze and thin smoke; completely opaque smoke blocks scene light and cannot guarantee person or face detection.
5. **Android APK toolchain gap:** Android SDK and Gradle wrapper are missing, so APK build cannot be verified until installed.
