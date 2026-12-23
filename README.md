# AI-Based See Through Smoke System (SmokeVision AI)

> **Current Stage:** Trained `SmokeNet-Lite` CNN (`Epoch 21`, FP32 CUDA) + FastAPI Backend + React Web Application (Streamlit fallback preserved).  
> **Checkpoint:** `checkpoints/best_model.pth` (1,135,611 parameters).

---

## 1. Project Introduction

The **AI-Based See Through Smoke System** is a local-GPU-accelerated computer vision platform designed to accept a 720p live MJPEG video stream from an Android smartphone over local Wi-Fi, run smoke/haze enhancement through a trained PyTorch Convolutional Neural Network (CNN) on a Windows NVIDIA GPU, and display the original and enhanced video streams side by side in a Streamlit monitoring dashboard.

Phase 1 establishes the verified engineering foundation: workspace layout, Python 3.11 virtual environment, CUDA-enabled PyTorch diagnostics with CPU fallback, private Supabase Storage integration with local SSD resilience, FastAPI backend, Streamlit dashboard, logging, security controls, and automated pytest verification.

---

## 2. Problem Statement

Heavy smoke and haze scatter light and obscure critical visual detail during indoor/outdoor visibility hazards, reducing contrast, washing out edges, and obscuring obstacles. Real-time recovery requires low-latency frame handling, aspect-ratio-safe preprocessing, and local GPU acceleration without transmitting sensitive live camera frames to external cloud servers.

---

## 3. Proposed Solution

- **Edge-to-Laptop Capture:** An Android smartphone streams 720p (`1280 × 720`) MJPEG video over local Wi-Fi to a Windows laptop.
- **Bounded Low-Latency Pipeline:** A bounded frame queue (`max_frame_queue: 2`, `drop_stale_frames: true`) drops stale frames to prevent latency buildup.
- **Aspect-Ratio-Safe CNN Input:** Frames are letterbox-resized to `256 × 256` for CNN inference and reconstructed back to `1280 × 720` without permanent distortion.
- **Local NVIDIA GPU Inference:** PyTorch executes inference locally on CUDA (with automatic CPU fallback when unavailable).
- **Hybrid Storage Architecture:** Raw dataset ZIP archives are backed up to a **private** Supabase Storage bucket (`smoke-datasets`), while dataset preprocessing, training, checkpoints, and live runtime operate directly on the local SSD.

---

## 4. System Architecture

```text
+-------------------+      Local Wi-Fi (MJPEG)      +----------------------+
|  Android Camera   | ----------------------------> |   FastAPI Backend    |
|  720p @ 30 FPS    |                               |  (Bounded Queue: 2)  |
+-------------------+                               +----------+-----------+
                                                               |
                                                               v
                                                    +----------------------+
                                                    | OpenCV Preprocessing |
                                                    |  Letterbox 256x256   |
                                                    +----------+-----------+
                                                               |
                                                               v
+-------------------+       Side-by-Side Feed       +----------------------+
|Streamlit Dashboard| <---------------------------- |  PyTorch CNN Model   |
|  (Port 8501)      |      Reconstructed 720p       |  Local NVIDIA CUDA   |
+-------------------+                               +----------------------+

Storage Architecture:
  - Local SSD         : Extracted datasets, processed splits, checkpoints, logs
  - Supabase Storage  : Private bucket `smoke-datasets` (ZIP archive backups)
```

---

## 5. Technology Stack

| Component | Technology |
| --- | --- |
| Runtime | Python 3.11 |
| Deep Learning | PyTorch + Torchvision (NVIDIA CUDA) |
| Computer Vision | OpenCV, NumPy, Pillow |
| Backend API | FastAPI + Uvicorn + Pydantic |
| Monitoring UI | Streamlit |
| Cloud Backup | Supabase Storage (Private Bucket, Mumbai region) |
| Configuration | PyYAML, python-dotenv |
| Testing | Pytest + HTTPX |

---

## 6. Project Folder Structure

```text
Smoke/
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── camera.py
│   │   ├── health.py
│   │   ├── inference.py
│   │   └── system.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── response.py
│   └── services/
│       ├── __init__.py
│       ├── camera_service.py
│       ├── model_service.py
│       ├── storage_service.py
│       └── video_service.py
├── checkpoints/
├── config/
│   └── settings.yaml
├── dashboard/
│   ├── __init__.py
│   ├── app.py
│   ├── components/
│   │   ├── __init__.py
│   │   ├── cards.py
│   │   ├── data_client.py
│   │   └── styles.py
│   └── pages/
│       ├── __init__.py
│       └── views.py
├── dataset/
│   ├── metadata/
│   ├── processed/
│   │   ├── reside/{train,validation,test}/
│   │   └── smoke/{train,validation,test}/
│   └── raw/
│       ├── reside/ITS/
│       └── smoke/{unpaired,paired,test}/
├── logs/
├── mobile/
│   └── README.md
├── models/
│   ├── __init__.py
│   ├── cnn_model.py
│   └── inference.py
├── outputs/
├── tests/
│   ├── test_api.py
│   ├── test_gpu_utils.py
│   ├── test_storage_and_logging.py
│   └── test_structure_and_config.py
├── training/
│   ├── __init__.py
│   ├── dataset_loader.py
│   ├── evaluate.py
│   ├── preprocess.py
│   └── train.py
├── utils/
│   ├── __init__.py
│   ├── gpu_utils.py
│   ├── image_utils.py
│   ├── logger.py
│   ├── performance.py
│   └── storage_manager.py
├── .env.example
├── .gitignore
├── check_environment.py
├── main.py
├── README.md
└── requirements.txt
```

---

## 7. Environment Installation (Windows PowerShell)

```powershell
# 1. Verify Python 3.11
python --version

# 2. Create virtual environment
python -m venv venv

# 3. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 4. Upgrade pip
python -m pip install --upgrade pip

# 5. Install CUDA-enabled PyTorch & Torchvision (see Section 8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 6. Install remaining dependencies
pip install -r requirements.txt
```

---

## 8. CUDA Setup

Check your NVIDIA driver compatibility first:

```powershell
nvidia-smi
```

Install the matching official PyTorch CUDA build from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/). PyTorch wheel builds (`cu126`) bundle the required CUDA runtime libraries, so a separate standalone CUDA Toolkit installation is not needed for inference or training.

---

## 9. GPU Verification

Run the diagnostic script inside the activated virtual environment:

```powershell
.\venv\Scripts\python.exe check_environment.py
```

This reports Python, OS, PyTorch, OpenCV, CUDA availability, CUDA runtime version, NVIDIA GPU name, VRAM, system RAM, available SSD storage, and executes a real PyTorch tensor computation check (`SUCCESS`, `WARNING` on CPU fallback, or `ERROR`).

---

## 10. Supabase Configuration

Existing Supabase project details:
- **Project Name:** AI Smoke project
- **Project Ref:** `onjzamgxnlxmhbmtdibh`
- **URL:** `https://onjzamgxnlxmhbmtdibh.supabase.co`
- **Region:** South Asia (Mumbai)
- **Bucket:** `smoke-datasets` (**PRIVATE**)

Configure local credentials safely:

```powershell
Copy-Item .env.example .env
# Edit .env locally and add your SUPABASE_SECRET_KEY (never commit .env)
```

If the `smoke-datasets` bucket has not been created yet:
1. Open the Supabase Dashboard for project `onjzamgxnlxmhbmtdibh`.
2. Go to **Storage → Buckets → New bucket**.
3. Name it `smoke-datasets` and keep **Public bucket** unchecked.

> The application operates normally on the local SSD even if `.env` credentials are missing or the network is offline (`storage_status: NOT_CONFIGURED`).

---

## 11. Local Dataset Storage

Expected raw dataset ZIPs (eventually backed up in Supabase):
1. `SMOKE_unpaired_training.zip`
2. `HCGAN_training_pairs.zip`
3. `Fo_Haze_test_200.zip`

`RESIDE ITS` remains on the local SSD. Dataset extraction and preprocessing are deferred to Phase 2.

---

## 12. Backend Startup (Terminal 1)

Start the FastAPI AI backend using the existing Python virtual environment:

```powershell
cd C:\Users\prath\OneDrive\Desktop\Smoke
.\venv\Scripts\python.exe main.py --mode backend
```

Or run Uvicorn directly (add `--host 0.0.0.0` only when connecting an Android device on private Wi-Fi in LAN mode):

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Swagger UI is available at `http://127.0.0.1:8000/docs`.

---

## 13. React Web Application Startup (Terminal 2 — Primary UI)

Open a second PowerShell terminal and start the React + Vite frontend:

```powershell
cd C:\Users\prath\OneDrive\Desktop\Smoke\frontend
npm run dev
```

First-time setup only (if `frontend\node_modules` does not exist yet):

```powershell
cd C:\Users\prath\OneDrive\Desktop\Smoke\frontend
npm install
npm run dev
```

Open `http://localhost:5173` (or `http://127.0.0.1:5173`) in your browser.

### Mobile Browser Camera Setup (Android Chrome over HTTPS — No APK Required)

Android Chrome requires **HTTPS** to access the phone camera on a Wi-Fi IP address. `frontend/vite.config.ts` automatically enables HTTPS and proxies `/health`, `/api`, `/system`, and `/storage` to the local FastAPI backend (`127.0.0.1:8000`) whenever local certificates exist at `frontend/certs/cert.pem` and `frontend/certs/key.pem`.

1. **Install `mkcert` on Windows** (using Winget or Chocolatey):
   ```powershell
   winget install FiloSottile.mkcert
   ```
2. **Generate a trusted local certificate for your laptop's private Wi-Fi IP** (replace `<LAN_IP>` with the IP shown on the Dashboard):
   ```powershell
   mkcert -install
   mkdir C:\Users\prath\OneDrive\Desktop\Smoke\frontend\certs
   cd C:\Users\prath\OneDrive\Desktop\Smoke\frontend\certs
   mkcert -cert-file cert.pem -key-file key.pem localhost 127.0.0.1 <LAN_IP>
   ```
3. **Trust the local CA certificate on your Android phone** (one-time setup):
   - Find `rootCA.pem` by running `mkcert -CAROOT` in PowerShell.
   - Copy `rootCA.pem` to your phone (USB cable or private transfer — never share `rootCA-key.pem`).
   - On Android: **Settings → Security & privacy → More security settings → Encryption & credentials → Install a certificate → CA certificate**, then pick `rootCA.pem`.
4. **Allow port `5173` on your private Wi-Fi network in Windows Firewall** (run PowerShell as Administrator):
   ```powershell
   New-NetFirewallRule -DisplayName "SmokeVision Vite HTTPS" -Direction Inbound -Protocol TCP -LocalPort 5173 -Profile Private -Action Allow
   ```
5. **Start both servers and open on Android Chrome:**
   - Start FastAPI backend (`.\venv\Scripts\python.exe main.py --mode backend`).
   - Start React frontend (`cd frontend` → `npm run dev`). It will automatically serve `https://<LAN_IP>:5173`.
   - On your phone (same private Wi-Fi), scan the QR code on the Dashboard or open `https://<LAN_IP>:5173/mobile-camera`.
   - Enter the connection token if LAN mode is enabled, tap **Connect**, then tap **Start Camera**.

> **Security:** Never expose port `5173` or `8000` to the public internet, never commit `frontend/certs/*.pem` or `rootCA-key.pem`, and never include your API token in a QR code or URL.

### Legacy Streamlit Fallback Dashboard (Optional)

Streamlit remains preserved in `dashboard/` as a fallback interface:

```powershell
.\venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.port 8501
```

Open `http://127.0.0.1:8501` in your browser if needed.

---

## 14. API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health, phase, device, model & storage status |
| `GET` | `/system/info` | OS, Python, PyTorch, OpenCV, RAM, SSD, pipeline config |
| `GET` | `/system/gpu` | NVIDIA GPU name, VRAM, CUDA availability & fallback status |
| `GET` | `/model/status` | Genuine CNN status (`TRAINED` when `checkpoints/best_model.pth` is present) |
| `GET` | `/storage/status` | Supabase bucket status (`verify_cloud=false` by default) and local SSD dataset summary |
| `GET` | `/camera/status` | Camera / MJPEG stream status and bounded queue metrics |
| `GET` | `/inference/status` | Inference readiness and measured latency/FPS (`N/A` if idle) |
| `POST` | `/api/videos/enhance` | Upload a video (`.mp4`, `.avi`, `.mov`, `.mkv`) for frame-by-frame SmokeNet-Lite enhancement |
| `GET` | `/api/videos/jobs/{job_id}` | Poll genuine video processing progress and completed output metadata |
| `POST` | `/api/videos/jobs/{job_id}/cancel` | Cancel an active video enhancement job cleanly |
| `GET` | `/api/results` | List locally saved enhanced video results |
| `GET` | `/api/videos/{result_id}/media/{kind}` | Stream `original`, `improved`, or `download` an enhanced MP4 video |
| `GET` | `/api/videos/{result_id}/frame/{frame_idx}` | Fetch synchronized JPEG comparison frames (`?kind=original\|improved`) |
| `POST` | `/api/images/enhance` | Enhance a single uploaded JPG/PNG image and return before/after data URLs |
| `GET` | `/api/evaluation/summary` | Serve saved Phase 5 validation metrics, benchmarks, and comparison image URLs |
| `GET` | `/api/detection/status` | Unified AI pipeline mode (`mode_1` / `mode_2` / `mode_3`), module status, and latest snapshot |
| `POST` | `/api/detection/config` | Update operating mode, module toggles, and person detection thresholds |
| `GET` | `/api/detection/latest` | Latest person boxes, tracked IDs, face counts, and per-stage latencies |
| `POST` | `/api/detection/analyze-image` | Run SmokeNet-Lite + enabled person/face AI analysis on a single uploaded image |
| `GET` | `/api/tracking/summary` | Current visible people, unique session count, and total detection events |
| `POST` | `/api/tracking/reset` | Reset session tracking IDs and alert cooldowns |
| `GET` | `/api/faces/latest` | Latest detected face boxes and original vs conservatively enhanced face crops |
| `GET` | `/api/alerts` | List recent genuine person-detection alerts |
| `WS` | `/api/alerts/ws` | Real-time WebSocket alert notifications |

---

## 15. Testing

Run all automated tests (external cloud operations are mocked):

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

---

## 16. Troubleshooting

- **`ExecutionPolicy` blocks `Activate.ps1`:** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` in PowerShell, or invoke `.\venv\Scripts\python.exe` directly.
- **CUDA shows `False`:** Check `nvidia-smi` and reinstall `torch`/`torchvision` using the official PyTorch CUDA wheel URL (`cu126`). CPU fallback remains operational.
- **Supabase shows `NOT_CONFIGURED`:** Verify `.env` exists in the project root with `SUPABASE_SECRET_KEY` populated. Local SSD functionality continues normally.
- **Dashboard shows `Offline` for Backend:** Ensure FastAPI is running on port `8000`.

---

## 17. Development Roadmap

- **Phase 1 (Complete):** Project foundation, environment & CUDA diagnostics, FastAPI backend, Streamlit dashboard, private Supabase Storage service, logging, security, and pytest suite.
- **Phase 2 (Complete):** Streaming ZIP inspection & checksums, safe extraction, pair/split validation, leakage checks, low-memory `256 × 256` RGB PNG preprocessing, sample visualization, and dataset reports.
- **Phase 3 (Complete):** `SmokeNet-Lite` lightweight residual encoder-decoder CNN architecture, checkpoint management, inference engine, summary diagram, and GTX 1650 architecture benchmark.
- **Phase 4 (Next):** Model training on local NVIDIA GPU, loss optimization, PSNR/SSIM evaluation, and checkpoint validation.
- **Phase 5:** Live Android Wi-Fi MJPEG streaming, real-time GPU inference, and side-by-side dashboard output.

---

## 18. Phase 2 — Dataset Preparation Pipeline (Windows PowerShell)

All Phase 2 commands stream one image at a time on CPU (`workers: 1` in `config/settings.yaml`) to remain safe on 8 GB RAM systems and preserve the original ZIP archives untouched:

```powershell
# 1. Inspect ZIP archives, SHA-256 checksums, integrity, and directory contents
.\venv\Scripts\python.exe -m training.inspect_archives

# 2. Safely stream-extract verified archives into dataset/raw/
.\venv\Scripts\python.exe -m training.extract_datasets

# 3. Validate pairs, channels, dimensions, splits (seed 42), and leakage
.\venv\Scripts\python.exe -m training.validate_pairs

# 4. Preprocess validated images to 256x256 RGB PNG (letterbox aspect preservation)
.\venv\Scripts\python.exe -m training.preprocess

# 5. Generate paired contact sheets and dataset statistics chart
.\venv\Scripts\python.exe -m training.visualize_samples

# 6. Generate final dataset preparation report
.\venv\Scripts\python.exe -m training.dataset_summary
```

Generated metadata and reports:
- `dataset/metadata/archive_inventory.json`
- `dataset/metadata/extraction_status.json`
- `dataset/metadata/paired_manifest.csv`
- `dataset/metadata/unpaired_manifest.csv`
- `dataset/metadata/dataset_splits.json`
- `dataset/metadata/processed_paired_manifest.csv`
- `outputs/dataset_inspection_report.md`
- `outputs/dataset_samples/`
- `outputs/dataset_statistics.png`
- `outputs/final_dataset_report.md`

---

## 19. Phase 3 — Custom CNN Architecture (`SmokeNet-Lite`)

> **MODEL STATUS: UNTRAINED** — No trained weights or smoke-removal accuracy claims exist yet. Training occurs in Phase 4.

### Architecture Overview

`SmokeNet-Lite` is a lightweight residual encoder-decoder CNN tailored for 4 GB VRAM GPUs (`NVIDIA GeForce GTX 1650`):
- **Input / Output:** 3-channel RGB `(B, 3, H, W)` (default `256 × 256`), padded automatically for odd dimensions and cropped back to preserve exact spatial geometry.
- **Encoder Stages (`32 → 64 → 128 → 192`):** `ConvBlock` stem + 4 `EncoderBlock` stages using `DepthwiseSeparableConv`, `GroupNorm` (safe for batch size 1), `SiLU`, optional `ChannelAttention`, and stride-2 downsampling.
- **Bottleneck:** 2 `ResidualBlock` layers at `192` channels (`16 × 16` spatial map) with depthwise separable convolutions and channel attention.
- **Decoder with Skip Connections:** 4 `DecoderBlock` stages using bilinear upsampling (`align_corners=False`), multi-scale encoder skip concatenation, 1×1 fusion, and residual refinement (no heavy transposed convolutions).
- **Residual Image Restoration:** `enhanced_image = clamp(input_image + predicted_residual, 0, 1)`.

```text
Input RGB (3, 256, 256)
   │──────────────────────────────┐
   ▼                              │
Encoder Stage 1 (32 ch) ──skip──┐ │
   ▼                            │ │
Encoder Stage 2 (64 ch) ──skip──┼─┤
   ▼                            │ │
Encoder Stage 3 (128 ch) ─skip──┼─┤
   ▼                            │ │
Encoder Stage 4 (192 ch) ─skip──┼─┤
   ▼                            │ │
Bottleneck (192 ch, 16x16)      │ │
   ▼                            │ │
Decoder + Skip Connections ◄────┘ │
   ▼                              │
Residual Output ◄─────────────────┘
   ▼
Enhanced RGB (3, 256, 256) in [0, 1]
```

### Model Initialization & Inference Example

```python
import numpy as np
from models.cnn_model import SmokeNetLite
from models.inference import SmokeInferenceEngine
from models.model_config import load_model_config

cfg = load_model_config()  # Reads config/settings.yaml
model = SmokeNetLite(config=cfg)

# Architecture test only (allow_untrained=True); live inference requires a trained checkpoint
engine = SmokeInferenceEngine(config=cfg)
dummy_rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
result = engine.infer_rgb(dummy_rgb, allow_untrained=True)
print(result.output_shape, result.device, result.latency_ms)
```

### Model Summary & Benchmark Commands

```powershell
# Generate model_summary.txt, model_parameters.json, and model_architecture.png
.\venv\Scripts\python.exe -m training.model_summary

# Run forward-pass verification and CPU/GPU benchmark (benchmark_results.json)
.\venv\Scripts\python.exe -m utils.model_benchmark
```

- **Actual Parameters:** `1,135,611` (`4.3320 MB` FP32 weights; `42.1250 MB` estimated stage activation total at batch=1, `256 × 256`).
- **UNTRAINED MODEL ARCHITECTURE BENCHMARK (batch=1, 256 × 256):**
  - **CPU:** Avg `304.753 ms` (min `275.565 ms`, max `339.717 ms`, init `64.362 ms`, first inference `320.724 ms`).
  - **NVIDIA GeForce GTX 1650 (CUDA):** Avg `21.595 ms` (min `16.660 ms`, max `29.535 ms`, init `85.742 ms`, first inference `227.884 ms`, allocated `5.857 MB`, reserved `102.0 MB`, peak allocated `80.594 MB`).
- **Current Limitations:** Untrained weights only; real-world smoke restoration quality, opaque-smoke limits, and end-to-end camera FPS cannot be claimed until Phase 4 training and Phase 5+ evaluation.

---

## Phase 4 & Phase 5 — Training, Model Evaluation & Inference Benchmarking

**MODEL STATUS: TRAINED (Epoch 21 best checkpoint verified)**

- **Best Checkpoint:** `checkpoints/best_model.pth` (Epoch `21`, FP32, `best_validation_metric = 0.068739`, `1,135,611` parameters, `4.332 MB` FP32 weights, `13.199 MB` full checkpoint).
- **Training Summary:** Trained in FP32 on `NVIDIA GeForce GTX 1650` using balanced sampling (`4,000` samples/epoch: 50% RESIDE ITS, 50% HCGAN paired, `batch_size=1`, `gradient_accumulation_steps=4`, AdamW `lr=1e-4`, CosineAnnealingLR, Charbonnier + SSIM loss).

### Quantitative Evaluation Results (FP32, Held-Out Test Isolated Until Final Evaluation)

| Dataset Split | Pairs | Input PSNR -> Enhanced PSNR | Mean PSNR Gain | Input SSIM -> Enhanced SSIM | Mean SSIM Gain | Negative PSNR / SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RESIDE ITS Validation | 1,400 | 14.4812 dB -> 25.7691 dB | +11.2879 dB | 0.7686 -> 0.9350 | +0.1664 | 13 / 2 |
| HCGAN Paired Validation | 44 | 11.3358 dB -> 23.9459 dB | +12.6101 dB | 0.5673 -> 0.8059 | +0.2386 | 0 / 0 |
| Fo-Haze Held-Out Test | 200 | 10.1888 dB -> 21.8984 dB | +11.7095 dB | 0.4620 -> 0.7617 | +0.2996 | 0 / 0 |

### Real Smoke Qualitative Evaluation (No Ground Truth)

- **Scope:** 16 sampled images from the 2,103 unpaired real smoke images (no PSNR/SSIM computed without ground truth).
- **Observations:** Moderate smoke contrast improves, while 8 dense bright-smoke samples were flagged for `EXCESSIVE_BRIGHTNESS_SHIFT` or `SEVERE_COLOR_SHIFT` (localized darkening/browning when background detail is obscured).

### Inference Performance Benchmark (`batch_size=1`, FP32, GTX 1650 & CPU Fallback)

- **GTX 1650 CUDA (`256 × 256`):** Avg model inference `20.179 ms`, Pre/Post `1.912 ms`, total pipeline `22.09 ms`, peak VRAM `80.594 MB`, approx single-frame `45.27 FPS`.
- **GTX 1650 CUDA (`512 × 512`):** Avg model inference `47.965 ms`, total pipeline `61.683 ms`, peak VRAM `306.359 MB`, approx single-frame `16.21 FPS`.
- **GTX 1650 CUDA (`1280 × 720`):** Avg model inference `165.551 ms`, total pipeline `213.17 ms`, peak VRAM `1067.578 MB`, approx single-frame `4.69 FPS`.
- **720p -> `256 × 256` Letterbox CUDA Pipeline:** `74.351 ms` (approx `13.45` single-frame FPS), pinned host transfer PSNR delta `0.0 dB`.
- **CPU Fallback:** `256 × 256` avg `240.177 ms` (`4.14 FPS`); `512 × 512` avg `1005.999 ms` (`0.98 FPS`); direct `1280 × 720` skipped when free host RAM < 900 MB.

### Evaluation Commands & Outputs

```powershell
# Inspect evaluation outputs generated under outputs/evaluation/
# (Avoid re-running Fo-Haze test repeatedly after final evaluation)
.\venv\Scripts\python.exe -m evaluation.benchmark
.\venv\Scripts\python.exe -m pytest -v
```

- **Key Reports:** `outputs/evaluation/evaluation_summary.md`, `outputs/evaluation/final_test_report.md`, `outputs/evaluation/inference_benchmark.md`, `outputs/evaluation/failure_analysis.md`, `outputs/evaluation/real_smoke_qualitative_report.md`.
- **Current Limitations:** Single-frame restoration cannot recover background texture obscured behind completely opaque smoke; dense bright smoke and severe low-brightness perturbations (`0.7x`) degrade contrast; Android client streaming is deferred to Phase 7.

---

## Phase 6 — FastAPI Live Video Inference & Streaming Engine

Phase 6 implements the real-time FastAPI inference server, single-load `SmokeNet-Lite` FP32 model service, aspect-preserving `1280×720 -> 256×256` letterbox processor, bounded frame queue (`max_frame_queue=2`), rolling telemetry monitor, MJPEG multipart streaming, optional token-protected LAN mode, and the Streamlit **Live Smoke Detection / Enhancement** view. Android camera integration remains deferred to **Phase 7**.

### Phase 6 Architecture

```text
Source (Webcam / Local MP4 / POST /api/frames)
   -> BoundedFrameQueue (maxsize=2, drop_stale=True)
   -> Single Inference Worker (torch.inference_mode, FP32)
      -> Validate BGR -> Letterbox 256x256 -> BGR2RGB -> SmokeNet-Lite (GTX 1650 CUDA / CPU)
      -> RGB2BGR -> Reconstruct original aspect ratio -> Original / Enhanced / Compare JPEG
   -> Multipart MJPEG Streams (/api/stream/original, /api/stream/enhanced, /api/stream/compare)
   -> Streamlit Live Dashboard
```

### Environment Setup & Running Backend / Dashboard

Activate the existing virtual environment (`Python 3.11.9`, `PyTorch 2.14.1+cu126`):

```powershell
.\venv\Scripts\Activate.ps1
```

**1. Start FastAPI Backend (Localhost mode by default):**

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
# Or via launcher:
.\venv\Scripts\python.exe main.py --mode backend
```

**2. Start Streamlit Dashboard (in a second terminal):**

```powershell
.\venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.port 8501
# Or via launcher:
.\venv\Scripts\python.exe main.py --mode dashboard
```

Open **http://127.0.0.1:8501** and select **Live Smoke Detection / Enhancement** in the sidebar.

### Testing with Prerecorded Video or Webcam

- **Prerecorded Local Video (no physical webcam needed):**
  - On the Streamlit Live page, select `video_file`, enter a local `.mp4` path (for example `outputs/phase6/sample_smoke_720p.mp4`), and click **Start Stream**.
  - Or via PowerShell / API:
    ```powershell
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/camera/start" -ContentType "application/json" -Body '{"source_type":"video_file","source":"outputs/phase6/sample_smoke_720p.mp4","loop":true}'
    ```
- **Laptop Webcam:**
  - Select `webcam` with source `"0"` (returns HTTP 503 cleanly if no physical webcam is attached/permitted).
- **Stop Session:** Click **Stop Stream** or `POST /api/camera/stop`.

### Enabling LAN Mode & Windows Firewall Setup (Android Preparation)

By default, FastAPI runs in localhost mode (`127.0.0.1:8000`) and hides LAN IPv4 addresses. To prepare for local Wi-Fi devices (Phase 7):

1. Set `SMOKE_LAN_MODE=true` and a strong random secret for `SMOKE_API_TOKEN` inside `.env` (never commit `.env` or hardcode secrets).
2. Add approved local Wi-Fi / LAN dashboard origins to `server.cors_origins` in `config/settings.yaml` if accessing remotely.
3. Start FastAPI bound to `0.0.0.0`:
   ```powershell
   .\venv\Scripts\python.exe main.py --mode backend
   ```
4. Find the laptop's local Wi-Fi IPv4 address (`ipconfig` -> `IPv4 Address` under Wireless LAN adapter, or query `GET /api/system/status` which displays `lan_ipv4` only when `lan_mode=true`).
5. **Windows Firewall & Private Network:**
   - Ensure your Windows Wi-Fi profile is set to **Private** (Settings -> Network & Internet -> Wi-Fi -> Private network).
   - Allow inbound TCP port `8000` only on the **Private** profile (never Public internet):
     ```powershell
     New-NetFirewallRule -DisplayName "SmokeSystem FastAPI LAN" -Direction Inbound -Protocol TCP -LocalPort 8000 -Profile Private -Action Allow
     ```
6. Protected routes (`POST /api/camera/start`, `POST /api/camera/stop`, `POST /api/frames`, `POST /api/processing/config`) require `X-API-Token: <SMOKE_API_TOKEN>` or `Authorization: Bearer <SMOKE_API_TOKEN>` in LAN mode.

### Phase 6 API Endpoints

See `outputs/phase6/api_endpoints.md` for request/response schemas and headers:
- **System & Model:** `GET /health`, `GET /api/system/status`, `GET /api/model/status`, `POST /api/processing/config`
- **Camera Sessions:** `POST /api/camera/start`, `POST /api/camera/stop`, `GET /api/camera/status`
- **Frames & MJPEG Streams:** `POST /api/frames`, `GET /api/stream/original`, `GET /api/stream/enhanced`, `GET /api/stream/compare`, `GET /api/snapshot/{mode}`

### Measured Live 720p Pipeline Performance (`outputs/phase6/performance_report.json`)

- **GTX 1650 CUDA (`1280×720 -> 256×256` letterbox, FP32):**
  - Synchronous `POST /api/frames`: Decode `6.086 ms`, Preprocess `2.787 ms`, Inference `25.558 ms`, Postprocess+Encode `22.27 ms`, Total `63.773 ms` (`12.92` rolling inference/stream FPS; GPU alloc `4.36 MB`, peak `80.59 MB`).
  - Prerecorded 720p MP4 streaming: Camera `22.13 FPS`, Inference/Stream `16.68 FPS` (`58.148 ms` avg total latency, `9` stale frames dropped cleanly out of `35` received via bounded queue `max=2`).
- **CPU Fallback:** Synchronous 720p JPEG avg `279.658 ms` (`3.3 FPS`); prerecorded 720p MP4 avg `290.932 ms` (`3.52` inference FPS, `28` stale frames dropped).

### Troubleshooting (CUDA, Camera, Memory, Network)

- **`MODEL NOT READY`:** Confirm `checkpoints/best_model.pth` exists and is readable; inspect `GET /api/model/status`.
- **`GPU ERROR` / CUDA OOM:** Free VRAM below `min_free_vram_mb` (`256 MB`) triggers CPU fallback at startup; runtime CUDA OOM clears CUDA cache without crashing and keeps `/api/stream/original` running.
- **Camera 503 error:** No physical webcam detected or another app holds the webcam; test with `source_type="video_file"` instead.
- **LAN 401 / 503 errors:** In LAN mode, `SMOKE_API_TOKEN` must be set in `.env` and sent via `X-API-Token` or `Bearer` header; verify Windows Firewall allows TCP `8000` on Private Wi-Fi.

---

## Phase 7 & Phase 8 — Android Client Integration, End-to-End Validation & Final Runbook

### Android Mobile App (`mobile/android/` — **SmokeVision AI**)

- **Package:** `com.smokesystem.mobile` | **Min SDK:** API 26 (Android 8.0) | **Target/Compile SDK:** API 35
- **Screens:** Home Dashboard, Live Camera (`CameraX` + front/rear switch + flash + 5/8/10/12 FPS cap), AI Results (`Original` / `AI Enhanced` / `Side-by-Side` MJPEG), and Settings (Keystore-encrypted LAN token).
- **Android Studio / Gradle Build Commands (once Android Studio + SDK Platform 35 + Gradle 8.9 are installed):**
  ```powershell
  [Environment]::SetEnvironmentVariable("JAVA_HOME", "C:\Program Files\Eclipse Adoptium\jdk-17.0.18.8-hotspot", "User")
  cd mobile\android
  gradle wrapper --gradle-version 8.9
  .\gradlew.bat clean testDebugUnitTest lintDebug assembleDebug
  # Output APK path once built:
  # mobile\android\app\build\outputs\apk\debug\app-debug.apk
  ```
- See `mobile/README.md`, `outputs/phase8/android_build_report.md`, and `outputs/phase8/device_testing_checklist.md`.

### Complete Project Quickstart Commands

```powershell
# 1. Start FastAPI backend (localhost by default; set SMOKE_LAN_MODE=true in .env for Wi-Fi)
.\venv\Scripts\python.exe main.py --mode backend

# 2. Start Streamlit dashboard (second terminal)
.\venv\Scripts\python.exe main.py --mode dashboard

# 3. Run full automated Python backend, model, dashboard & contract suite
.\venv\Scripts\python.exe -m pytest -v
```

### Phase 8 Measured Multi-Resolution Performance (`GTX 1650 CUDA`, FP32, `JPEG Q=80`)

| Resolution | 5 FPS Total / Infer FPS | 8 FPS Total / Infer FPS | 10 FPS Total / Infer FPS | Dropped Frames | Peak VRAM |
| --- | --- | --- | --- | ---: | ---: |
| `640×480` | `45.73 ms` / `4.96 FPS` | `58.78 ms` / `8.08 FPS` | `63.31 ms` / `9.98 FPS` | 0 | `80.59 MB` |
| `960×540` | `76.44 ms` / `4.94 FPS` | `78.30 ms` / `8.21 FPS` | `69.61 ms` / `10.03 FPS` | 0 | `80.59 MB` |
| `1280×720` | `102.96 ms` / `4.85 FPS` | `85.61 ms` / `8.14 FPS` | **`82.61 ms` / `9.90 FPS`** | 0 | `80.59 MB` |

- **Final Phase 8 Documentation Index (`outputs/phase8/`):** `phase8_final_report.md`, `system_architecture.md`, `android_build_report.md`, `end_to_end_test_report.md`, `performance_report.md`, `device_testing_report.md`, `known_limitations.md`, and `demo_instructions.md`.

---

## SmokeVision AI — Redesigned User-Friendly Dashboard

The Streamlit UI (`dashboard/app.py`) has been redesigned for non-technical users with a clean white and ice-blue desktop layout and seven intuitive sections:

1. **Home:** Plain-English readiness cards (`AI Server Connected` / `Standalone Mode`, `GPU Ready`, `AI Model Ready`, `Cloud Backup Not Set Up`, `Camera`), three main workflow buttons (**Choose a Video**, **Open Camera**, **View Results**), a 3-step guide, and safety notice.
2. **Improve a Video:** Upload `.mp4`, `.avi`, or `.mov` clips -> pick **Standard** or **High** quality -> run streaming frame-by-frame enhancement with real progress -> compare side-by-side and download the improved `.mp4`.
3. **Use Laptop Camera:** Auto-detects local webcams, handles missing cameras cleanly, and shows **Original** vs **AI Improved** previews side-by-side.
4. **Results & Comparison:** Side-by-side, Original-only, or Improved-only viewer for both saved enhanced videos and uploaded smoke photos.
5. **Model Performance:** Plain-language overview of `SmokeNet-Lite` with PSNR/SSIM explanations and previously measured RESIDE, HCGAN, and Fo-Haze benchmarks.
6. **Settings:** Appearance, default comparison view, storage summary, and an expandable **Advanced Information** section for developer logs and diagnostics.
7. **Help & Guide:** Step-by-step usage walkthroughs and plain-English troubleshooting.

### Starting the Redesigned Dashboard

```powershell
# Optional (recommended for fastest GPU video processing): start FastAPI AI Server first
.\venv\Scripts\python.exe main.py --mode backend

# Start the redesigned SmokeVision AI Streamlit UI (http://127.0.0.1:8501)
.\venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.port 8501
# Or via launcher:
.\venv\Scripts\python.exe main.py --mode dashboard
```

- **UI Redesign Reports (`outputs/ui_redesign/`):** `ui_redesign_report.md`, `page_implementation_report.md`, `testing_report.md`, `before_after_ui_notes.md`, `known_limitations.md`.

---

## Running SmokeVision AI on Another Laptop (GitHub / ZIP Setup)

Follow these exact steps to run **SmokeVision AI** on a new Windows laptop after downloading the project ZIP (or cloning from GitHub).

### 1. System Requirements
- **Python 3.11** (64-bit, e.g. `3.11.9`) — check **"Add Python to PATH"** during installation.
- **Node.js (LTS, v18+ or v20+)** — needed to build the React frontend (`frontend/`).
- **NVIDIA GPU Driver** (supporting CUDA 12.6) — optional; if the laptop has no NVIDIA GPU, the app automatically falls back to CPU.

### 2. Required Model Files (`checkpoints/`)
Make sure the following 3 files exist inside `checkpoints/` on the new laptop (note: `.gitignore` excludes `checkpoints/**` by default, so copy them manually or allow them before pushing):
- `checkpoints/best_model.pth` (SmokeNet-Lite trained weights)
- `checkpoints/yolov8n.pt` (YOLOv8n person detection weights)
- `checkpoints/face_detection_yunet_2023mar.onnx` (OpenCV YuNet face detection model)

### 3. Install Python Environment & Dependencies
Open PowerShell inside the extracted project folder and run:

```powershell
# 1. Create and activate Python virtual environment
python -m venv venv
.\venv\Scripts\activate

# 2. Install PyTorch (choose ONE of the two lines below)
# Option A — Laptop WITH NVIDIA GPU (CUDA 12.6):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# Option B — Laptop WITHOUT NVIDIA GPU (CPU only):
# pip install torch torchvision

# 3. Install project dependencies + YOLO & multipart upload support
pip install -r requirements.txt
pip install ultralytics python-multipart
```

### 4. Build the React Frontend
```powershell
cd frontend
npm install
npm run build
cd ..
```

### 5. Run the Application
```powershell
start_smokevision.bat
```

The launcher starts the FastAPI AI backend, serves the React production build, and opens the app in your browser automatically. To stop all processes cleanly, run `stop_smokevision.bat`.





