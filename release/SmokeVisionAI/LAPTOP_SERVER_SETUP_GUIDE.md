# Laptop Server Setup Guide

## System Requirements
- Windows 10/11 with NVIDIA GPU (`NVIDIA GeForce GTX 1650`, 4 GB VRAM verified)
- Existing virtual environment at `C:\Users\prath\OneDrive\Desktop\Smoke\venv\` (`Python 3.11.9`, `PyTorch 2.14.1+cu126`)
- Trained checkpoint at `checkpoints\best_model.pth` (`SmokeNet-Lite`, Epoch 21, FP32)

## Prevent Windows Virtual Memory Error (`WinError 1455`)
If you see `OSError: [WinError 1455] The paging file is too small ... cufft64_11.dll` on an 8 GB RAM laptop:
1. Close heavy browser/IDE background apps so at least **1.5–2.0 GB RAM** is free, OR
2. Increase Windows Virtual Memory (`Win + R` -> `sysdm.cpl` -> Advanced -> Performance Settings -> Advanced -> Virtual memory -> `C:` Custom size: Initial `16384` MB, Maximum `32768` MB) and reboot.

## Starting FastAPI Backend & Streamlit Dashboard

```powershell
cd C:\Users\prath\OneDrive\Desktop\Smoke

# Terminal 1 — FastAPI GPU Backend
.\venv\Scripts\python.exe main.py --mode backend

# Terminal 2 — Streamlit Monitoring Dashboard (http://127.0.0.1:8501)
.\venv\Scripts\python.exe main.py --mode dashboard
```

- **Localhost mode (default):** Binds to `127.0.0.1:8000` (local testing & prerecorded video).
- **LAN mode (for phone Wi-Fi access):** Enabled via `.env` (`SMOKE_LAN_MODE=true` + strong `SMOKE_API_TOKEN`).
