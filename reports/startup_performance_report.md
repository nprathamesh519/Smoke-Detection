# SmokeVision AI — Startup Performance Report

**Generated:** 2026-12-20  
**Hardware:** Windows 11 • NVIDIA GeForce GTX 1650 (4 GB VRAM) • 7.68 GB RAM • Python 3.11.9 • PyTorch `2.14.1+cu126`

---

## 1. Architecture Impact on Startup & Memory

- **Mode A (Production Default):** FastAPI serves `frontend/dist` directly on one port, eliminating the separate Node/Vite dev server process during everyday use on this 8 GB RAM laptop.
- **Mode B (Development `--dev`):** Vite reads `runtime/smokevision_runtime.json` / `VITE_BACKEND_PROXY_TARGET` dynamically and proxies all API + WebSocket routes cleanly.
- **Single-Load Models:** `SmokeNet-Lite` (`579.39 ms` weights, `~80.6 MB` VRAM), `YOLOv8n` (`514.05 ms` lazy, `29.23 ms` avg infer), and `OpenCV YuNet` (`19.8 ms` lazy) initialize once and stay in memory.
- **Measured Cold Bottleneck:** Cold `import torch` on 8 GB RAM was measured at `134,921.0 ms` (`134.9 s`). `start_smokevision.bat` uses `SMOKE_ASYNC_MODEL_LOAD=1` and polls `/health` up to `180 s` without hanging or spawning duplicate processes.
