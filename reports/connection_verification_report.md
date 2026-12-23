# SmokeVision AI — Connection Verification Report

**Generated:** 2026-12-20  
**Checkpoint Integrity:** `checkpoints/best_model.pth`, `checkpoints/yolov8n.pt`, and `checkpoints/face_detection_yunet_2023mar.onnx` — **Unmodified**

---

## 1. Automated Test & Build Results

| Verification Check | Command | Exit Code | Result |
| --- | --- | ---: | --- |
| Complete Python Test Suite | `.\venv\Scripts\python.exe -m pytest -v` | **0** | **`89 passed` in `337.89s`** (`0` failures, `0` skipped) |
| React + TypeScript Production Build | `Set-Location frontend; npm run build` (`tsc -b && vite build`) | **0** | `dist/index.html 0.47 kB`, `index-BS-yBejX.css 33.92 kB`, `index-a43zYiQR.js 546.21 kB` |
| Stop Script Verification | `cmd /c stop_smokevision.bat` | **0** | Safely scanned without touching unrelated processes |

---

## 2. Verified Scenarios (`tests/test_permanent_connection.py` + `tests/test_startup_reliability.py`)

- **Production Single-Origin SPA Serving:** `/`, `/settings`, `/live-camera`, `/detections`, `/alerts`, and `/results` all return HTTP `200` with `SmokeVision AI` `index.html`.
- **Missing API 404 Isolation:** `/api/does-not-exist`, `/system/nonexistent`, and `/health/extra` return JSON `404` (`{"detail": "Not Found"}`) — never `index.html`.
- **Unrelated Port Conflict Handling:** `select_backend_port()` skips bound sockets cleanly without terminating them and selects the first free port.
- **Runtime State Atomicity:** `write_runtime_state()` / `read_runtime_state()` writes `smokevision_runtime.json` cleanly.
- **Missing Checkpoint & Single-Load Guarantees:** Verified `NOT_TRAINED` fallback without crash and `load_count == 1`.

---

## 3. Remaining Limitations

- Interactive desktop browser click-through of `start_smokevision.bat` and `start_smokevision.bat --dev` (opening a real Windows browser window) was not executed interactively inside this headless tool session; run `start_smokevision.bat` in CMD to launch and view your first live Production session.
