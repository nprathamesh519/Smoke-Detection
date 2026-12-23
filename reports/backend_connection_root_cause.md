# SmokeVision AI — Backend Connection & Startup Root Cause Report

**Generated:** 2026-12-20  
**Workspace:** `C:\Users\prath\OneDrive\Desktop\Smoke`  
**Observed Frontend Certs:** `frontend\certs\cert.pem` = `True`, `frontend\certs\key.pem` = `True` (Vite runs on `https://127.0.0.1:5173`).

---

## 1. Root Causes Identified from Actual Inspection

### A. Unrelated System Service (`jhi_service.exe` PID `6292`) Occupying Port `8000`
- Confirmed directly in `logs\launcher.log`:
  `ERROR: Port 8000 occupied by unrelated jhi_service.exe PID=6292` (Intel Dynamic Application Loader Host Interface Service).
- Previously, `start_smokevision.bat` checked `netstat -ano | findstr /R ":8000 .*LISTENING"` and assumed *any* process on port `8000` was FastAPI, printing `Reusing existing instance`, skipping backend startup, and timing out on `/health` — while Vite's proxy to `127.0.0.1:8000` returned `500 (Internal Server Error)` or hit the unrelated service.
- **Fix:** `start_smokevision.bat` now checks `/health` identity (`"service": "AI-Based See Through Smoke System"`), leaves unrelated services untouched, automatically selects the next available port (`8001`–`8005`), and passes `VITE_BACKEND_PROXY_TARGET=http://127.0.0.1:<selected_port>` to Vite (restarting any stale SmokeVision Vite instance whose proxy pointed to the wrong port).

### B. Broken Nested Quotes in `start_smokevision.bat` Background Launch
- Lines 59 and 93 used nested double quotes inside `start "SmokeVision-Backend" /min cmd /c "cd /d "%PROJECT_DIR%" && ..."` — in Windows `cmd.exe`, nested quotes prematurely close the outer command string, causing startup or log redirection failures depending on path/quoting.
- Using a clean helper or `pushd` / unnested quoting ensures Python tracebacks and startup errors are reliably captured in `logs\backend_startup.log`, `logs\frontend_startup.log`, and `logs\launcher.log`.

### C. HTTPS Frontend (`https://127.0.0.1:5173`) Bypassing Vite Proxy to HTTP Backend (`http://127.0.0.1:8000`)
- Because `frontend\certs\cert.pem` and `key.pem` exist, Vite serves the app over **HTTPS** at `https://127.0.0.1:5173`.
- However, `frontend/src/services/api.ts` only used `window.location.origin` when `hostname !== 'localhost' && hostname !== '127.0.0.1'`, so on `https://127.0.0.1:5173` it fell back to **`http://127.0.0.1:8000`** (plain HTTP from an HTTPS page) instead of routing through Vite's same-origin HTTPS proxy (`/health`, `/api`, `/system`, `/storage` → `http://127.0.0.1:8000`).
- Additionally, `frontend/vite.config.ts` lacked `ws: true` on `/api`, which is needed for WebSocket alerts (`/api/alerts/ws`) over `wss://127.0.0.1:5173`.

### D. Synchronous Startup Blocking & Cold PyTorch Import Time
- As measured in `reports/startup_performance_audit.md`, cold `import torch` on this 8 GB RAM Windows system took `134,921 ms` (`134.9 s`).
- `backend/lifespan.py` also loaded `SmokeNet-Lite` synchronously before Uvicorn signaled startup completion, and lacked a `BACKEND_ERROR` state or separate `AI_MODELS_LOADING` / `AI_MODELS_READY` lifecycle visibility during background loading.

### E. `pytest` Exit Code 1 Investigation Plan
- Earlier full-suite run printed `86 passed in 325.30s` yet returned exit code `1` on interpreter teardown. This will be isolated and verified in Phase 12 after fixes are applied.
