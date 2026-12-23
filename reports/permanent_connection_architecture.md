# SmokeVision AI — Permanent Frontend & Backend Connection Architecture

**Generated:** 2026-12-20  
**Workspace:** `C:\Users\prath\OneDrive\Desktop\Smoke`

---

## 1. Two Supported Running Modes

### Mode A — Production Mode (Default: `start_smokevision.bat`)
- **Single Origin & Single Port:** FastAPI serves the built React production bundle (`frontend/dist`) directly alongside all API, MJPEG, and WebSocket endpoints on the selected port (for example `http://127.0.0.1:8001/`).
- **Zero Vite Process Needed:** Saves system RAM on 8 GB laptops and eliminates cross-port proxy mismatches.
- **Strict API vs SPA Routing (`backend/main.py`):**
  - `/assets/*` serves bundled JS/CSS.
  - `/health`, `/api/*`, `/system/*`, `/storage/*`, `/model/*`, `/camera/*`, `/inference/*`, `/docs`, `/redoc`, `/openapi.json` always return real API/JSON responses (never `index.html` for missing API routes — missing API paths return JSON `404`).
  - All React routes (`/`, `/live-camera`, `/settings`, `/detections`, `/alerts`, `/results`, `/performance`, `/help`, `/mobile-camera`) serve `frontend/dist/index.html` cleanly on browser refresh.

### Mode B — Development Mode (`start_smokevision.bat --dev`)
- **FastAPI** runs on the dynamically selected free port (`8000`–`8020`, skipping unrelated services like `jhi_service.exe`).
- **Vite** runs on `5173` and reads `VITE_BACKEND_PROXY_TARGET` or `runtime/smokevision_runtime.json` dynamically (`frontend/vite.config.ts`) to proxy `/health`, `/api` (including `ws: true`), `/system`, `/storage`, `/model`, `/camera`, and `/inference`.

---

## 2. Dynamic Port & Runtime State Management

- Implemented in [runtime_manager.py](file:///c:/Users/prath/OneDrive/Desktop/Smoke/backend/runtime_manager.py) and [launcher_helper.py](file:///c:/Users/prath/OneDrive/Desktop/Smoke/scripts/launcher_helper.py).
- **Port Selection (`8000`–`8020`):**
  1. Checks `/health` for `"service": "AI-Based See Through Smoke System"` to reuse an existing healthy SmokeVision backend.
  2. Otherwise tests `socket.bind(("127.0.0.1", port))` to find the first truly free port without ever terminating unrelated applications (such as `jhi_service.exe` PID `6292` on port `8000`).
- **Runtime File (`runtime/smokevision_runtime.json`):** Written atomically with `backend_host`, `backend_port`, `frontend_port`, `mode`, `backend_ready`, and `updated_at`. Never treated as proof of readiness without an actual `/health` check.
- **Race Protection & Log Rotation:** Uses `runtime/launcher.lock` with stale-PID cleanup and rotates logs exceeding `2 MB`.

---

## 3. Centralized Same-Origin Frontend API Config

- [api.ts](file:///c:/Users/prath/OneDrive/Desktop/Smoke/frontend/src/services/api.ts) contains **zero hardcoded `8000` or `8001` ports**.
- Uses `window.location.origin` by default in both Production Mode and Vite Development Mode, with optional override and one-click **Use Same-Origin** reset in Settings.
- [App.tsx](file:///c:/Users/prath/OneDrive/Desktop/Smoke/frontend/src/App.tsx) uses lightweight `/health`-first adaptive backoff (`2s → 3s → 5s → 8s`) and separates `BACKEND_STARTING`, `BACKEND_READY`, `AI_MODELS_LOADING`, `AI_MODELS_READY`, `AI_MODEL_ERROR`, `BACKEND_ERROR`, and `BACKEND_OFFLINE`.
