# FastAPI & MJPEG API Documentation

- **Swagger UI:** `/docs` | **ReDoc:** `/redoc`
- **LAN Auth Header (when `SMOKE_LAN_MODE=true`):** `X-API-Token: <SMOKE_API_TOKEN>` or `Authorization: Bearer <SMOKE_API_TOKEN>`

| Method | Path | Auth (LAN Mode) | Purpose |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Backend health, `model_status` (`TRAINED`/`NOT_TRAINED`), `device` (`cuda`/`cpu`). |
| `GET` | `/api/system/status` | Public | Full Phase 6–9 state: LAN mode, `lan_ipv4` (shown only in LAN mode), model telemetry, camera state, rolling FPS/latency/memory. |
| `GET` | `/api/model/status` | Public | Single-load verification (`load_count == 1`), `epoch`, `total_parameters`, `precision` (`fp32`), `status_indicator`. |
| `POST` | `/api/processing/config` | Token | Toggle `{"enhancement_enabled": true|false}` live without stopping `/api/stream/original`. |
| `POST` | `/api/camera/start` | Token | Start `"push"`, `"video_file"`, or `"webcam"` session (`source_type`, `source`, `loop`, `target_fps`, `enhancement_enabled`). |
| `POST` | `/api/camera/stop` | Token | Stop active session and clear bounded queue (`maxsize=2`). |
| `GET` | `/api/camera/status` | Public | Capture state, `queue_size`, `dropped_frames`, `frames_received`, `frames_processed`. |
| `POST` | `/api/frames` | Token | Upload raw `image/jpeg` or multipart `frame` (query `?sync=false` for low-latency mobile capture). |
| `GET` | `/api/stream/original` | Public | Multipart MJPEG (`multipart/x-mixed-replace; boundary=frame`) original video feed. |
| `GET` | `/api/stream/enhanced` | Public | Multipart MJPEG `SmokeNet-Lite` restored video feed (or honest status notice slate). |
| `GET` | `/api/stream/compare` | Public | Synchronized side-by-side `[Original | Enhanced]` MJPEG stream. |
| `GET` | `/api/snapshot/{mode}` | Public | Latest single JPEG frame (`original`, `enhanced`, or `compare`). |
