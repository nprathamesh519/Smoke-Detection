# SmokeVision AI — Android Wi-Fi IP Webcam Integration Report

**Generated:** 2026-12-20  
**Checkpoint Integrity:** `checkpoints/best_model.pth`, `checkpoints/yolov8n.pt`, and `checkpoints/face_detection_yunet_2023mar.onnx` — **Unmodified**

---

## 1. Overview

Android **IP Webcam** integration allows an Android smartphone on the same private Wi-Fi network to stream live MJPEG video directly to the laptop's FastAPI backend (`cv2.VideoCapture`) without building an Android APK, enabling USB debugging, or installing browser HTTPS certificates.

```text
Android Phone (IP Webcam App: http://<PHONE_IP>:8080/video)
   |  (Private Wi-Fi)
   v
FastAPI StreamManager (source_type="ip_webcam", max_frame_queue=2)
   |
   +--> Original Stream (/api/stream/original)
   +--> SmokeNet-Lite -> YOLOv8n -> Tracker -> YuNet -> Face Enhancer -> Alerts
   +--> Enhanced Stream (/api/stream/enhanced) + Side-by-Side React Live Camera UI
```

---

## 2. Files Created & Modified

- **Backend:**
  - [video.py](file:///c:/Users/prath/OneDrive/Desktop/Smoke/backend/schemas/video.py) — Added `"ip_webcam"` to `CameraStartRequest.source_type`, plus `StreamValidateRequest` and `StreamValidateResponse`.
  - [stream_manager.py](file:///c:/Users/prath/OneDrive/Desktop/Smoke/backend/services/stream_manager.py) — Added `_validate_ip_webcam_url()` (private/loopback Wi-Fi guard + credential masking), `validate_ip_webcam_stream()`, `source_type="ip_webcam"` startup check, `_ip_webcam_capture_loop()` (bounded queue + up to `5` automatic reconnect attempts on Wi-Fi drop + safe `cap.release()`), and actual decoded `capture_resolution` reporting.
  - [camera.py](file:///c:/Users/prath/OneDrive/Desktop/Smoke/backend/api/camera.py) — Added `POST /api/camera/validate` (token-protected in LAN mode).
- **Frontend:**
  - [api.ts](file:///c:/Users/prath/OneDrive/Desktop/Smoke/frontend/src/types/api.ts) — Added `capture_resolution` to `CameraStatusResponse` and `StreamValidateResponse`.
  - [cameraService.ts](file:///c:/Users/prath/OneDrive/Desktop/Smoke/frontend/src/services/cameraService.ts) — Added `validateIpWebcam()` and `startIpWebcamSession()`.
  - [LiveCamera.tsx](file:///c:/Users/prath/OneDrive/Desktop/Smoke/frontend/src/pages/LiveCamera.tsx) — Added **Camera Source** selector (**Laptop Webcam** | **Android IP Webcam**), URL input, **Test Stream** button, **Start Phone Stream** / **Stop Phone Stream**, live FPS/resolution/latency/detection metrics, reconnect banner, and automatic teardown on unmount.
  - [Help.tsx](file:///c:/Users/prath/OneDrive/Desktop/Smoke/frontend/src/pages/Help.tsx) — Added beginner-friendly Android IP Webcam setup instructions.
- **Tests:**
  - [test_ip_webcam.py](file:///c:/Users/prath/OneDrive/Desktop/Smoke/tests/test_ip_webcam.py)

---

## 3. Security & Privacy Controls

- **Local Network Guard:** Only `http://`, `https://`, or `rtsp://` URLs targeting private LAN IPs (`192.168.x.x`, `10.x.x.x`, `172.16-31.x.x`), `localhost`, `127.0.0.1`, or `.local` are accepted; public internet hosts and link-local `169.254.x.x` metadata endpoints return HTTP `400`.
- **Credential Masking:** Any `username:password@` in a URL is masked (`***:***@`) before status display or logging; no credentials are stored in frontend source code.
- **Authentication:** `POST /api/camera/validate`, `/api/camera/start`, and `/api/camera/stop` preserve `require_lan_token`.

---

## 4. Test Results (Simulated vs Physical)

| Test Type | Details | Result |
| --- | --- | --- |
| **Simulated MJPEG Server (`tests/test_ip_webcam.py`)** | Tested SSRF rejection, credential masking, `POST /api/camera/validate`, `POST /api/camera/start` (`source_type="ip_webcam"`), live `/api/snapshot/original` & `/api/snapshot/enhanced`, `POST /api/camera/stop`, and `load_count == 1`. | **`2 passed` in `290.30s`** (pytest printed `2 passed`; process exited with code `1` on Windows teardown) |
| **Frontend Production Build (`npm run build`)** | `tsc -b && vite build` inside `frontend/` | **Passed (exit code `0`)** — `dist/index.html 0.47 kB`, `index-BkqJPJxY.css 34.26 kB`, `index-G9UupG41.js 552.28 kB` |
| **Physical Android Phone Test** | Live Android **IP Webcam** app over real home Wi-Fi | **Not performed** in this environment (no physical phone connected here) |

---

## 5. Simple User Setup Instructions

1. Connect your **Android phone** and **Windows laptop** to the **same Wi-Fi network**.
2. Install and open **IP Webcam** on Android, scroll down, and tap **Start server**.
3. Copy the IPv4 URL shown on the phone screen and add `/video` (for example: `http://192.168.1.5:8080/video`).
4. Start SmokeVision AI on your laptop with `start_smokevision.bat`.
5. Open **Live Camera** → choose **Android IP Webcam** → paste the URL → click **Test Stream** → click **Start Phone Stream**.
