# Live Demonstration Workflow

1. **Start Laptop FastAPI Server (Terminal 1):** `.\venv\Scripts\python.exe main.py --mode backend`
   Confirm log shows `device=cuda | precision=fp32 | model_status=TRAINED | load_count=1`.
2. **Start Streamlit Dashboard (Terminal 2):** `.\venv\Scripts\python.exe main.py --mode dashboard`
   Open `http://127.0.0.1:8501` -> select **Live Smoke Detection / Enhancement**.
3. **Connect Android Phone (or Offline Fallback Video):**
   - *Mobile:* Open **SmokeVision AI** -> Settings -> enter Laptop IPv4, port `8000`, `SMOKE_API_TOKEN` -> **Save & Reconnect** -> Home shows `CONNECTED`.
   - *Desktop Fallback (if no phone connected):* Select `video_file` (`outputs/phase6/sample_smoke_720p.mp4`) in Streamlit -> **Start Stream**.
4. **Start Camera Streaming:** On Android **Camera** tab, confirm preview -> tap **Start Streaming** (`1280×720`, `10 FPS`, JPEG `80`). Red `TRANSMITTING LIVE` indicator becomes visible.
5. **View Side-by-Side Results:** Open Android **AI Results** tab (CameraX `ImageAnalysis` remains active across tabs) and switch between **Side-by-Side**, **Original**, and **AI Enhanced**. Point out live GPU telemetry in Streamlit (`~35–40 ms` CNN inference, `~83–86 ms` pipeline, `80.59 MB` peak VRAM).
6. **Toggle Conservative Enhancement & Stop Safely:** Toggle enhancement OFF/ON to verify original video remains unbroken, then press **Stop Streaming** cleanly so camera and GPU workers release immediately.
