"""Simulated Wi-Fi IP Webcam tests: SSRF guard, credential masking, MJPEG capture, and cleanup."""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.main import create_app
from utils.image_utils import frame_to_jpeg_bytes


def _start_mock_mjpeg_server():
    frame = np.full((240, 320, 3), 125, dtype=np.uint8)
    jpeg = frame_to_jpeg_bytes(frame, quality=85)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path not in ("/video", "/videofeed"):
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                for _ in range(30):
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server


def test_ip_webcam_ssrf_guard_and_credential_masking(monkeypatch) -> None:
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SMOKE_LAN_MODE", raising=False)
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        # Reject public URLs and AWS/cloud metadata link-local IPs
        for bad_url in [
            "http://example.com/video",
            "http://169.254.169.254/latest/meta-data",
            "ftp://192.168.1.5:8080/video",
        ]:
            resp = client.post("/api/camera/validate", json={"source_url": bad_url})
            assert resp.status_code == 400

        # Credential masking on unreachable private LAN URL
        resp2 = client.post(
            "/api/camera/validate",
            json={"source_url": "http://admin:secret123@192.168.250.250:8080/video"},
        )
        assert resp2.status_code == 200
        body = resp2.json()
        assert body["valid"] is False
        assert "secret123" not in body["source_url_masked"]
        assert "***:***@" in body["source_url_masked"]


def test_ip_webcam_stream_validate_start_process_and_stop(monkeypatch) -> None:
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SMOKE_LAN_MODE", raising=False)
    get_settings.cache_clear()

    server = _start_mock_mjpeg_server()
    port = server.server_address[1]
    stream_url = f"http://127.0.0.1:{port}/video"

    app = create_app()
    try:
        with TestClient(app) as client:
            val = client.post("/api/camera/validate", json={"source_url": stream_url})
            assert val.status_code == 200
            v_data = val.json()
            assert v_data["valid"] is True
            assert v_data["width"] == 320
            assert v_data["height"] == 240

            start = client.post(
                "/api/camera/start",
                json={
                    "source_type": "ip_webcam",
                    "source": stream_url,
                    "loop": False,
                    "target_fps": 5,
                    "enhancement_enabled": True,
                },
            )
            assert start.status_code == 200
            s_data = start.json()
            assert s_data["connected"] is True
            assert s_data["source_type"] == "ip_webcam"
            assert s_data["capture_resolution"] == {"width": 320, "height": 240}

            time.sleep(0.6)
            snap_orig = client.get("/api/snapshot/original")
            snap_enh = client.get("/api/snapshot/enhanced")
            assert snap_orig.status_code == 200
            assert snap_enh.status_code == 200
            assert len(snap_orig.content) > 500
            assert len(snap_enh.content) > 500

            stop = client.post("/api/camera/stop", json={})
            assert stop.status_code == 200
            assert stop.json()["connected"] is False

            # SmokeNet-Lite checkpoint still loaded exactly once
            ms = client.get("/api/model/status")
            assert ms.json()["load_count"] == 1
    finally:
        server.shutdown()
        server.server_close()
