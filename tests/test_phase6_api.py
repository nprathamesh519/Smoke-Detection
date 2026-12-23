"""Phase 6 FastAPI endpoint, MJPEG header, LAN token auth, and Streamlit UI tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.main import create_app
from backend.services.model_service import ModelService
from utils.image_utils import frame_to_jpeg_bytes
from utils.logger import redact_secrets


def _sample_jpeg(w: int = 320, h: int = 180) -> bytes:
    img = np.full((h, w, 3), fill_value=(40, 120, 200), dtype=np.uint8)
    return frame_to_jpeg_bytes(img, quality=90)


def test_phase6_api_status_frames_and_mjpeg_streams(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SMOKE_LAN_MODE", raising=False)
    monkeypatch.delenv("SMOKE_API_TOKEN", raising=False)
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        sys_resp = client.get("/api/system/status")
        assert sys_resp.status_code == 200
        sys_data = sys_resp.json()
        assert sys_data["lan_mode"] is False
        assert sys_data["lan_ipv4"] is None

        model_resp = client.get("/api/model/status")
        assert model_resp.status_code == 200
        assert model_resp.json()["precision"] == "fp32"

        # Invalid / empty frame rejected cleanly with HTTP 400
        bad_resp = client.post("/api/frames", content=b"invalid_bytes", headers={"Content-Type": "image/jpeg"})
        assert bad_resp.status_code == 400

        # Valid frame ingestion
        ok_resp = client.post(
            "/api/frames",
            files={"frame": ("sample.jpg", _sample_jpeg(), "image/jpeg")},
        )
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert body["accepted"] is True
        assert body["original_shape"] == [180, 320, 3]
        if Path("checkpoints/best_model.pth").is_file():
            assert body["enhancement_applied"] is True
            assert body["status_indicator"] == "MODEL READY"

        # MJPEG streams return proper multipart boundary headers and JPEG chunks
        for route in ("/api/stream/original", "/api/stream/enhanced", "/api/stream/compare"):
            stream_resp = client.get(f"{route}?max_frames=1")
            assert stream_resp.status_code == 200
            assert "multipart/x-mixed-replace" in stream_resp.headers["content-type"]
            assert "boundary=frame" in stream_resp.headers["content-type"]
            assert b"--frame\r\nContent-Type: image/jpeg\r\n" in stream_resp.content

        # Toggle enhancement off dynamically
        tog = client.post("/api/processing/config", json={"enhancement_enabled": False})
        assert tog.status_code == 200
        assert tog.json()["enhancement_enabled"] is False
        assert tog.json()["status_indicator"] == "ENHANCEMENT DISABLED"

        # Camera stop cleans up active push state
        stop = client.post("/api/camera/stop")
        assert stop.status_code == 200
        assert stop.json()["connected"] is False


def test_lan_mode_requires_token_and_redacts_secrets(monkeypatch, tmp_path: Path) -> None:
    secret_val = "smoke_test_lan_secret_987654"
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.setenv("SMOKE_LAN_MODE", "true")
    monkeypatch.setenv("SMOKE_API_TOKEN", secret_val)
    monkeypatch.setattr(ModelService, "_resolve_checkpoint_path", lambda self, _: tmp_path / "missing.pth")
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        sys_resp = client.get("/api/system/status")
        assert sys_resp.status_code == 200
        sys_json = sys_resp.json()
        assert sys_json["lan_mode"] is True
        assert sys_json["bind_host"] == "0.0.0.0"
        assert sys_json["token_required"] is True
        assert sys_json["token_configured"] is True

        # Protected routes reject unauthorized calls in LAN mode
        assert client.post("/api/camera/start", json={"source_type": "push"}).status_code == 401
        assert client.post("/api/camera/stop").status_code == 401
        assert client.post("/api/frames", content=_sample_jpeg(), headers={"Content-Type": "image/jpeg"}).status_code == 401

        # Wrong token rejected
        assert (
            client.post(
                "/api/camera/start",
                json={"source_type": "push"},
                headers={"X-API-Token": "wrong"},
            ).status_code
            == 401
        )

        # Valid token succeeds
        ok_start = client.post(
            "/api/camera/start",
            json={"source_type": "push"},
            headers={"X-API-Token": secret_val},
        )
        assert ok_start.status_code == 200
        assert ok_start.json()["connected"] is True

        ok_frame = client.post(
            "/api/frames",
            content=_sample_jpeg(),
            headers={"Authorization": f"Bearer {secret_val}", "Content-Type": "image/jpeg"},
        )
        assert ok_frame.status_code == 200

        assert client.post("/api/camera/stop", headers={"X-API-Token": secret_val}).status_code == 200

    # Secret must be redacted from logs
    redacted = redact_secrets(f"Attempt with token={secret_val} failed")
    assert secret_val not in redacted
    assert "[REDACTED]" in redacted


def test_streamlit_live_page_renders_when_backend_offline(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SMOKE_LAN_MODE", raising=False)
    monkeypatch.delenv("SMOKE_API_TOKEN", raising=False)
    get_settings.cache_clear()

    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not at.exception
    radio = at.sidebar.radio[0]
    radio.set_value("📷 Use Laptop Camera").run(timeout=30)
    assert not at.exception
    assert any("offline" in msg.value.lower() for msg in at.info)
    radio.set_value("📊 Model Performance").run(timeout=30)
    assert not at.exception
