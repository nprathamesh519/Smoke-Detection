"""Tests for Mode A SPA serving, API 404 isolation, port conflict fallback, and runtime state."""

from __future__ import annotations

import socket
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.main import create_app
from backend.runtime_manager import is_port_bindable, select_backend_port, write_runtime_state, read_runtime_state


def test_production_spa_serving_and_api_404_isolation(monkeypatch) -> None:
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SMOKE_LAN_MODE", raising=False)
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        # Root & nested React routes serve index.html on refresh
        for route in ["/", "/settings", "/live-camera", "/detections", "/alerts", "/results"]:
            resp = client.get(route)
            assert resp.status_code == 200
            assert "SmokeVision AI" in resp.text

        # Missing API endpoints must return JSON 404, never index.html
        for bad_api in ["/api/does-not-exist", "/system/nonexistent", "/health/extra"]:
            resp = client.get(bad_api)
            assert resp.status_code == 404
            assert resp.json()["detail"] == "Not Found"


def test_port_conflict_skips_unrelated_sockets_without_killing(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("SMOKE_BACKEND_PORT", raising=False)

    # Occupy two ephemeral ports simulating unrelated services (like jhi_service.exe on 8000)
    s1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s1.bind(("127.0.0.1", 0))
        p1 = s1.getsockname()[1]
        s1.listen(1)

        s2.bind(("127.0.0.1", p1 + 1))
        s2.listen(1)

        # Ensure select_backend_port skips p1 and p1+1 and finds a free port >= p1+2
        assert is_port_bindable("127.0.0.1", p1) is False
        assert is_port_bindable("127.0.0.1", p1 + 1) is False
        selected, reused = select_backend_port(preferred_start=p1, preferred_end=p1 + 10)
        assert selected is not None
        assert selected >= p1 + 2
        assert reused is False
    finally:
        s1.close()
        s2.close()


def test_runtime_state_roundtrip(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("backend.runtime_manager.RUNTIME_DIR", tmp_path)
    monkeypatch.setattr("backend.runtime_manager.RUNTIME_FILE", tmp_path / "smokevision_runtime.json")

    write_runtime_state(
        backend_host="127.0.0.1",
        backend_port=8001,
        frontend_port=8001,
        mode="production",
        backend_ready=True,
    )
    loaded = read_runtime_state()
    assert loaded is not None
    assert loaded["service"] == "SmokeVision AI"
    assert loaded["backend_port"] == 8001
    assert loaded["mode"] == "production"
    assert loaded["backend_ready"] is True
