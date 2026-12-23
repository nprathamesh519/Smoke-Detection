"""Startup reliability, lightweight health-check, and single-load verification tests."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.main import create_app


def test_health_is_lightweight_and_reports_ai_models_ready(monkeypatch) -> None:
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SMOKE_LAN_MODE", raising=False)
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        t0 = time.perf_counter()
        for _ in range(5):
            resp = client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok"
            assert data["startup_state"] == "AI_MODELS_READY"
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / 5.0
        assert avg_ms < 250.0

        ms = client.get("/api/model/status")
        assert ms.status_code == 200
        assert ms.json()["load_count"] == 1


def test_missing_checkpoint_reports_clean_startup_state(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SMOKE_LAN_MODE", raising=False)
    get_settings.cache_clear()

    # Point checkpoint lookup to an empty temp path and block fallback to best_model.pth
    missing = tmp_path / "missing_checkpoint.pth"
    monkeypatch.setattr(
        "backend.services.model_service.ModelService._resolve_checkpoint_path",
        lambda self, raw_path: missing,
    )

    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_status"] == "NOT_TRAINED"
        assert data["startup_state"] in ("BACKEND_READY", "AI_MODEL_ERROR")
