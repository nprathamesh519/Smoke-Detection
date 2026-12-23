"""Tests for FastAPI endpoints, model status (NOT_TRAINED / TRAINED), and error handling."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app


def test_health_endpoint(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SUPABASE_SECRET_KEY", raising=False)
    monkeypatch.setattr(
        "backend.services.model_service.ModelService._resolve_checkpoint_path",
        lambda self, _: tmp_path / "missing.pt",
    )
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_status"] == "NOT_TRAINED"
        assert data["device"] in ("cuda", "cpu")


def test_model_status_endpoint_reports_not_trained(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "backend.services.model_service.ModelService._resolve_checkpoint_path",
        lambda self, _: tmp_path / "missing.pt",
    )
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/model/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_status"] == "NOT_TRAINED"
        assert data["trained"] is False
        assert data["loaded"] is False


def test_model_status_endpoint_reports_trained_when_checkpoint_exists(monkeypatch) -> None:
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SUPABASE_SECRET_KEY", raising=False)
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/model/status")
        assert resp.status_code == 200
        data = resp.json()
        if Path("checkpoints/best_model.pth").is_file():
            assert data["model_status"] == "TRAINED"
            assert data["trained"] is True
            assert data["loaded"] is True


def test_system_gpu_and_info_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        sys_resp = client.get("/system/info")
        assert sys_resp.status_code == 200
        sys_data = sys_resp.json()
        assert sys_data["camera_target"]["width"] == 1280
        assert sys_data["camera_target"]["height"] == 720
        assert sys_data["cnn_input_resolution"]["width"] == 256

        gpu_resp = client.get("/system/gpu")
        assert gpu_resp.status_code == 200
        assert gpu_resp.json()["selected_device"] in ("cuda", "cpu")


def test_storage_status_endpoint_without_cloud_calls(monkeypatch) -> None:
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SUPABASE_SECRET_KEY", raising=False)
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/storage/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["bucket"] == "smoke-datasets"
        assert data["storage_status"] == "NOT_CONFIGURED"


def test_inference_rejected_when_not_trained(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "backend.services.model_service.ModelService._resolve_checkpoint_path",
        lambda self, _: tmp_path / "missing.pt",
    )
    app = create_app()
    with TestClient(app) as client:
        resp = client.post("/inference/frame")
        assert resp.status_code == 503
        assert "NOT_TRAINED" in resp.json()["detail"]
