"""Genuine backend API client and local-read fallback for the Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from backend.config import PROJECT_ROOT, get_settings


def _fetch_json(base_url: str, path: str, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(f"{base_url.rstrip('/')}{path}", timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def post_backend_json(
    base_url: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    api_token: str = "",
    timeout: float = 4.0,
) -> tuple[bool, Any]:
    """Send a POST request to FastAPI and return (ok, parsed_json_or_error)."""
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if api_token.strip():
        headers["X-API-Token"] = api_token.strip()
    try:
        resp = requests.post(
            f"{base_url.rstrip('/')}{path}",
            json=payload if payload is not None else {},
            headers=headers,
            timeout=timeout,
        )
        try:
            body = resp.json()
        except Exception:
            body = {"detail": resp.text}
        if 200 <= resp.status_code < 300:
            return True, body
        return False, body.get("detail", f"HTTP {resp.status_code}")
    except Exception as exc:
        return False, str(exc)


def collect_dashboard_state() -> Dict[str, Any]:
    """Fetch genuine status from FastAPI; never invent GPU, FPS, or accuracy figures."""
    settings = get_settings()
    base_url = settings.dashboard.backend_url

    health = _fetch_json(base_url, "/health")
    backend_connected = health is not None

    if backend_connected:
        system_info = _fetch_json(base_url, "/system/info") or {}
        gpu_info = _fetch_json(base_url, "/system/gpu") or {}
        model_info = _fetch_json(base_url, "/model/status") or {}
        storage_info = _fetch_json(base_url, "/storage/status") or {}
        camera_info = _fetch_json(base_url, "/camera/status") or {}
        inference_info = _fetch_json(base_url, "/inference/status") or {}
        live_status = _fetch_json(base_url, "/api/system/status") or {}
        if live_status.get("model"):
            model_info = {**model_info, **live_status["model"]}
    else:
        # Inspect genuine local state directly when FastAPI server is not running
        from backend.services.camera_service import CameraService
        from backend.services.model_service import ModelService
        from backend.services.storage_service import SupabaseStorageService
        from utils.gpu_utils import get_gpu_info

        gpu_obj = get_gpu_info(
            preferred_device=settings.model.device,
            enable_gpu=settings.processing.enable_gpu,
        )
        gpu_info = gpu_obj.to_dict()
        model_info = ModelService(settings=settings).get_status()
        storage_info = SupabaseStorageService().get_status_summary()
        camera_info = CameraService(settings=settings).get_status()
        system_info = {
            "ssd_storage": storage_info.get("local_storage", {}).get("disk_usage", {}),
            "cnn_input_resolution": {
                "width": settings.model.input_width,
                "height": settings.model.input_height,
            },
            "camera_target": {
                "width": settings.camera.capture_width,
                "height": settings.camera.capture_height,
                "target_fps": settings.camera.target_fps,
            },
            "performance": {"fps": None, "avg_latency_ms": None, "total_frames": 0},
        }
        inference_info = {
            "inference_ready": False,
            "model_status": model_info.get("model_status", "NOT_TRAINED"),
            "performance": system_info["performance"],
        }
        live_status = {}

    return {
        "backend_connected": backend_connected,
        "backend_url": base_url,
        "settings": settings,
        "health": health or {},
        "system": system_info,
        "gpu": gpu_info,
        "model": model_info,
        "storage": storage_info,
        "camera": camera_info,
        "inference": inference_info,
        "live_status": live_status,
        "evaluation": collect_evaluation_artifacts(),
    }


def collect_evaluation_artifacts() -> Dict[str, Any]:
    """Load genuine Phase 5 evaluation JSONs and visual comparison paths if present."""
    eval_dir = PROJECT_ROOT / "outputs" / "evaluation"
    val_summary_path = eval_dir / "validation_summary.json"
    bench_path = eval_dir / "inference_benchmark.json"

    val_summary = None
    if val_summary_path.is_file():
        try:
            val_summary = json.loads(val_summary_path.read_text(encoding="utf-8"))
        except Exception:
            val_summary = None

    benchmark = None
    if bench_path.is_file():
        try:
            benchmark = json.loads(bench_path.read_text(encoding="utf-8"))
        except Exception:
            benchmark = None

    comp_dir = eval_dir / "comparisons"
    qual_dir = eval_dir / "real_smoke_qualitative"
    comparisons = sorted(str(p) for p in comp_dir.glob("*.png")) if comp_dir.is_dir() else []
    qualitative = sorted(str(p) for p in qual_dir.glob("*.png")) if qual_dir.is_dir() else []

    return {
        "validation_summary": val_summary,
        "benchmark": benchmark,
        "comparison_images": comparisons,
        "qualitative_images": qualitative,
    }
