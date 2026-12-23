"""Phase 6 system, performance, and LAN readiness endpoint."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Request

from backend.config import get_lan_security_config
from backend.schemas.video import (
    PerformanceMetricsSnapshot,
    Phase6CameraStatusResponse,
    Phase6ModelStatusResponse,
    Phase6SystemStatusResponse,
)

router = APIRouter(prefix="/api", tags=["Phase 6 System"])


@router.get("/system/status", response_model=Phase6SystemStatusResponse, summary="Live Phase 6 system and telemetry status")
def get_phase6_system_status(request: Request) -> Phase6SystemStatusResponse:
    """Return combined LAN config, model readiness, camera state, and rolling performance stats."""
    settings = request.app.state.settings
    model_service = request.app.state.model_service
    stream_manager = request.app.state.stream_manager
    monitor = request.app.state.monitor
    lan_cfg = get_lan_security_config(settings)

    model_stat = model_service.get_phase6_status()
    cam_stat = stream_manager.get_camera_status()
    perf_stat = monitor.snapshot(queue_dropped_override=stream_manager.frame_queue.dropped_count)

    return Phase6SystemStatusResponse(
        status="ok",
        phase="Phase 6 - Live Inference & Streaming",
        timestamp=datetime.now(timezone.utc).isoformat(),
        status_indicator=cam_stat["status_indicator"],
        device=model_stat["device"],
        precision=model_stat["precision"],
        enhancement_enabled=model_stat["enhancement_enabled"],
        lan_mode=lan_cfg["lan_mode"],
        bind_host=lan_cfg["bind_host"],
        port=lan_cfg["port"],
        lan_ipv4=lan_cfg["lan_ipv4"],
        token_required=lan_cfg["token_required"],
        token_configured=lan_cfg["token_configured"],
        cors_origins=list(settings.server.cors_origins),
        model=Phase6ModelStatusResponse(**model_stat),
        camera=Phase6CameraStatusResponse(**cam_stat),
        performance=PerformanceMetricsSnapshot(**perf_stat),
    )
