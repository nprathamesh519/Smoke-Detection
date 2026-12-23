"""Phase 6 model status and runtime processing toggle endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.api.security import require_lan_token
from backend.schemas.video import Phase6ModelStatusResponse, ProcessingConfigRequest

router = APIRouter(prefix="/api", tags=["Phase 6 Model"])


@router.get("/model/status", response_model=Phase6ModelStatusResponse, summary="Phase 6 model status and checkpoint info")
def get_phase6_model_status(request: Request) -> Phase6ModelStatusResponse:
    """Return single-load status, checkpoint epoch/params, precision, and GPU error state."""
    return Phase6ModelStatusResponse(**request.app.state.model_service.get_phase6_status())


@router.post(
    "/processing/config",
    response_model=Phase6ModelStatusResponse,
    dependencies=[Depends(require_lan_token)],
    summary="Enable or disable live CNN enhancement",
)
def update_processing_config(payload: ProcessingConfigRequest, request: Request) -> Phase6ModelStatusResponse:
    """Toggle CNN enhancement at runtime (keeps original camera stream active when disabled)."""
    request.app.state.model_service.set_enhancement_enabled(payload.enhancement_enabled)
    return Phase6ModelStatusResponse(**request.app.state.model_service.get_phase6_status())
