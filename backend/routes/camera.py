"""Camera connection and stream status endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas.response import CameraStatusResponse

router = APIRouter(tags=["Camera"])


@router.get("/camera/status", response_model=CameraStatusResponse, summary="Android camera stream status")
def get_camera_status(request: Request) -> CameraStatusResponse:
    """Return Android smartphone MJPEG stream status and frame queue metrics."""
    return CameraStatusResponse(**request.app.state.camera_service.get_status())
