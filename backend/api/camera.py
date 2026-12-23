"""Phase 6 camera session start, stop, and status endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.api.security import require_lan_token
from backend.schemas.video import (
    CameraStartRequest,
    Phase6CameraStatusResponse,
    StreamValidateRequest,
    StreamValidateResponse,
)

router = APIRouter(prefix="/api", tags=["Phase 6 Camera"])


@router.post(
    "/camera/validate",
    response_model=StreamValidateResponse,
    dependencies=[Depends(require_lan_token)],
    summary="Validate an Android IP Webcam Wi-Fi stream URL before starting AI",
)
def validate_camera_stream(payload: StreamValidateRequest, request: Request) -> StreamValidateResponse:
    """Verify URL is on the local private network and yields at least one decodable frame."""
    stream_manager = request.app.state.stream_manager
    try:
        res = stream_manager.validate_ip_webcam_stream(payload.source_url)
        return StreamValidateResponse(**res)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/camera/start",
    response_model=Phase6CameraStatusResponse,
    dependencies=[Depends(require_lan_token)],
    summary="Start webcam, local video file, or push camera session",
)
def start_camera_session(payload: CameraStartRequest, request: Request) -> Phase6CameraStatusResponse:
    """Start local video, webcam, or push ingestion session safely."""
    stream_manager = request.app.state.stream_manager
    if payload.enhancement_enabled is not None:
        request.app.state.model_service.set_enhancement_enabled(payload.enhancement_enabled)

    try:
        status = stream_manager.start_camera(
            source_type=payload.source_type,
            source=payload.source,
            loop=payload.loop,
            target_fps=payload.target_fps,
        )
        return Phase6CameraStatusResponse(**status)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post(
    "/camera/stop",
    response_model=Phase6CameraStatusResponse,
    dependencies=[Depends(require_lan_token)],
    summary="Stop active camera or video session",
)
def stop_camera_session(request: Request) -> Phase6CameraStatusResponse:
    """Stop active capture loop cleanly and clear pending queue items."""
    status = request.app.state.stream_manager.stop_camera()
    return Phase6CameraStatusResponse(**status)


@router.get(
    "/camera/status",
    response_model=Phase6CameraStatusResponse,
    summary="Get active camera session and bounded queue status",
)
def get_phase6_camera_status(request: Request) -> Phase6CameraStatusResponse:
    """Return live capture state, queue depth, dropped frame count, and status indicator."""
    return Phase6CameraStatusResponse(**request.app.state.stream_manager.get_camera_status())
