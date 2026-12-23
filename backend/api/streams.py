"""Phase 6 MJPEG multipart streaming and snapshot endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse

router = APIRouter(prefix="/api", tags=["Phase 6 Streams"])

_MJPEG_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Connection": "close",
}


def _mjpeg_response(request: Request, mode: str, max_frames: Optional[int]) -> StreamingResponse:
    stream_manager = request.app.state.stream_manager
    return StreamingResponse(
        stream_manager.iter_mjpeg(mode=mode, request=request, max_frames=max_frames),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers=_MJPEG_HEADERS,
    )


@router.get("/stream/original", summary="MJPEG original camera stream")
async def stream_original(
    request: Request,
    max_frames: Optional[int] = Query(default=None, ge=1, le=10000),
) -> StreamingResponse:
    """Stream original frames as MJPEG (remains available even if model fails)."""
    return _mjpeg_response(request, "original", max_frames)


@router.get("/stream/enhanced", summary="MJPEG AI-enhanced camera stream")
async def stream_enhanced(
    request: Request,
    max_frames: Optional[int] = Query(default=None, ge=1, le=10000),
) -> StreamingResponse:
    """Stream SmokeNet-Lite enhanced frames or explicit status slate when model is unavailable/disabled."""
    return _mjpeg_response(request, "enhanced", max_frames)


@router.get("/stream/compare", summary="MJPEG side-by-side original vs enhanced stream")
async def stream_compare(
    request: Request,
    max_frames: Optional[int] = Query(default=None, ge=1, le=10000),
) -> StreamingResponse:
    """Stream synchronized side-by-side [Original | Enhanced] MJPEG video."""
    return _mjpeg_response(request, "compare", max_frames)


@router.get("/snapshot/{mode}", summary="Single JPEG snapshot for dashboard or quick inspection")
def get_snapshot(mode: str, request: Request) -> Response:
    """Return the latest JPEG frame for mode in ('original', 'enhanced', 'compare')."""
    try:
        jpeg, seq, indicator = request.app.state.stream_manager.get_snapshot_jpeg(mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "X-Smoke-Frame-Seq": str(seq),
            "X-Smoke-Status": indicator,
        },
    )
