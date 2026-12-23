"""Phase 6 frame ingestion endpoint for push clients and live testing."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from backend.api.security import require_lan_token
from backend.schemas.video import FrameIngestResponse

router = APIRouter(prefix="/api", tags=["Phase 6 Frames"])


@router.post(
    "/frames",
    response_model=FrameIngestResponse,
    dependencies=[Depends(require_lan_token)],
    summary="Ingest a single compressed video frame for live inference and streaming",
)
async def ingest_frame(
    request: Request,
    sync: bool = Query(default=True, description="Wait for bounded worker completion before returning."),
) -> FrameIngestResponse:
    """Accept multipart ('frame'/'file') or raw JPEG bytes, validate, enqueue (max=2), and stream."""
    content_type = (request.headers.get("content-type") or "").lower()
    raw_bytes = b""

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("frame") or form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Multipart request must include a 'frame' or 'file' field.")
        raw_bytes = await upload.read()
    else:
        raw_bytes = await request.body()

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty frame payload.")

    stream_manager = request.app.state.stream_manager
    try:
        item = await asyncio.to_thread(stream_manager.ingest_frame_bytes, raw_bytes, sync)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pkg = item.result
    if pkg is not None:
        return FrameIngestResponse(
            accepted=True,
            frame_seq=pkg.frame_seq,
            status_indicator=pkg.status_indicator,
            enhancement_applied=pkg.enhancement_applied,
            original_shape=list(pkg.original_bgr.shape),
            output_shape=list(pkg.enhanced_bgr.shape) if pkg.enhanced_bgr is not None else list(pkg.original_bgr.shape),
            decode_ms=pkg.decode_ms,
            preprocess_ms=pkg.preprocess_ms,
            inference_ms=pkg.inference_ms,
            postprocess_ms=pkg.postprocess_ms,
            total_latency_ms=pkg.total_latency_ms,
            warning=pkg.warning,
        )

    indicator = stream_manager.compute_status_indicator()
    warn = item.error or ("Frame dropped from bounded queue due to newer arrival." if item.dropped else None)
    return FrameIngestResponse(
        accepted=True,
        frame_seq=item.seq,
        status_indicator=indicator,
        enhancement_applied=False,
        warning=warn,
    )
