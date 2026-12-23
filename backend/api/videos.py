"""Additive FastAPI endpoints for video upload/enhancement jobs, results, and image compare."""

from __future__ import annotations

import base64
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi import Request

from backend.api.security import require_lan_token
from backend.services.video_job_service import ALLOWED_VIDEO_EXTENSIONS, MAX_VIDEO_UPLOAD_BYTES
from utils.image_utils import frame_to_jpeg_bytes

router = APIRouter(prefix="/api", tags=["Video Enhancement & Results"])


@router.post(
    "/videos/enhance",
    dependencies=[Depends(require_lan_token)],
    summary="Upload a video clip and start background SmokeNet-Lite enhancement",
)
async def enhance_video_upload(
    request: Request,
    file: UploadFile = File(...),
    quality_mode: str = Form(default="Standard"),
    save_output: bool = Form(default=True),
) -> dict:
    """Validate and stream uploaded video to temp disk, then launch single-model enhancement job."""
    filename = file.filename or "uploaded.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format. Please upload an MP4, AVI, or MOV file.",
        )

    job_svc = request.app.state.video_job_service
    uploads_dir = job_svc.output_dir / "_uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    temp_path = uploads_dir / f"{uuid.uuid4().hex}{ext}"

    total_written = 0
    try:
        with temp_path.open("wb") as out_fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > MAX_VIDEO_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Uploaded video exceeds the 250 MB size limit.",
                    )
                out_fh.write(chunk)
    except HTTPException:
        temp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed reading uploaded video: {exc}") from exc
    finally:
        await file.close()

    try:
        job = job_svc.start_video_job(
            temp_upload_path=temp_path,
            original_filename=filename,
            quality_mode=quality_mode,
            save_output=save_output,
        )
        return job.to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/videos/jobs/{job_id}", summary="Get genuine video enhancement job progress")
def get_video_job_status(job_id: str, request: Request) -> dict:
    job = request.app.state.video_job_service.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video processing job not found.")
    return job


@router.post(
    "/videos/jobs/{job_id}/cancel",
    dependencies=[Depends(require_lan_token)],
    summary="Cancel an active video processing job",
)
def cancel_video_job(job_id: str, request: Request) -> dict:
    job = request.app.state.video_job_service.cancel_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video processing job not found.")
    return job


@router.get("/results", summary="List saved enhanced video results on local SSD")
def list_saved_results(request: Request) -> dict:
    items = request.app.state.video_job_service.list_saved_results()
    return {"results": items, "count": len(items)}


@router.get("/videos/{result_id}/media/{kind}", summary="Stream or download original/improved MP4")
def get_video_media(result_id: str, kind: str, request: Request) -> FileResponse:
    if kind not in ("original", "improved", "download"):
        raise HTTPException(status_code=400, detail="Media kind must be original, improved, or download.")
    try:
        path, dl_name = request.app.state.video_job_service.resolve_media_path(result_id, kind)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    headers = {"Cache-Control": "no-store"}
    if kind == "download":
        return FileResponse(path=str(path), media_type="video/mp4", filename=dl_name, headers=headers)
    return FileResponse(path=str(path), media_type="video/mp4", headers=headers)


@router.get("/videos/{result_id}/frame/{frame_idx}", summary="Fetch a synchronized original/improved video frame JPEG")
def get_video_frame_jpeg(
    result_id: str,
    frame_idx: int,
    request: Request,
    kind: str = Query(default="improved", pattern="^(original|improved)$"),
) -> Response:
    try:
        jpeg = request.app.state.video_job_service.read_synced_frame_jpeg(result_id, frame_idx, kind=kind)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post(
    "/images/enhance",
    dependencies=[Depends(require_lan_token)],
    summary="Enhance a single smoke-affected PNG/JPG photo for side-by-side comparison",
)
async def enhance_single_image_upload(
    request: Request,
    file: UploadFile = File(...),
) -> dict:
    raw = await file.read()
    await file.close()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image size exceeds 20 MB limit.")

    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Unable to decode uploaded image. Please choose a valid PNG or JPG.")

    processor = request.app.state.stream_manager.processor
    pkg = processor.process_bgr(bgr, frame_seq=0)
    if pkg.enhanced_bgr is None:
        raise HTTPException(status_code=503, detail=pkg.warning or "Trained AI model is not ready.")

    orig_jpeg = frame_to_jpeg_bytes(pkg.original_bgr, quality=92)
    enh_jpeg = frame_to_jpeg_bytes(pkg.enhanced_bgr, quality=92)
    return {
        "filename": file.filename or "image.jpg",
        "width": int(pkg.original_bgr.shape[1]),
        "height": int(pkg.original_bgr.shape[0]),
        "inference_ms": pkg.inference_ms,
        "total_latency_ms": pkg.total_latency_ms,
        "original_data_url": "data:image/jpeg;base64," + base64.b64encode(orig_jpeg).decode("ascii"),
        "enhanced_data_url": "data:image/jpeg;base64," + base64.b64encode(enh_jpeg).decode("ascii"),
    }
