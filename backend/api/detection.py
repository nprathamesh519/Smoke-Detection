"""Unified AI detection, configuration, and single-image analysis endpoints."""

from __future__ import annotations

import base64
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from backend.api.security import require_lan_token
from utils.image_utils import frame_to_jpeg_bytes

router = APIRouter(prefix="/api/detection", tags=["AI Detection & Pipeline"])


class PipelineConfigUpdate(BaseModel):
    operating_mode: Optional[str] = Field(default=None, pattern="^(mode_1|mode_2|mode_3)$")
    smoke_enhancement_enabled: Optional[bool] = None
    person_detection_enabled: Optional[bool] = None
    person_tracking_enabled: Optional[bool] = None
    face_detection_enabled: Optional[bool] = None
    face_enhancement_enabled: Optional[bool] = None
    alerts_enabled: Optional[bool] = None
    confidence_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    iou_threshold: Optional[float] = Field(default=None, ge=0.1, le=0.95)
    detection_source: Optional[str] = Field(default=None, pattern="^(enhanced|original)$")


@router.get("/status", summary="Get unified AI pipeline configuration and module readiness")
def get_detection_status(request: Request) -> Dict[str, Any]:
    pipeline = request.app.state.unified_pipeline
    return {
        "config": pipeline.get_config(),
        "latest": pipeline.get_latest_analysis(),
    }


@router.post(
    "/config",
    dependencies=[Depends(require_lan_token)],
    summary="Update AI pipeline operating mode, toggles, or thresholds",
)
def update_detection_config(payload: PipelineConfigUpdate, request: Request) -> Dict[str, Any]:
    pipeline = request.app.state.unified_pipeline
    try:
        updated = pipeline.update_config(
            operating_mode=payload.operating_mode,
            smoke_enhancement_enabled=payload.smoke_enhancement_enabled,
            person_detection_enabled=payload.person_detection_enabled,
            person_tracking_enabled=payload.person_tracking_enabled,
            face_detection_enabled=payload.face_detection_enabled,
            face_enhancement_enabled=payload.face_enhancement_enabled,
            alerts_enabled=payload.alerts_enabled,
            confidence_threshold=payload.confidence_threshold,
            iou_threshold=payload.iou_threshold,
            detection_source=payload.detection_source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"config": updated}


@router.get("/latest", summary="Get latest frame detection, tracking, and latency results")
def get_latest_detections(request: Request) -> Dict[str, Any]:
    return request.app.state.unified_pipeline.get_latest_analysis()


@router.post(
    "/analyze-image",
    dependencies=[Depends(require_lan_token)],
    summary="Run SmokeNet-Lite + enabled person/face AI analysis on a single image",
)
async def analyze_single_image(request: Request, file: UploadFile = File(...)) -> Dict[str, Any]:
    raw = await file.read()
    if not raw or len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Invalid or oversized image file (max 15 MB).")

    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise HTTPException(status_code=400, detail="Could not decode image file.")

    pipeline = request.app.state.unified_pipeline
    pkg = pipeline.smoke_service.process(bgr, frame_seq=0)
    res = pipeline.analyze_frame(
        original_bgr=pkg.original_bgr,
        enhanced_bgr=pkg.enhanced_bgr,
        frame_seq=0,
        smoke_ms=pkg.inference_ms,
    )

    orig_b64 = base64.b64encode(pkg.original_jpeg).decode("ascii")
    ann_jpeg = frame_to_jpeg_bytes(res["annotated_bgr"], quality=90)
    ann_b64 = base64.b64encode(ann_jpeg).decode("ascii")

    return {
        "filename": file.filename or "image.jpg",
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
        "original_data_url": f"data:image/jpeg;base64,{orig_b64}",
        "annotated_data_url": f"data:image/jpeg;base64,{ann_b64}",
        "analysis": res["analysis"],
        "face_crops": res["face_crops"],
    }
