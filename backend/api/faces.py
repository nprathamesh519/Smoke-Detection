"""Face detection and face crop enhancement endpoints (detection only, no identification)."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/faces", tags=["Face Detection & Enhancement"])


@router.get("/latest", summary="Get latest detected face boxes and original/enhanced face crops")
def get_latest_faces(request: Request) -> Dict[str, Any]:
    pipeline = request.app.state.unified_pipeline
    latest = pipeline.get_latest_analysis()
    return {
        "face_detection_enabled": pipeline.face_detection_enabled,
        "face_enhancement_enabled": pipeline.face_enhancement_enabled,
        "faces": latest.get("face_detections", []),
        "crops": pipeline.get_latest_face_crops(),
    }
