"""People tracking and counting endpoints."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, Request

from backend.api.security import require_lan_token

router = APIRouter(prefix="/api/tracking", tags=["People Tracking & Counting"])


@router.get("/summary", summary="Get current visible, unique session, and total detection counts")
def get_tracking_summary(request: Request) -> Dict[str, Any]:
    return request.app.state.unified_pipeline.person_tracker.get_summary()


@router.post(
    "/reset",
    dependencies=[Depends(require_lan_token)],
    summary="Reset session tracking IDs and alert cooldowns",
)
def reset_tracking_session(request: Request) -> Dict[str, Any]:
    pipeline = request.app.state.unified_pipeline
    pipeline.reset_session()
    return {
        "reset": True,
        "tracking": pipeline.person_tracker.get_summary(),
    }
