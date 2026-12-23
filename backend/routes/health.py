"""Health check endpoint."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Request

from backend.schemas.response import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Backend health check")
def health_check(request: Request) -> HealthResponse:
    """Return lightweight service health, startup state, model readiness, and device without triggering loads."""
    model_status = request.app.state.model_service.get_status()
    storage_status = request.app.state.storage_service.get_status_summary(check_remote=False)

    backend_err = getattr(request.app.state, "backend_error", None)
    err = backend_err or model_status.get("last_error") or model_status.get("load_error")
    if backend_err:
        startup_state = "BACKEND_ERROR"
        startup_msg = str(backend_err)
    elif model_status.get("loaded"):
        startup_state = "AI_MODELS_READY"
        startup_msg = "AI models loaded and ready."
    elif getattr(request.app.state, "models_loading", False):
        startup_state = "AI_MODELS_LOADING"
        startup_msg = "Loading SmokeNet-Lite weights onto GPU..."
    elif err:
        startup_state = "AI_MODEL_ERROR"
        startup_msg = str(err)
    else:
        startup_state = "BACKEND_READY"
        startup_msg = model_status.get("message") or "Backend ready."

    return HealthResponse(
        status="ok",
        phase="Phase 6 - Live Inference & Streaming",
        service="AI-Based See Through Smoke System",
        timestamp=datetime.now(timezone.utc).isoformat(),
        model_status=model_status["model_status"],
        storage_status=storage_status["storage_status"],
        device=model_status["device"],
        startup_state=startup_state,
        startup_message=startup_msg,
        startup_duration_ms=getattr(request.app.state, "startup_duration_ms", None),
        last_error=err,
    )
