"""Model status and inference readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.schemas.response import InferenceStatusResponse, ModelStatusResponse

router = APIRouter(tags=["Model & Inference"])


@router.get("/model/status", response_model=ModelStatusResponse, summary="CNN model training and load status")
def get_model_status(request: Request) -> ModelStatusResponse:
    """Return genuine model status; reports NOT_TRAINED when no checkpoint exists."""
    return ModelStatusResponse(**request.app.state.model_service.get_status())


@router.get("/inference/status", response_model=InferenceStatusResponse, summary="Live inference readiness")
def get_inference_status(request: Request) -> InferenceStatusResponse:
    """Report whether the live video inference pipeline is ready."""
    return InferenceStatusResponse(**request.app.state.video_service.get_inference_status())


@router.post("/inference/frame", summary="Run frame inference (unavailable until Phase 4 training)")
def reject_untrained_inference(request: Request) -> dict:
    """Reject live inference requests cleanly when no trained CNN checkpoint is loaded."""
    status = request.app.state.model_service.get_status()
    if not status["loaded"]:
        raise HTTPException(
            status_code=503,
            detail="CNN model is NOT_TRAINED. Inference is unavailable until a trained model checkpoint exists.",
        )
    raise HTTPException(
        status_code=501,
        detail="Live frame upload endpoint will be enabled after Phase 4 model validation.",
    )
