"""System, GPU, and storage diagnostic endpoints."""

from __future__ import annotations

import platform
import sys

import cv2
import psutil
from fastapi import APIRouter, Query, Request

from backend.schemas.response import (
    GPUStatusResponse,
    StorageStatusResponse,
    SystemInfoResponse,
)
from utils.gpu_utils import get_gpu_info

router = APIRouter(tags=["System & Storage"])


@router.get("/system/info", response_model=SystemInfoResponse, summary="System hardware and software info")
def get_system_info(request: Request) -> SystemInfoResponse:
    """Return OS, Python, PyTorch, OpenCV, memory, SSD, and pipeline configuration info."""
    settings = request.app.state.settings
    gpu = get_gpu_info(
        preferred_device=settings.model.device,
        enable_gpu=settings.processing.enable_gpu,
    )
    mem = psutil.virtual_memory()
    disk = request.app.state.storage_service.local_manager.get_disk_usage().to_dict()
    perf = request.app.state.video_service.tracker.snapshot()

    return SystemInfoResponse(
        status="ok",
        os=platform.system(),
        os_version=platform.version(),
        python_version=sys.version.split()[0],
        pytorch_version=gpu.pytorch_version,
        opencv_version=cv2.__version__,
        system_ram_gb=round(mem.total / (1024 ** 3), 2),
        available_ram_gb=round(mem.available / (1024 ** 3), 2),
        ssd_storage=disk,
        camera_target={
            "width": settings.camera.capture_width,
            "height": settings.camera.capture_height,
            "target_fps": settings.camera.target_fps,
        },
        cnn_input_resolution={
            "width": settings.model.input_width,
            "height": settings.model.input_height,
        },
        performance=perf,
    )


@router.get("/system/gpu", response_model=GPUStatusResponse, summary="NVIDIA GPU and CUDA status")
def get_system_gpu(request: Request) -> GPUStatusResponse:
    """Return genuine PyTorch CUDA and NVIDIA GPU diagnostics (with CPU fallback)."""
    settings = request.app.state.settings
    gpu = get_gpu_info(
        preferred_device=settings.model.device,
        enable_gpu=settings.processing.enable_gpu,
    )
    return GPUStatusResponse(**gpu.to_dict())


@router.get("/storage/status", response_model=StorageStatusResponse, summary="Supabase & local SSD storage status")
def get_storage_status(
    request: Request,
    verify_cloud: bool = Query(default=False, description="Explicitly probe optional Supabase bucket when true."),
) -> StorageStatusResponse:
    """Return local SSD diagnostics and optional Supabase status without polling cloud by default."""
    summary = request.app.state.storage_service.get_status_summary(check_remote=verify_cloud)
    return StorageStatusResponse(**summary)
