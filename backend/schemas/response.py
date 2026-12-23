"""Structured API response models for the FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    phase: str
    service: str
    timestamp: str
    model_status: str
    storage_status: str
    device: str
    startup_state: str = "BACKEND_READY"
    startup_message: str = "Backend ready."
    startup_duration_ms: Optional[float] = None
    last_error: Optional[str] = None


class SystemInfoResponse(BaseModel):
    status: str
    os: str
    os_version: str
    python_version: str
    pytorch_version: str
    opencv_version: str
    system_ram_gb: Optional[float]
    available_ram_gb: Optional[float]
    ssd_storage: Dict[str, Any]
    camera_target: Dict[str, int]
    cnn_input_resolution: Dict[str, int]
    performance: Dict[str, Any]


class GPUStatusResponse(BaseModel):
    status: str
    pytorch_version: str
    cuda_available: bool
    cuda_runtime_version: Optional[str]
    cudnn_version: Optional[str]
    device_count: int
    device_name: Optional[str]
    total_vram_mb: Optional[float]
    allocated_vram_mb: Optional[float]
    reserved_vram_mb: Optional[float]
    free_vram_mb: Optional[float]
    selected_device: str
    fallback_mode: bool
    message: str


class ModelStatusResponse(BaseModel):
    model_status: str
    trained: bool
    loaded: bool
    checkpoint_path: str
    checkpoint_exists: bool
    device: str
    input_resolution: Dict[str, int]
    precision: str
    message: str


class StorageStatusResponse(BaseModel):
    storage_status: str
    provider: str
    supabase_configured: bool
    supabase_connected: bool
    supabase_url: Optional[str]
    bucket: str
    bucket_exists: Optional[bool]
    bucket_private: Optional[bool]
    message: str
    instructions: Optional[List[str]] = None
    local_storage: Dict[str, Any] = Field(default_factory=dict)


class CameraStatusResponse(BaseModel):
    camera_status: str
    connected: bool
    source: Optional[str]
    capture_resolution: Dict[str, int]
    target_fps: int
    queue_size: int
    max_frame_queue: int
    dropped_frames: int
    message: str


class InferenceStatusResponse(BaseModel):
    inference_ready: bool
    model_status: str
    device: str
    cnn_input_resolution: Dict[str, int]
    output_resolution: Dict[str, int]
    performance: Dict[str, Any]
    message: str
