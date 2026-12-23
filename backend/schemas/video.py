"""Pydantic request and response schemas for Phase 6 live video inference and streaming."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class CameraStartRequest(BaseModel):
    """Configuration payload to start a live or prerecorded video session."""

    source_type: Literal["webcam", "video_file", "push", "mock", "ip_webcam"] = "video_file"
    source: Optional[str] = Field(
        default=None,
        description="Webcam index (e.g. '0'), local video path, IP Webcam URL, or omitted for push/mock.",
    )
    loop: bool = Field(
        default=True,
        description="When source_type='video_file', loop smoothly when end of file is reached.",
    )
    target_fps: Optional[int] = Field(
        default=None,
        ge=1,
        le=60,
        description="Optional capture pacing cap in FPS.",
    )
    enhancement_enabled: Optional[bool] = Field(
        default=None,
        description="Optional override to enable/disable CNN enhancement on startup.",
    )


class StreamValidateRequest(BaseModel):
    """Request payload to validate an Android IP Webcam Wi-Fi stream URL before starting AI."""

    source_url: str = Field(..., min_length=7, max_length=512)


class StreamValidateResponse(BaseModel):
    """Validation result for a local Wi-Fi IP Webcam URL."""

    valid: bool
    source_url_masked: str
    width: Optional[int] = None
    height: Optional[int] = None
    message: str


class ProcessingConfigRequest(BaseModel):
    """Runtime toggles for conservative live frame enhancement."""

    enhancement_enabled: bool


class Phase6CameraStatusResponse(BaseModel):
    """Detailed live camera, queue, and session state."""

    camera_status: str
    status_indicator: str
    connected: bool
    active: bool
    source_type: Optional[str]
    source: Optional[str]
    loop: bool
    capture_resolution: Dict[str, int]
    target_fps: int
    queue_size: int
    max_frame_queue: int
    dropped_frames: int
    frames_received: int
    frames_processed: int
    last_error: Optional[str] = None
    message: str


class Phase6ModelStatusResponse(BaseModel):
    """Model readiness, precision, checkpoint metadata, and GPU error state."""

    model_status: str
    status_indicator: str
    model_name: str
    trained: bool
    loaded: bool
    checkpoint_loaded_once: bool
    load_count: int
    checkpoint_path: str
    checkpoint_exists: bool
    epoch: Optional[int] = None
    total_parameters: Optional[int] = None
    parameter_size_mb: Optional[float] = None
    device: str
    precision: str
    enhancement_enabled: bool
    input_resolution: Dict[str, int]
    last_gpu_error: Optional[str] = None
    message: str


class PerformanceMetricsSnapshot(BaseModel):
    """Rolling latency, FPS, drop count, and memory metrics."""

    window_size: int
    capture_ms: Optional[float] = None
    decode_ms: Optional[float] = None
    preprocess_ms: Optional[float] = None
    inference_ms: Optional[float] = None
    postprocess_ms: Optional[float] = None
    total_latency_ms: Optional[float] = None
    camera_fps: Optional[float] = None
    inference_fps: Optional[float] = None
    output_stream_fps: Optional[float] = None
    frames_received: int
    frames_processed: int
    frames_dropped: int
    consecutive_errors: int
    gpu_allocated_mb: Optional[float] = None
    gpu_reserved_mb: Optional[float] = None
    gpu_peak_mb: Optional[float] = None
    gpu_free_mb: Optional[float] = None
    cpu_ram_rss_mb: Optional[float] = None
    system_ram_used_pct: Optional[float] = None


class Phase6SystemStatusResponse(BaseModel):
    """Comprehensive system, security/LAN, model, camera, and performance telemetry."""

    status: str
    phase: str
    timestamp: str
    status_indicator: str
    device: str
    precision: str
    enhancement_enabled: bool
    lan_mode: bool
    bind_host: str
    port: int
    lan_ipv4: Optional[str] = None
    token_required: bool
    token_configured: bool
    cors_origins: List[str]
    model: Phase6ModelStatusResponse
    camera: Phase6CameraStatusResponse
    performance: PerformanceMetricsSnapshot


class FrameIngestResponse(BaseModel):
    """Response returned after submitting a frame to POST /api/frames."""

    accepted: bool
    frame_seq: int
    status_indicator: str
    enhancement_applied: bool
    original_shape: Optional[List[int]] = None
    output_shape: Optional[List[int]] = None
    decode_ms: Optional[float] = None
    preprocess_ms: Optional[float] = None
    inference_ms: Optional[float] = None
    postprocess_ms: Optional[float] = None
    total_latency_ms: Optional[float] = None
    warning: Optional[str] = None
