"""Video frame preprocessing and reconstruction pipeline kept separate from model loading."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

from backend.config import AppSettings, get_settings
from backend.services.frame_processor import FrameProcessor
from backend.services.model_service import ModelService
from backend.services.performance_monitor import PerformanceMonitor
from utils.image_utils import letterbox_resize, reconstruct_from_letterbox
from utils.performance import PerformanceTracker


class VideoService:
    """Coordinates aspect-ratio-safe frame resizing, model inference, and genuine metrics."""

    def __init__(
        self,
        model_service: ModelService,
        settings: Optional[AppSettings] = None,
        monitor: Optional[PerformanceMonitor] = None,
        processor: Optional[FrameProcessor] = None,
    ) -> None:
        self.model_service = model_service
        self.settings = settings or get_settings()
        self.tracker = PerformanceTracker(window_size=30)
        self.monitor = monitor or PerformanceMonitor(window_size=30)
        self.processor = processor or FrameProcessor(
            model_service=model_service,
            monitor=self.monitor,
            settings=self.settings,
        )

    def process_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Resize 720p frame -> 256x256, run trained CNN inference, reconstruct original aspect ratio."""
        start = time.perf_counter()
        padded_256, meta = letterbox_resize(
            frame_bgr,
            target_width=self.settings.model.input_width,
            target_height=self.settings.model.input_height,
        )
        enhanced_256 = self.model_service.enhance_frame(padded_256)
        reconstructed = reconstruct_from_letterbox(enhanced_256, meta)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.tracker.record_frame(elapsed_ms)
        return reconstructed

    def get_inference_status(self) -> Dict[str, Any]:
        model_status = self.model_service.get_status()
        return {
            "inference_ready": bool(model_status["loaded"]),
            "model_status": model_status["model_status"],
            "device": model_status["device"],
            "cnn_input_resolution": {
                "width": self.settings.model.input_width,
                "height": self.settings.model.input_height,
            },
            "output_resolution": {
                "width": self.settings.camera.capture_width,
                "height": self.settings.camera.capture_height,
            },
            "performance": self.tracker.snapshot(),
            "message": (
                "Inference pipeline ready."
                if model_status["loaded"]
                else "Inference unavailable: MODEL_NOT_READY (CNN model is NOT_TRAINED)."
            ),
        }
