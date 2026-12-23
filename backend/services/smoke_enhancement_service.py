"""Modular smoke-enhancement wrapper reusing the single-load FrameProcessor."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from backend.services.frame_processor import FrameProcessor, ProcessedFramePackage


class SmokeEnhancementService:
    """Thin facade over the existing SmokeNet-Lite FrameProcessor (never reloads weights)."""

    def __init__(self, processor: FrameProcessor) -> None:
        self.processor = processor

    def process(self, frame_bgr: np.ndarray, frame_seq: int = 0) -> ProcessedFramePackage:
        return self.processor.process_bgr(frame_bgr, frame_seq=frame_seq)

    def get_status(self) -> Dict[str, Any]:
        return self.processor.model_service.get_phase6_status()
