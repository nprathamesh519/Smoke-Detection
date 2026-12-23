"""Live video frame validation, aspect-preserving preprocessing, inference, and comparison framing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch

from backend.config import AppSettings, get_settings
from backend.services.model_service import CudaInferenceError, ModelService
from backend.services.performance_monitor import PerformanceMonitor
from utils.image_utils import (
    frame_to_jpeg_bytes,
    jpeg_bytes_to_frame,
    letterbox_resize,
    reconstruct_from_letterbox,
)
from utils.logger import get_backend_logger

logger = get_backend_logger()


@dataclass
class ProcessedFramePackage:
    """Synchronized outputs, JPEGs, and measured stage timings for a single frame."""

    frame_seq: int
    original_bgr: np.ndarray
    enhanced_bgr: Optional[np.ndarray]
    compare_bgr: np.ndarray
    original_jpeg: bytes
    enhanced_jpeg: Optional[bytes]
    compare_jpeg: bytes
    status_indicator: str
    enhancement_applied: bool
    decode_ms: Optional[float]
    preprocess_ms: Optional[float]
    inference_ms: Optional[float]
    postprocess_ms: Optional[float]
    total_latency_ms: float
    warning: Optional[str] = None


def build_status_slate_jpeg(
    title: str,
    subtitle: str,
    width: int = 640,
    height: int = 360,
    quality: int = 85,
) -> bytes:
    """Create a clean dark-slate notice frame (never fake video or fake enhancement)."""
    canvas = np.full((height, width, 3), fill_value=24, dtype=np.uint8)
    cv2.rectangle(canvas, (12, 12), (width - 12, height - 12), (180, 120, 40), 2)
    cv2.putText(canvas, title[:48], (32, height // 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle[:68], (32, height // 2 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 200, 220), 1, cv2.LINE_AA)
    return frame_to_jpeg_bytes(canvas, quality=quality)


def _overlay_label(frame: np.ndarray, text: str, color: tuple[int, int, int]) -> np.ndarray:
    """Return a copy with a small corner status label without mutating source frame."""
    out = frame.copy()
    cv2.rectangle(out, (8, 8), (min(out.shape[1] - 8, 12 + len(text) * 9), 34), (20, 20, 20), -1)
    cv2.putText(out, text, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


class FrameProcessor:
    """Conservative aspect-preserving BGR -> 256x256 RGB CNN -> original-resolution BGR processor."""

    def __init__(
        self,
        model_service: ModelService,
        monitor: Optional[PerformanceMonitor] = None,
        settings: Optional[AppSettings] = None,
    ) -> None:
        self.model_service = model_service
        self.monitor = monitor or PerformanceMonitor(window_size=30)
        self.settings = settings or get_settings()

    def validate_frame(self, frame: np.ndarray) -> np.ndarray:
        """Validate shape, dtype, channels, and size limits; returns contiguous uint8 BGR (H, W, 3)."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame is empty or None.")
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        elif frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected 3-channel BGR frame (H, W, 3), got shape {frame.shape}.")

        h, w = frame.shape[:2]
        if h < 16 or w < 16:
            raise ValueError(f"Frame dimensions too small ({w}x{h}); minimum is 16x16.")
        if w > self.settings.processing.max_input_width or h > self.settings.processing.max_input_height:
            raise ValueError(
                f"Oversized frame ({w}x{h}) exceeds max configured bounds "
                f"({self.settings.processing.max_input_width}x{self.settings.processing.max_input_height})."
            )
        if frame.dtype != np.uint8:
            if np.issubdtype(frame.dtype, np.floating):
                scale = 255.0 if float(np.nanmax(frame)) <= 1.0 else 1.0
                frame = np.clip(np.nan_to_num(frame, nan=0.0, posinf=1.0, neginf=0.0) * scale, 0.0, 255.0).astype(np.uint8)
            else:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(frame)

    def decode_frame_bytes(self, raw_bytes: bytes) -> tuple[np.ndarray, float]:
        """Validate and decode compressed image bytes into BGR uint8 with decode timing."""
        if not raw_bytes:
            raise ValueError("Empty frame payload.")
        if len(raw_bytes) > self.settings.processing.max_frame_bytes:
            raise ValueError(
                f"Encoded frame size ({len(raw_bytes)} bytes) exceeds max limit "
                f"({self.settings.processing.max_frame_bytes} bytes)."
            )
        t0 = time.perf_counter()
        decoded = jpeg_bytes_to_frame(raw_bytes)
        if decoded is None:
            raise ValueError("Corrupted or unsupported image bytes: imdecode failed.")
        validated = self.validate_frame(decoded)
        decode_ms = (time.perf_counter() - t0) * 1000.0
        return validated, decode_ms

    @staticmethod
    def compose_comparison(
        original_bgr: np.ndarray,
        enhanced_bgr: Optional[np.ndarray],
        status_indicator: str,
    ) -> np.ndarray:
        """Build synchronized side-by-side [Original | Enhanced or Notice] BGR canvas."""
        left = _overlay_label(original_bgr, "ORIGINAL", (235, 235, 235))
        if enhanced_bgr is not None:
            right = _overlay_label(enhanced_bgr, f"ENHANCED ({status_indicator})", (120, 240, 140))
        else:
            h, w = original_bgr.shape[:2]
            right = np.full((h, w, 3), fill_value=26, dtype=np.uint8)
            cv2.putText(
                right,
                status_indicator,
                (max(16, w // 2 - 140), max(32, h // 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (90, 190, 255),
                2,
                cv2.LINE_AA,
            )
        return np.hstack([left, right])

    def process_frame_bytes(self, raw_bytes: bytes, frame_seq: int = 0) -> ProcessedFramePackage:
        """Decode image bytes and execute the full live pipeline."""
        frame_bgr, decode_ms = self.decode_frame_bytes(raw_bytes)
        return self.process_bgr(frame_bgr, decode_ms=decode_ms, frame_seq=frame_seq)

    def process_bgr(
        self,
        frame_bgr: np.ndarray,
        decode_ms: Optional[float] = None,
        frame_seq: int = 0,
        encode_outputs: bool = True,
    ) -> ProcessedFramePackage:
        """Run Validate -> Letterbox 256x256 -> RGB -> CNN FP32 -> Reconstruct -> Optional Compare."""
        t_total_start = time.perf_counter()
        validated = self.validate_frame(frame_bgr)
        orig_jpeg = (
            frame_to_jpeg_bytes(validated, quality=self.settings.processing.jpeg_quality)
            if encode_outputs
            else b""
        )

        model_stat = self.model_service.get_phase6_status()
        enhancement_enabled = self.model_service.enhancement_enabled
        model_loaded = bool(model_stat["loaded"])

        if not enhancement_enabled:
            total_ms = (time.perf_counter() - t_total_start) * 1000.0 + (decode_ms or 0.0)
            compare_bgr = self.compose_comparison(validated, None, "ENHANCEMENT DISABLED")
            compare_jpeg = frame_to_jpeg_bytes(compare_bgr, quality=self.settings.processing.jpeg_quality)
            self.monitor.record_processed(
                decode_ms=decode_ms,
                preprocess_ms=None,
                inference_ms=None,
                postprocess_ms=None,
                total_latency_ms=total_ms,
                enhancement_applied=False,
            )
            return ProcessedFramePackage(
                frame_seq=frame_seq,
                original_bgr=validated,
                enhanced_bgr=None,
                compare_bgr=compare_bgr,
                original_jpeg=orig_jpeg,
                enhanced_jpeg=None,
                compare_jpeg=compare_jpeg,
                status_indicator="ENHANCEMENT DISABLED",
                enhancement_applied=False,
                decode_ms=decode_ms,
                preprocess_ms=None,
                inference_ms=None,
                postprocess_ms=None,
                total_latency_ms=round(total_ms, 3),
                warning="Enhancement is disabled by configuration.",
            )

        if not model_loaded:
            total_ms = (time.perf_counter() - t_total_start) * 1000.0 + (decode_ms or 0.0)
            compare_bgr = self.compose_comparison(validated, None, "MODEL NOT READY")
            compare_jpeg = frame_to_jpeg_bytes(compare_bgr, quality=self.settings.processing.jpeg_quality)
            self.monitor.record_processed(
                decode_ms=decode_ms,
                preprocess_ms=None,
                inference_ms=None,
                postprocess_ms=None,
                total_latency_ms=total_ms,
                enhancement_applied=False,
            )
            return ProcessedFramePackage(
                frame_seq=frame_seq,
                original_bgr=validated,
                enhanced_bgr=None,
                compare_bgr=compare_bgr,
                original_jpeg=orig_jpeg,
                enhanced_jpeg=None,
                compare_jpeg=compare_jpeg,
                status_indicator="MODEL NOT READY",
                enhancement_applied=False,
                decode_ms=decode_ms,
                preprocess_ms=None,
                inference_ms=None,
                postprocess_ms=None,
                total_latency_ms=round(total_ms, 3),
                warning=model_stat.get("message", "MODEL_NOT_READY"),
            )

        tensor = None
        out_hwc = None
        try:
            t_pre = time.perf_counter()
            padded_256, meta = letterbox_resize(
                validated,
                target_width=self.settings.model.input_width,
                target_height=self.settings.model.input_height,
            )
            rgb = cv2.cvtColor(padded_256, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            preprocess_ms = (time.perf_counter() - t_pre) * 1000.0

            out_hwc, inference_ms = self.model_service.infer_rgb_tensor(tensor)

            t_post = time.perf_counter()
            out_uint8_rgb = (out_hwc.numpy() * 255.0).round().astype(np.uint8)
            out_uint8_bgr = cv2.cvtColor(out_uint8_rgb, cv2.COLOR_RGB2BGR)
            enhanced_bgr = reconstruct_from_letterbox(out_uint8_bgr, meta)
            if enhanced_bgr.shape[:2] != validated.shape[:2]:
                enhanced_bgr = cv2.resize(
                    enhanced_bgr,
                    (validated.shape[1], validated.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            # Restore crisp high-frequency edge detail lost during 256x256 downsampling (improves clarity & YOLO/YuNet accuracy)
            if validated.shape[0] > self.settings.model.input_height or validated.shape[1] > self.settings.model.input_width:
                blurred = cv2.GaussianBlur(validated, (0, 0), sigmaX=1.2)
                detail = cv2.addWeighted(validated, 1.0, blurred, -1.0, 128)
                # Blend 35% signed high-frequency residual centered at 128
                enhanced_f = enhanced_bgr.astype(np.float32) + 0.35 * (detail.astype(np.float32) - 128.0)
                enhanced_bgr = np.clip(enhanced_f, 0.0, 255.0).astype(np.uint8)

            if encode_outputs:
                enh_jpeg = frame_to_jpeg_bytes(enhanced_bgr, quality=self.settings.processing.jpeg_quality)
                compare_bgr = self.compose_comparison(validated, enhanced_bgr, "MODEL READY")
                compare_jpeg = frame_to_jpeg_bytes(compare_bgr, quality=self.settings.processing.jpeg_quality)
            else:
                enh_jpeg = b""
                compare_bgr = enhanced_bgr
                compare_jpeg = b""
            postprocess_ms = (time.perf_counter() - t_post) * 1000.0

            total_ms = (decode_ms or 0.0) + (time.perf_counter() - t_total_start) * 1000.0
            self.monitor.record_processed(
                decode_ms=decode_ms,
                preprocess_ms=preprocess_ms,
                inference_ms=inference_ms,
                postprocess_ms=postprocess_ms,
                total_latency_ms=total_ms,
                enhancement_applied=True,
            )
            return ProcessedFramePackage(
                frame_seq=frame_seq,
                original_bgr=validated,
                enhanced_bgr=enhanced_bgr,
                compare_bgr=compare_bgr,
                original_jpeg=orig_jpeg,
                enhanced_jpeg=enh_jpeg,
                compare_jpeg=compare_jpeg,
                status_indicator="MODEL READY",
                enhancement_applied=True,
                decode_ms=round(decode_ms, 3) if decode_ms is not None else None,
                preprocess_ms=round(preprocess_ms, 3),
                inference_ms=round(inference_ms, 3),
                postprocess_ms=round(postprocess_ms, 3),
                total_latency_ms=round(total_ms, 3),
            )
        except CudaInferenceError as exc:
            self.monitor.record_error()
            total_ms = (decode_ms or 0.0) + (time.perf_counter() - t_total_start) * 1000.0
            compare_bgr = self.compose_comparison(validated, None, "GPU ERROR")
            compare_jpeg = frame_to_jpeg_bytes(compare_bgr, quality=self.settings.processing.jpeg_quality)
            return ProcessedFramePackage(
                frame_seq=frame_seq,
                original_bgr=validated,
                enhanced_bgr=None,
                compare_bgr=compare_bgr,
                original_jpeg=orig_jpeg,
                enhanced_jpeg=None,
                compare_jpeg=compare_jpeg,
                status_indicator="GPU ERROR",
                enhancement_applied=False,
                decode_ms=decode_ms,
                preprocess_ms=None,
                inference_ms=None,
                postprocess_ms=None,
                total_latency_ms=round(total_ms, 3),
                warning=str(exc),
            )
        finally:
            del tensor, out_hwc
