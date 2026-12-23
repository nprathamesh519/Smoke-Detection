"""Aspect-ratio-preserving image resizing, reconstruction, and MJPEG encoding utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class ResizeMetadata:
    """Geometry metadata required to reconstruct original aspect ratio after CNN inference."""

    original_width: int
    original_height: int
    target_width: int
    target_height: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_right: int
    pad_top: int
    pad_bottom: int
    scale: float


def letterbox_resize(
    image: np.ndarray,
    target_width: int = 256,
    target_height: int = 256,
    pad_value: int = 0,
) -> Tuple[np.ndarray, ResizeMetadata]:
    """Resize an image to (target_width, target_height) without distorting aspect ratio."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")
    if target_width <= 0 or target_height <= 0:
        raise ValueError("Target dimensions must be positive integers.")

    orig_h, orig_w = image.shape[:2]
    scale = min(target_width / orig_w, target_height / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    pad_w = target_width - new_w
    pad_h = target_height - new_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    if image.ndim == 2:
        border_val = pad_value
    else:
        border_val = (pad_value,) * image.shape[2]

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=border_val,
    )

    meta = ResizeMetadata(
        original_width=orig_w,
        original_height=orig_h,
        target_width=target_width,
        target_height=target_height,
        resized_width=new_w,
        resized_height=new_h,
        pad_left=pad_left,
        pad_right=pad_right,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
        scale=scale,
    )
    return padded, meta


def reconstruct_from_letterbox(image: np.ndarray, meta: ResizeMetadata) -> np.ndarray:
    """Remove letterbox padding and restore the original frame resolution without distortion."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    y1 = meta.pad_top
    y2 = meta.target_height - meta.pad_bottom
    x1 = meta.pad_left
    x2 = meta.target_width - meta.pad_right
    cropped = image[y1:y2, x1:x2]

    if cropped.size == 0:
        raise ValueError("Cropped region is empty; invalid ResizeMetadata.")

    return cv2.resize(
        cropped,
        (meta.original_width, meta.original_height),
        interpolation=cv2.INTER_LINEAR,
    )


def frame_to_jpeg_bytes(frame: np.ndarray, quality: int = 85) -> bytes:
    """Encode a BGR NumPy image into JPEG bytes for MJPEG transport."""
    if frame is None or frame.size == 0:
        raise ValueError("Cannot encode an empty frame.")
    clamped_quality = max(10, min(100, int(quality)))
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), clamped_quality])
    if not ok:
        raise RuntimeError("Failed to encode frame to JPEG.")
    return buffer.tobytes()


def jpeg_bytes_to_frame(data: bytes) -> Optional[np.ndarray]:
    """Decode JPEG bytes into a BGR NumPy array."""
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)
