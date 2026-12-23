"""Conservative, hardware-safe face crop enhancement (no fabricated facial features)."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Any, Dict, List

import cv2
import numpy as np

from backend.services.face_detection_service import FaceDetection
from utils.image_utils import frame_to_jpeg_bytes


@dataclass
class FaceCropEnhancement:
    """Original and conservatively restored face crop pair with explicit AI label."""

    bbox: List[int]
    confidence: float
    width: int
    height: int
    enhancement_applied: bool
    label: str
    original_data_url: str
    enhanced_data_url: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "confidence": round(float(self.confidence), 4),
            "width": self.width,
            "height": self.height,
            "enhancement_applied": self.enhancement_applied,
            "label": self.label,
            "original_data_url": self.original_data_url,
            "enhanced_data_url": self.enhanced_data_url,
        }


class FaceEnhancementService:
    """Preserves original face crops and applies conservative OpenCV restoration without extra VRAM."""

    def __init__(self, min_crop_px: int = 24, max_crops_per_frame: int = 4) -> None:
        self.min_crop_px = int(min_crop_px)
        self.max_crops_per_frame = int(max_crops_per_frame)

    def _enhance_crop_bgr(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Conservative denoise + local contrast + mild sharpening (never hallucinates identity)."""
        denoised = cv2.bilateralFilter(crop_bgr, d=5, sigmaColor=28, sigmaSpace=28)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
        l_eq = clahe.apply(l_ch)
        merged = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        # Gentle unsharp mask for edge clarity without harsh artifacts
        blur = cv2.GaussianBlur(merged, (0, 0), sigmaX=1.1)
        sharpened = cv2.addWeighted(merged, 1.25, blur, -0.25, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def enhance_faces(
        self,
        frame_bgr: np.ndarray,
        faces: List[FaceDetection],
    ) -> tuple[List[FaceCropEnhancement], float]:
        """Extract and enhance up to max_crops_per_frame detected faces; returns (results, ms)."""
        if not faces:
            return [], 0.0

        h, w = frame_bgr.shape[:2]
        t0 = time.perf_counter()
        outputs: List[FaceCropEnhancement] = []

        for face in faces[: self.max_crops_per_frame]:
            x1, y1, x2, y2 = face.bbox
            fw = x2 - x1
            fh = y2 - y1
            if fw < self.min_crop_px or fh < self.min_crop_px:
                continue

            pad_x = int(fw * 0.12)
            pad_y = int(fh * 0.12)
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w, x2 + pad_x)
            cy2 = min(h, y2 + pad_y)

            orig_crop = frame_bgr[cy1:cy2, cx1:cx2]
            if orig_crop.size == 0:
                continue

            enh_crop = self._enhance_crop_bgr(orig_crop)
            orig_b64 = base64.b64encode(frame_to_jpeg_bytes(orig_crop, quality=88)).decode("ascii")
            enh_b64 = base64.b64encode(frame_to_jpeg_bytes(enh_crop, quality=90)).decode("ascii")

            outputs.append(
                FaceCropEnhancement(
                    bbox=list(face.bbox),
                    confidence=face.confidence,
                    width=int(orig_crop.shape[1]),
                    height=int(orig_crop.shape[0]),
                    enhancement_applied=True,
                    label="AI Enhanced (Reconstructed)",
                    original_data_url=f"data:image/jpeg;base64,{orig_b64}",
                    enhanced_data_url=f"data:image/jpeg;base64,{enh_b64}",
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return outputs, elapsed_ms

    def get_status(self) -> Dict[str, Any]:
        return {
            "model_name": "Conservative OpenCV Face Enhancer (CLAHE + Bilateral)",
            "loaded": True,
            "vram_required_mb": 0.0,
            "min_crop_px": self.min_crop_px,
            "max_crops_per_frame": self.max_crops_per_frame,
        }
