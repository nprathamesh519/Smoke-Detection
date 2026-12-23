"""Lightweight privacy-preserving face detection (OpenCV YuNet with Haar Cascade fallback)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from backend.config import PROJECT_ROOT
from utils.logger import get_backend_logger

logger = get_backend_logger()

YUNET_ONNX_PATH = PROJECT_ROOT / "checkpoints" / "face_detection_yunet_2023mar.onnx"


@dataclass
class FaceDetection:
    """Detected face region in pixel coordinates (detection only, never identification)."""

    bbox: List[int]  # [x1, y1, x2, y2]
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "confidence": round(float(self.confidence), 4),
        }


class FaceDetectionService:
    """Detects visible faces cleanly without face recognition or identity matching."""

    def __init__(
        self,
        yunet_path: Optional[Path] = None,
        confidence_threshold: float = 0.5,
    ) -> None:
        self.yunet_path = Path(yunet_path) if yunet_path else YUNET_ONNX_PATH
        self.confidence_threshold = float(confidence_threshold)

        self._lock = threading.Lock()
        self._backend_name: str = "uninitialized"
        self._yunet: Any = None
        self._haar: Any = None
        self._yunet_size: tuple[int, int] = (0, 0)
        self._loaded: bool = False
        self._last_error: Optional[str] = None

    def ensure_loaded(self) -> bool:
        with self._lock:
            if self._loaded:
                return True
            try:
                if self.yunet_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
                    self._yunet = cv2.FaceDetectorYN.create(
                        str(self.yunet_path),
                        "",
                        (320, 320),
                        score_threshold=self.confidence_threshold,
                        nms_threshold=0.3,
                        top_k=50,
                    )
                    self._yunet_size = (320, 320)
                    self._backend_name = "OpenCV YuNet"
                    self._loaded = True
                    self._last_error = None
                    logger.info("Loaded OpenCV YuNet face detector (%s).", self.yunet_path.name)
                    return True

                haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
                cascade = cv2.CascadeClassifier(str(haar_path))
                if cascade.empty():
                    raise RuntimeError("OpenCV Haar Cascade face XML failed to load.")
                self._haar = cascade
                self._backend_name = "OpenCV Haar Cascade"
                self._loaded = True
                self._last_error = None
                logger.info("Loaded OpenCV Haar Cascade face detector fallback.")
                return True
            except Exception as exc:
                self._loaded = False
                self._last_error = str(exc)
                logger.error("Failed to initialize face detector: %s", exc)
                return False

    def detect(self, frame_bgr: np.ndarray) -> tuple[List[FaceDetection], float]:
        """Detect faces in a BGR frame; returns (face_detections, inference_ms)."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            raise ValueError("Cannot run face detection on an empty frame.")

        if not self.ensure_loaded():
            raise RuntimeError(self._last_error or "Face detector unavailable.")

        h, w = frame_bgr.shape[:2]
        t0 = time.perf_counter()
        faces_out: List[FaceDetection] = []

        with self._lock:
            if self._yunet is not None:
                if self._yunet_size != (w, h):
                    self._yunet.setInputSize((w, h))
                    self._yunet_size = (w, h)
                _, raw = self._yunet.detect(frame_bgr)
                if raw is not None:
                    for row in raw:
                        score = float(row[-1])
                        if score < self.confidence_threshold:
                            continue
                        x1 = max(0, min(w - 1, int(round(float(row[0])))))
                        y1 = max(0, min(h - 1, int(round(float(row[1])))))
                        bw = max(1, int(round(float(row[2]))))
                        bh = max(1, int(round(float(row[3]))))
                        x2 = min(w, x1 + bw)
                        y2 = min(h, y1 + bh)
                        faces_out.append(FaceDetection(bbox=[x1, y1, x2, y2], confidence=score))
            elif self._haar is not None:
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                gray = cv2.equalizeHist(gray)
                rects, reject_levels, level_weights = self._haar.detectMultiScale3(
                    gray,
                    scaleFactor=1.15,
                    minNeighbors=5,
                    minSize=(28, 28),
                    outputRejectLevels=True,
                )
                if len(rects) > 0:
                    for (x, y, bw, bh), weight in zip(rects, level_weights):
                        # Map Haar level weight conservatively into [0.5, 0.99]
                        conf = float(min(0.99, max(0.5, 0.5 + float(weight) * 0.08)))
                        x1 = max(0, int(x))
                        y1 = max(0, int(y))
                        x2 = min(w, x1 + int(bw))
                        y2 = min(h, y1 + int(bh))
                        faces_out.append(FaceDetection(bbox=[x1, y1, x2, y2], confidence=conf))

        infer_ms = (time.perf_counter() - t0) * 1000.0
        return faces_out, infer_ms

    def get_status(self) -> Dict[str, Any]:
        return {
            "model_name": self._backend_name,
            "loaded": self._loaded,
            "confidence_threshold": self.confidence_threshold,
            "last_error": self._last_error,
        }
