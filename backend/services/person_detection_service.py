"""YOLOv8n person-detection service with lazy single-load lifecycle and GPU/CPU fallback."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch

from backend.config import PROJECT_ROOT
from utils.logger import get_backend_logger

os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / "logs" / "ultralytics"))

logger = get_backend_logger()

DEFAULT_YOLO_WEIGHTS = PROJECT_ROOT / "checkpoints" / "yolov8n.pt"


@dataclass
class PersonDetection:
    """Single detected person bounding box in pixel coordinates."""

    bbox: List[int]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int = 0
    label: str = "person"
    track_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "confidence": round(float(self.confidence), 4),
            "class_id": self.class_id,
            "label": self.label,
            "track_id": self.track_id,
        }


def draw_person_boxes(
    frame_bgr: np.ndarray,
    detections: List[PersonDetection],
    face_boxes: Optional[List[Dict[str, Any]]] = None,
) -> np.ndarray:
    """Return a copy of frame_bgr with person (and optional face) bounding boxes drawn."""
    canvas = frame_bgr.copy()
    for det in detections:
        if len(det.bbox) != 4:
            continue
        x1, y1, x2, y2 = det.bbox
        color = (235, 130, 37)  # Clean blue-orange in BGR -> crisp visible box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = (
            f"Person #{det.track_id} {det.confidence:.0%}"
            if det.track_id is not None
            else f"Person {det.confidence:.0%}"
        )
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty1 = max(0, y1 - th - 10)
        cv2.rectangle(canvas, (x1, ty1), (x1 + tw + 10, ty1 + th + 8), color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 5, ty1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if face_boxes:
        for f in face_boxes:
            fb = f.get("bbox")
            if not fb or len(fb) != 4:
                continue
            fx1, fy1, fx2, fy2 = fb
            cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), (40, 190, 90), 2)
            fconf = float(f.get("confidence", 0.0))
            ftag = f"Face {fconf:.0%}"
            cv2.putText(
                canvas,
                ftag,
                (fx1, max(16, fy1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (40, 210, 100),
                1,
                cv2.LINE_AA,
            )
    return canvas


class PersonDetectionService:
    """Lazy-loading YOLOv8n detector filtered strictly to the COCO 'person' class (0)."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        confidence_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        imgsz: int = 512,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_YOLO_WEIGHTS
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)

        self._lock = threading.Lock()
        self._model: Any = None
        self._device: str = "cpu"
        self._loaded: bool = False
        self._load_count: int = 0
        self._last_error: Optional[str] = None
        self._model_size_mb: Optional[float] = None

    def ensure_loaded(self) -> bool:
        """Load YOLOv8n once into memory when needed."""
        with self._lock:
            if self._loaded and self._model is not None:
                return True
            try:
                from ultralytics import YOLO

                self.weights_path.parent.mkdir(parents=True, exist_ok=True)
                self._model = YOLO(str(self.weights_path))
                if torch.cuda.is_available():
                    free_b, _ = torch.cuda.mem_get_info()
                    self._device = "cuda" if (free_b / (1024**2)) >= 256.0 else "cpu"
                else:
                    self._device = "cpu"
                self._model.to(self._device)
                self._loaded = True
                self._load_count += 1
                self._last_error = None
                if self.weights_path.is_file():
                    self._model_size_mb = round(self.weights_path.stat().st_size / (1024**2), 2)
                logger.info(
                    "Loaded YOLOv8n person detector (%s) on %s (size=%.2f MB).",
                    self.weights_path.name,
                    self._device,
                    self._model_size_mb or 0.0,
                )
                return True
            except Exception as exc:
                self._loaded = False
                self._last_error = str(exc)
                logger.error("Failed to load YOLOv8n person detector: %s", exc)
                return False

    def configure(
        self,
        confidence_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> None:
        if confidence_threshold is not None:
            self.confidence_threshold = max(0.05, min(0.95, float(confidence_threshold)))
        if iou_threshold is not None:
            self.iou_threshold = max(0.1, min(0.95, float(iou_threshold)))

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_override: Optional[float] = None,
        iou_override: Optional[float] = None,
    ) -> tuple[List[PersonDetection], float]:
        """Run person-only detection on a BGR frame; returns (detections, inference_ms)."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            raise ValueError("Cannot run person detection on an empty frame.")

        if not self.ensure_loaded():
            raise RuntimeError(self._last_error or "Person detector is not loaded.")

        conf = float(conf_override if conf_override is not None else self.confidence_threshold)
        iou = float(iou_override if iou_override is not None else self.iou_threshold)

        h, w = frame_bgr.shape[:2]
        t0 = time.perf_counter()
        with self._lock:
            results = self._model.predict(
                source=frame_bgr,
                conf=conf,
                iou=iou,
                classes=[0],  # COCO class 0 = person only
                imgsz=self.imgsz,
                device=self._device,
                verbose=False,
            )
        infer_ms = (time.perf_counter() - t0) * 1000.0

        detections: List[PersonDetection] = []
        if results:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confs = boxes.conf.detach().cpu().numpy()
                for row, score in zip(xyxy, confs):
                    x1 = max(0, min(w - 1, int(round(float(row[0])))))
                    y1 = max(0, min(h - 1, int(round(float(row[1])))))
                    x2 = max(x1 + 1, min(w, int(round(float(row[2])))))
                    y2 = max(y1 + 1, min(h, int(round(float(row[3])))))
                    detections.append(
                        PersonDetection(
                            bbox=[x1, y1, x2, y2],
                            confidence=float(score),
                            class_id=0,
                            label="person",
                        )
                    )
        return detections, infer_ms

    def get_status(self) -> Dict[str, Any]:
        return {
            "model_name": "YOLOv8n (person)",
            "loaded": self._loaded,
            "load_count": self._load_count,
            "device": self._device,
            "weights_path": str(self.weights_path),
            "weights_exists": self.weights_path.is_file(),
            "model_size_mb": self._model_size_mb,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "last_error": self._last_error,
        }
