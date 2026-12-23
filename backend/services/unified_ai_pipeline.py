"""Unified modular AI pipeline coordinating SmokeNet-Lite, YOLOv8n, tracking, faces, and alerts."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from backend.services.alert_service import AlertService
from backend.services.face_detection_service import FaceDetection, FaceDetectionService
from backend.services.face_enhancement_service import FaceCropEnhancement, FaceEnhancementService
from backend.services.person_detection_service import (
    PersonDetection,
    PersonDetectionService,
    draw_person_boxes,
)
from backend.services.person_tracking_service import PersonTrackingService
from backend.services.smoke_enhancement_service import SmokeEnhancementService
from utils.logger import get_backend_logger

logger = get_backend_logger()

OPERATING_MODES = {
    "mode_1": {
        "label": "Mode 1 — Basic Visibility",
        "smoke_enhancement": True,
        "person_detection": False,
        "person_tracking": False,
        "face_detection": False,
        "face_enhancement": False,
        "alerts": False,
    },
    "mode_2": {
        "label": "Mode 2 — Human Detection",
        "smoke_enhancement": True,
        "person_detection": True,
        "person_tracking": True,
        "face_detection": False,
        "face_enhancement": False,
        "alerts": True,
    },
    "mode_3": {
        "label": "Mode 3 — Complete AI Analysis",
        "smoke_enhancement": True,
        "person_detection": True,
        "person_tracking": True,
        "face_detection": True,
        "face_enhancement": True,
        "alerts": True,
    },
}


class UnifiedAIPipeline:
    """Sequential GPU-safe coordinator with lazy model loading and live mode/feature toggles."""

    def __init__(
        self,
        smoke_service: SmokeEnhancementService,
        person_detector: Optional[PersonDetectionService] = None,
        person_tracker: Optional[PersonTrackingService] = None,
        face_detector: Optional[FaceDetectionService] = None,
        face_enhancer: Optional[FaceEnhancementService] = None,
        alert_service: Optional[AlertService] = None,
    ) -> None:
        self.smoke_service = smoke_service
        self.person_detector = person_detector or PersonDetectionService()
        self.person_tracker = person_tracker or PersonTrackingService()
        self.face_detector = face_detector or FaceDetectionService()
        self.face_enhancer = face_enhancer or FaceEnhancementService()
        self.alert_service = alert_service or AlertService()

        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()

        # Default to Mode 2 (Smoke + Person Detection + Tracking + Alerts) for balanced GTX 1650 speed
        self.operating_mode: str = "mode_2"
        self.smoke_enhancement_enabled: bool = True
        self.person_detection_enabled: bool = True
        self.person_tracking_enabled: bool = True
        self.face_detection_enabled: bool = False
        self.face_enhancement_enabled: bool = False
        self.detection_source: str = "enhanced"  # enhanced | original

        self._latest_analysis: Optional[Dict[str, Any]] = None
        self._latest_face_crops: List[Dict[str, Any]] = []

    def apply_mode(self, mode_id: str) -> Dict[str, Any]:
        norm = mode_id.strip().lower()
        if norm not in OPERATING_MODES:
            raise ValueError(f"Unknown operating mode '{mode_id}'. Choose mode_1, mode_2, or mode_3.")
        cfg = OPERATING_MODES[norm]
        with self._lock:
            self.operating_mode = norm
            self.smoke_enhancement_enabled = cfg["smoke_enhancement"]
            self.person_detection_enabled = cfg["person_detection"]
            self.person_tracking_enabled = cfg["person_tracking"]
            self.face_detection_enabled = cfg["face_detection"]
            self.face_enhancement_enabled = cfg["face_enhancement"]
            self.alert_service.set_enabled(cfg["alerts"])
            self.smoke_service.processor.model_service.set_enhancement_enabled(cfg["smoke_enhancement"])
        return self.get_config()

    def update_config(
        self,
        *,
        operating_mode: Optional[str] = None,
        smoke_enhancement_enabled: Optional[bool] = None,
        person_detection_enabled: Optional[bool] = None,
        person_tracking_enabled: Optional[bool] = None,
        face_detection_enabled: Optional[bool] = None,
        face_enhancement_enabled: Optional[bool] = None,
        alerts_enabled: Optional[bool] = None,
        confidence_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        detection_source: Optional[str] = None,
    ) -> Dict[str, Any]:
        if operating_mode is not None:
            self.apply_mode(operating_mode)
        with self._lock:
            if smoke_enhancement_enabled is not None:
                self.smoke_enhancement_enabled = bool(smoke_enhancement_enabled)
                self.smoke_service.processor.model_service.set_enhancement_enabled(
                    self.smoke_enhancement_enabled
                )
            if person_detection_enabled is not None:
                self.person_detection_enabled = bool(person_detection_enabled)
            if person_tracking_enabled is not None:
                self.person_tracking_enabled = bool(person_tracking_enabled)
            if face_detection_enabled is not None:
                self.face_detection_enabled = bool(face_detection_enabled)
            if face_enhancement_enabled is not None:
                self.face_enhancement_enabled = bool(face_enhancement_enabled)
                if self.face_enhancement_enabled and not self.face_detection_enabled:
                    self.face_detection_enabled = True
            if alerts_enabled is not None:
                self.alert_service.set_enabled(bool(alerts_enabled))
            if confidence_threshold is not None or iou_threshold is not None:
                self.person_detector.configure(
                    confidence_threshold=confidence_threshold,
                    iou_threshold=iou_threshold,
                )
            if detection_source is not None and detection_source in ("enhanced", "original"):
                self.detection_source = detection_source
        return self.get_config()

    def reset_session(self) -> None:
        self.person_tracker.reset()
        self.alert_service.reset_session()
        with self._lock:
            self._latest_analysis = None
            self._latest_face_crops = []
            self._cached_face_crop_objs = []

    def analyze_frame(
        self,
        original_bgr: np.ndarray,
        enhanced_bgr: Optional[np.ndarray],
        frame_seq: int = 0,
        smoke_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run enabled detection, tracking, face, and alert modules sequentially on one frame."""
        t_start = time.perf_counter()

        with self._lock:
            p_enabled = self.person_detection_enabled
            t_enabled = self.person_tracking_enabled
            f_det_enabled = self.face_detection_enabled
            f_enh_enabled = self.face_enhancement_enabled
            det_src = self.detection_source

        target_bgr = (
            enhanced_bgr
            if (det_src == "enhanced" and enhanced_bgr is not None)
            else original_bgr
        )

        person_dets: List[PersonDetection] = []
        person_ms: Optional[float] = None
        face_dets: List[FaceDetection] = []
        face_det_ms: Optional[float] = None
        face_crops: List[FaceCropEnhancement] = []
        face_enh_ms: Optional[float] = None
        errors: List[str] = []

        with self._gpu_lock:
            if p_enabled:
                try:
                    person_dets, person_ms = self.person_detector.detect(target_bgr)
                except Exception as exc:
                    errors.append(f"Person detection error: {exc}")
                    logger.warning("Person detection skipped on seq=%d: %s", frame_seq, exc)

            if p_enabled and t_enabled:
                person_dets, track_summary = self.person_tracker.update(person_dets)
            else:
                track_summary = self.person_tracker.get_summary()
                if not p_enabled:
                    track_summary["current_visible_people"] = 0

            if f_det_enabled:
                try:
                    if p_enabled and person_dets:
                        # ROI-focused face detection: upper ~60% of each person box (+10% pad)
                        h_img, w_img = target_bgr.shape[:2]
                        roi_faces = []
                        t_fd0 = time.perf_counter()
                        for p in person_dets:
                            px1, py1, px2, py2 = p.bbox
                            pw = max(1, px2 - px1)
                            ph = max(1, py2 - py1)
                            pad_x = int(pw * 0.10)
                            pad_y = int(ph * 0.10)
                            rx1 = max(0, px1 - pad_x)
                            ry1 = max(0, py1 - pad_y)
                            rx2 = min(w_img, px2 + pad_x)
                            ry2 = min(h_img, py1 + int(ph * 0.60) + pad_y)
                            if rx2 - rx1 < 24 or ry2 - ry1 < 24:
                                continue
                            roi = target_bgr[ry1:ry2, rx1:rx2]
                            rw, rh = rx2 - rx1, ry2 - ry1
                            scale = 320.0 / max(rw, rh)
                            nw = max(1, int(round(rw * scale)))
                            nh = max(1, int(round(rh * scale)))
                            roi_resized = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_LINEAR)
                            canvas = np.zeros((320, 320, 3), dtype=np.uint8)
                            canvas[:nh, :nw] = roi_resized
                            sub_faces, _ = self.face_detector.detect(canvas)
                            for fd in sub_faces:
                                fx1, fy1, fx2, fy2 = fd.bbox
                                ox1 = rx1 + max(0, min(rw - 1, int(round(fx1 / scale))))
                                oy1 = ry1 + max(0, min(rh - 1, int(round(fy1 / scale))))
                                ox2 = rx1 + max(1, min(rw, int(round(fx2 / scale))))
                                oy2 = ry1 + max(1, min(rh, int(round(fy2 / scale))))
                                if ox2 > ox1 and oy2 > oy1:
                                    fd.bbox = [ox1, oy1, ox2, oy2]
                                    roi_faces.append(fd)
                        face_dets = roi_faces
                        face_det_ms = (time.perf_counter() - t_fd0) * 1000.0
                    elif not p_enabled:
                        face_dets, face_det_ms = self.face_detector.detect(target_bgr)
                except Exception as exc:
                    errors.append(f"Face detection error: {exc}")
                    logger.warning("Face detection skipped on seq=%d: %s", frame_seq, exc)

            if f_enh_enabled and face_dets:
                try:
                    cached_crops = getattr(self, "_cached_face_crop_objs", [])
                    run_enh = (
                        frame_seq == 0
                        or (frame_seq % 2 == 1)
                        or not cached_crops
                        or len(cached_crops) != len(face_dets)
                    )
                    if run_enh:
                        face_crops, face_enh_ms = self.face_enhancer.enhance_faces(target_bgr, face_dets)
                        self._cached_face_crop_objs = list(face_crops)
                    else:
                        face_crops = list(cached_crops)
                        face_enh_ms = 0.0
                except Exception as exc:
                    errors.append(f"Face enhancement error: {exc}")

        visible_count = (
            track_summary["current_visible_people"] if t_enabled else len(person_dets)
        )
        alert_event = self.alert_service.evaluate(person_dets, visible_count)

        face_dicts = [f.to_dict() for f in face_dets]
        annotated_bgr = (
            draw_person_boxes(target_bgr, person_dets, face_dicts)
            if (person_dets or face_dicts)
            else target_bgr
        )

        total_ai_ms = (time.perf_counter() - t_start) * 1000.0 + (smoke_ms or 0.0)
        analysis = {
            "frame_id": frame_seq,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "operating_mode": self.operating_mode,
            "detection_source": det_src,
            "enhancement_enabled": self.smoke_enhancement_enabled,
            "person_detections": [d.to_dict() for d in person_dets],
            "current_people_count": visible_count,
            "tracking": track_summary,
            "face_detections": face_dicts,
            "face_count": len(face_dicts),
            "face_enhancement_enabled": f_enh_enabled,
            "face_crops_count": len(face_crops),
            "alert_triggered": alert_event.to_dict() if alert_event else None,
            "latencies_ms": {
                "smoke_enhancement_ms": round(smoke_ms, 2) if smoke_ms is not None else None,
                "person_detection_ms": round(person_ms, 2) if person_ms is not None else None,
                "face_detection_ms": round(face_det_ms, 2) if face_det_ms is not None else None,
                "face_enhancement_ms": round(face_enh_ms, 2) if face_enh_ms is not None else None,
                "total_pipeline_ms": round(total_ai_ms, 2),
            },
            "errors": errors,
        }

        crop_dicts = [c.to_dict() for c in face_crops]
        with self._lock:
            self._latest_analysis = analysis
            if crop_dicts or not f_enh_enabled:
                self._latest_face_crops = crop_dicts

        return {
            "annotated_bgr": annotated_bgr,
            "analysis": analysis,
            "face_crops": crop_dicts,
        }

    def get_latest_analysis(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._latest_analysis) if self._latest_analysis else {
                "frame_id": 0,
                "timestamp": None,
                "operating_mode": self.operating_mode,
                "person_detections": [],
                "current_people_count": 0,
                "tracking": self.person_tracker.get_summary(),
                "face_detections": [],
                "face_count": 0,
                "face_enhancement_enabled": self.face_enhancement_enabled,
                "face_crops_count": 0,
                "alert_triggered": None,
                "latencies_ms": {},
                "errors": [],
            }

    def get_latest_face_crops(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._latest_face_crops)

    def get_config(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "operating_mode": self.operating_mode,
                "available_modes": {k: v["label"] for k, v in OPERATING_MODES.items()},
                "smoke_enhancement_enabled": self.smoke_enhancement_enabled,
                "person_detection_enabled": self.person_detection_enabled,
                "person_tracking_enabled": self.person_tracking_enabled,
                "face_detection_enabled": self.face_detection_enabled,
                "face_enhancement_enabled": self.face_enhancement_enabled,
                "alerts_enabled": self.alert_service.enabled,
                "detection_source": self.detection_source,
                "person_detector": self.person_detector.get_status(),
                "face_detector": self.face_detector.get_status(),
                "face_enhancer": self.face_enhancer.get_status(),
                "alert_service": self.alert_service.get_status(),
            }
