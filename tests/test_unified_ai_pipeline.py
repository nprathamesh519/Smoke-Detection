"""Automated tests for YOLOv8n person detection, tracking, face detection/enhancement, alerts, and pipeline APIs."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.main import create_app
from backend.services.alert_service import AlertService
from backend.services.face_detection_service import FaceDetection, FaceDetectionService
from backend.services.face_enhancement_service import FaceEnhancementService
from backend.services.person_detection_service import PersonDetection, PersonDetectionService, draw_person_boxes
from backend.services.person_tracking_service import PersonTrackingService
from utils.image_utils import frame_to_jpeg_bytes


def test_person_detector_loads_once_and_rejects_empty_frame() -> None:
    detector = PersonDetectionService(confidence_threshold=0.35, iou_threshold=0.45)
    assert detector.ensure_loaded() is True
    assert detector.get_status()["load_count"] == 1
    assert detector.ensure_loaded() is True
    assert detector.get_status()["load_count"] == 1

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    dets, infer_ms = detector.detect(blank)
    assert dets == []
    assert infer_ms > 0.0

    # Drawing helper preserves input frame untouched
    drawn = draw_person_boxes(blank, [PersonDetection(bbox=[10, 20, 100, 200], confidence=0.88, track_id=1)])
    assert drawn.shape == blank.shape
    assert int(blank.sum()) == 0
    assert int(drawn.sum()) > 0


def test_person_tracker_maintains_ids_and_separates_counts() -> None:
    tracker = PersonTrackingService(high_conf_thresh=0.45, iou_threshold=0.25, max_age_frames=3)

    d1 = [PersonDetection(bbox=[50, 50, 150, 250], confidence=0.82)]
    t1, s1 = tracker.update(d1)
    assert len(t1) == 1
    tid = t1[0].track_id
    assert tid == 1
    assert s1["current_visible_people"] == 1
    assert s1["unique_tracked_people"] == 1
    assert s1["total_detection_events"] == 1

    # Shifted slightly -> keeps same ID #1
    d2 = [PersonDetection(bbox=[58, 54, 158, 254], confidence=0.79)]
    t2, s2 = tracker.update(d2)
    assert t2[0].track_id == tid
    assert s2["current_visible_people"] == 1
    assert s2["unique_tracked_people"] == 1
    assert s2["total_detection_events"] == 2

    # Temporary missed frame -> visible is 0, unique still 1
    t3, s3 = tracker.update([])
    assert t3 == []
    assert s3["current_visible_people"] == 0
    assert s3["unique_tracked_people"] == 1

    # Re-appears within max_age_frames -> keeps ID #1
    t4, s4 = tracker.update([PersonDetection(bbox=[60, 55, 160, 255], confidence=0.75)])
    assert t4[0].track_id == tid
    assert s4["unique_tracked_people"] == 1

    tracker.reset()
    s_reset = tracker.get_summary()
    assert s_reset["current_visible_people"] == 0
    assert s_reset["unique_tracked_people"] == 0
    assert s_reset["total_detection_events"] == 0


def test_face_detection_and_conservative_enhancement() -> None:
    face_det = FaceDetectionService()
    assert face_det.ensure_loaded() is True
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    faces, ms = face_det.detect(blank)
    assert faces == []
    assert ms >= 0.0

    enh = FaceEnhancementService()
    sample = np.full((240, 320, 3), 110, dtype=np.uint8)
    sample[60:140, 100:180] = 160
    crops, enh_ms = enh.enhance_faces(sample, [FaceDetection(bbox=[100, 60, 180, 140], confidence=0.91)])
    assert len(crops) == 1
    assert crops[0].label == "AI Enhanced (Reconstructed)"
    assert crops[0].original_data_url.startswith("data:image/jpeg;base64,")
    assert crops[0].enhanced_data_url.startswith("data:image/jpeg;base64,")
    assert enh_ms >= 0.0


def test_alert_service_deduplicates_continuous_tracks() -> None:
    alerts = AlertService(cooldown_seconds=30.0)
    assert alerts.evaluate([], 0) is None

    ev1 = alerts.evaluate([PersonDetection(bbox=[10, 10, 60, 120], confidence=0.81, track_id=1)], 1)
    assert ev1 is not None
    assert ev1.track_ids == [1]

    # Same track inside cooldown -> suppressed
    ev2 = alerts.evaluate([PersonDetection(bbox=[12, 10, 62, 120], confidence=0.84, track_id=1)], 1)
    assert ev2 is None

    # New track enters -> triggers alert
    ev3 = alerts.evaluate(
        [
            PersonDetection(bbox=[12, 10, 62, 120], confidence=0.84, track_id=1),
            PersonDetection(bbox=[120, 10, 180, 140], confidence=0.77, track_id=2),
        ],
        2,
    )
    assert ev3 is not None
    assert ev3.visible_people_count == 2


def test_unified_pipeline_endpoints_and_modes(monkeypatch) -> None:
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SMOKE_LAN_MODE", raising=False)
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        st = client.get("/api/detection/status")
        assert st.status_code == 200
        assert st.json()["config"]["operating_mode"] == "mode_2"

        m3 = client.post("/api/detection/config", json={"operating_mode": "mode_3", "confidence_threshold": 0.4})
        assert m3.status_code == 200
        cfg = m3.json()["config"]
        assert cfg["operating_mode"] == "mode_3"
        assert cfg["face_detection_enabled"] is True
        assert cfg["face_enhancement_enabled"] is True
        assert abs(cfg["person_detector"]["confidence_threshold"] - 0.4) < 1e-6

        # Analyze a real JPEG frame via /api/detection/analyze-image
        img = np.full((256, 256, 3), 128, dtype=np.uint8)
        jpg = frame_to_jpeg_bytes(img, quality=85)
        ana = client.post(
            "/api/detection/analyze-image",
            files={"file": ("test.jpg", jpg, "image/jpeg")},
        )
        assert ana.status_code == 200
        body = ana.json()
        assert body["original_data_url"].startswith("data:image/jpeg;base64,")
        assert body["annotated_data_url"].startswith("data:image/jpeg;base64,")
        assert "latencies_ms" in body["analysis"]

        # SmokeNet-Lite load_count remains 1
        ms = client.get("/api/model/status")
        assert ms.status_code == 200
        assert ms.json()["load_count"] == 1

        # Tracking reset & alerts list
        assert client.post("/api/tracking/reset").status_code == 200
        assert client.get("/api/alerts").status_code == 200
        assert client.get("/api/faces/latest").status_code == 200
