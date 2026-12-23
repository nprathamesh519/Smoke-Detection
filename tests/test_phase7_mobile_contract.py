"""Phase 7 Android integration contract & project structure verification against live FastAPI backend."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.main import create_app
from utils.image_utils import frame_to_jpeg_bytes


def test_android_project_files_and_minimal_manifest_permissions() -> None:
    root = Path(__file__).resolve().parent.parent / "mobile" / "android"
    required = [
        "settings.gradle.kts",
        "build.gradle.kts",
        "gradle.properties",
        "gradle/wrapper/gradle-wrapper.properties",
        "app/build.gradle.kts",
        "app/src/main/AndroidManifest.xml",
        "app/src/main/res/xml/network_security_config.xml",
        "app/src/debug/res/xml/network_security_config.xml",
        "app/src/main/java/com/smokesystem/mobile/MainActivity.kt",
        "app/src/main/java/com/smokesystem/mobile/model/SmokeModels.kt",
        "app/src/main/java/com/smokesystem/mobile/camera/CameraManager.kt",
        "app/src/main/java/com/smokesystem/mobile/camera/FrameConverter.kt",
        "app/src/main/java/com/smokesystem/mobile/network/ApiClient.kt",
        "app/src/main/java/com/smokesystem/mobile/network/ApiService.kt",
        "app/src/main/java/com/smokesystem/mobile/network/MjpegParser.kt",
        "app/src/main/java/com/smokesystem/mobile/network/MjpegClient.kt",
        "app/src/main/java/com/smokesystem/mobile/network/ConnectionManager.kt",
        "app/src/main/java/com/smokesystem/mobile/repository/SmokeRepository.kt",
        "app/src/main/java/com/smokesystem/mobile/viewmodel/SmokeViewModel.kt",
        "app/src/main/java/com/smokesystem/mobile/ui/home/HomeScreen.kt",
        "app/src/main/java/com/smokesystem/mobile/ui/camera/LiveCameraScreen.kt",
        "app/src/main/java/com/smokesystem/mobile/ui/results/AiResultsScreen.kt",
        "app/src/main/java/com/smokesystem/mobile/ui/settings/SettingsScreen.kt",
        "app/src/test/java/com/smokesystem/mobile/NetworkValidatorTest.kt",
        "app/src/test/java/com/smokesystem/mobile/BoundedFrameQueueTest.kt",
        "app/src/test/java/com/smokesystem/mobile/MjpegParserTest.kt",
        "app/src/test/java/com/smokesystem/mobile/ApiAndAuthTest.kt",
        "app/src/test/java/com/smokesystem/mobile/RepositorySessionTest.kt",
    ]
    for rel in required:
        assert (root / rel).is_file(), f"Missing Android file: {rel}"

    manifest = (root / "app/src/main/AndroidManifest.xml").read_text(encoding="utf-8")
    assert "android.permission.CAMERA" in manifest
    assert "android.permission.INTERNET" in manifest
    assert "RECORD_AUDIO" not in manifest
    assert "ACCESS_FINE_LOCATION" not in manifest
    assert "READ_CONTACTS" not in manifest
    assert "WRITE_EXTERNAL_STORAGE" not in manifest


def test_exact_android_workflow_against_phase6_backend_without_supabase_upload(monkeypatch) -> None:
    token = "android_lan_test_token_42"
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.setenv("SMOKE_LAN_MODE", "true")
    monkeypatch.setenv("SMOKE_API_TOKEN", token)
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        with patch.object(app.state.storage_service, "upload_file", side_effect=AssertionError("Supabase upload forbidden")) if hasattr(app.state.storage_service, "upload_file") else patch("backend.services.storage_service.SupabaseStorageService.get_status_summary", return_value={"storage_status": "NOT_CONFIGURED"}):
            # Step 5-7: Handshake (/health -> /api/system/status -> /api/model/status)
            assert client.get("/health").status_code == 200
            sys_json = client.get("/api/system/status").json()
            assert sys_json["lan_mode"] is True
            assert sys_json["token_required"] is True
            model_json = client.get("/api/model/status").json()
            assert model_json["load_count"] == 1

            # Step 9.3: Start Android push camera session
            headers = {"X-API-Token": token}
            start_resp = client.post(
                "/api/camera/start",
                json={
                    "source_type": "push",
                    "source": "android_camerax",
                    "loop": False,
                    "target_fps": 10,
                    "enhancement_enabled": True,
                },
                headers=headers,
            )
            assert start_resp.status_code == 200
            assert start_resp.json()["connected"] is True

            # Step 7: Upload 720p JPEG raw body matching Android ApiService.uploadFrame
            sample = np.full((720, 1280, 3), fill_value=(90, 120, 155), dtype=np.uint8)
            jpeg_bytes = frame_to_jpeg_bytes(sample, quality=80)
            up = client.post(
                "/api/frames?sync=true",
                content=jpeg_bytes,
                headers={"X-API-Token": token, "Content-Type": "image/jpeg"},
            )
            assert up.status_code == 200
            up_json = up.json()
            assert up_json["accepted"] is True
            if Path("checkpoints/best_model.pth").is_file():
                assert up_json["enhancement_applied"] is True

            # Step 8: MJPEG streams work after Android push upload
            for ep in ("/api/stream/original", "/api/stream/enhanced", "/api/stream/compare"):
                st = client.get(f"{ep}?max_frames=1")
                assert st.status_code == 200
                assert b"--frame\r\nContent-Type: image/jpeg\r\n" in st.content

            # Model must stay loaded exactly once
            assert client.get("/api/model/status").json()["load_count"] == 1

            # Stop session cleanly
            stop_resp = client.post("/api/camera/stop", headers=headers)
            assert stop_resp.status_code == 200
            assert stop_resp.json()["connected"] is False
