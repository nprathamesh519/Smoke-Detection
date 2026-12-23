"""Automated verification tests for the redesigned SmokeVision AI Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.config import get_settings
from dashboard.helpers.session_manager import NAV_PAGES
from dashboard.helpers.status_mapper import (
    map_camera_status,
    map_gpu_status,
    map_model_status,
    map_server_status,
    map_storage_status,
)
from dashboard.helpers.ui_helpers import (
    enhance_single_image,
    process_video_streaming,
    read_synced_video_frame,
    validate_video_file,
)


def _write_test_mp4(path: Path, width: int = 320, height: int = 180, frames: int = 6) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (width, height))
    assert writer.isOpened()
    for i in range(frames):
        img = np.full((height, width, 3), fill_value=(120, 130 + i * 5, 160), dtype=np.uint8)
        cv2.rectangle(img, (40, 30), (140, 130), (50, 90, 175), -1)
        writer.write(img)
    writer.release()


def test_friendly_status_mappers_and_missing_supabase_nonblocking() -> None:
    assert map_server_status(True).label == "AI Server Connected"
    assert map_server_status(False).label == "Standalone Mode"
    assert map_gpu_status({"cuda_available": True, "device_name": "GTX 1650"}).label == "GPU Ready"
    assert map_model_status({"model_status": "TRAINED", "loaded": True, "checkpoint_exists": True}).label == "AI Model Ready"
    assert map_model_status({"model_status": "AVAILABLE_NOT_LOADED", "loaded": False, "checkpoint_exists": True}).label == "AI Model Ready"

    stg = map_storage_status({"storage_status": "BUCKET_MISSING", "supabase_connected": False})
    assert "Optional" in stg.label
    assert "using local storage" in stg.detail
    assert stg.kind == "info"  # Never scary red error for optional cloud backup

    cam = map_camera_status({"connected": False})
    assert cam.label == "No Camera Streaming"


def test_video_validation_rejects_bad_extensions_and_corrupt_files(tmp_path: Path) -> None:
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not video", encoding="utf-8")
    ok, msg = validate_video_file(bad_ext, "notes.txt")
    assert ok is False
    assert "Unsupported" in str(msg)

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"corrupted bytes here")
    ok2, msg2 = validate_video_file(corrupt_mp4, "corrupt.mp4")
    assert ok2 is False
    assert "could not be opened" in str(msg2)


def test_streaming_video_and_image_processing_standalone_without_supabase(tmp_path: Path) -> None:
    if not Path("checkpoints/best_model.pth").is_file():
        pytest.skip("Trained checkpoint checkpoints/best_model.pth required.")

    src_mp4 = tmp_path / "hazy_clip.mp4"
    _write_test_mp4(src_mp4, frames=5)

    stages = []
    rec = process_video_streaming(
        source_path=src_mp4,
        display_name="hazy_clip.mp4",
        quality_mode="Standard",
        speed_mode="Normal",
        save_output=False,
        backend_connected=False,
        base_url="http://127.0.0.1:8000",
        on_progress=lambda cur, tot, msg: stages.append((cur, tot, msg)),
    )
    assert rec["frame_count"] == 5
    assert rec["width"] == 320 and rec["height"] == 180
    assert Path(rec["original_path"]).is_file()
    assert Path(rec["improved_path"]).is_file()
    assert any(m == "Completed!" for _, _, m in stages)

    pair = read_synced_video_frame(rec["original_path"], rec["improved_path"], 2)
    assert pair is not None
    assert pair[0].shape == (180, 320, 3) and pair[1].shape == (180, 320, 3)

    # Single image helper
    sample_bgr = np.full((180, 320, 3), 125, dtype=np.uint8)
    enh_bgr, delay_ms, proc = enhance_single_image(sample_bgr, backend_connected=False, base_url="http://127.0.0.1:8000")
    assert enh_bgr.shape == (180, 320, 3)
    assert delay_ms >= 0.0
    assert proc


def test_all_seven_redesigned_pages_render_without_stale_warnings(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SUPABASE_SECRET_KEY", raising=False)
    monkeypatch.setattr("dashboard.pages.laptop_camera.probe_available_cameras", lambda max_indices=2: [])
    get_settings.cache_clear()

    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not at.exception

    # Verify Home renders cleanly with no stale "CNN MODEL NOT TRAINED" message when best_model.pth exists
    home_markdown = "\n".join(m.value for m in at.markdown)
    assert "Welcome to SmokeVision AI" in home_markdown
    if Path("checkpoints/best_model.pth").is_file():
        assert "CNN MODEL NOT TRAINED" not in home_markdown
        assert "Trained AI Model" in home_markdown
        assert "Local Storage" in home_markdown
        assert "Optional" in home_markdown

    # Verify Home CTA button navigation works smoothly without Streamlit state errors
    at = AppTest.from_file(str(app_path)).run(timeout=30)
    choose_btn = next(b for b in at.button if "Choose a Video" in b.label)
    choose_btn.click().run(timeout=30)
    assert not at.exception
    assert at.sidebar.radio[0].value == "🎬 Improve a Video"

    # Verify header Help button navigates to Help & Guide cleanly
    help_btn = next(b for b in at.button if "Help" in b.label)
    help_btn.click().run(timeout=30)
    assert not at.exception
    assert at.sidebar.radio[0].value == "❓ Help & Guide"

    # Visit all 7 sidebar pages cleanly
    for page in NAV_PAGES:
        radio = at.sidebar.radio[0]
        radio.set_value(page).run(timeout=30)
        assert not at.exception, f"Exception on page {page}: {at.exception}"

    # Verify no raw JSON widget appears on normal pages (JSON allowed only on Settings Advanced expander)
    radio = at.sidebar.radio[0]
    for non_settings in [p for p in NAV_PAGES if "Settings" not in p]:
        radio.set_value(non_settings).run(timeout=30)
        assert len(at.json) == 0, f"Unexpected raw JSON rendered on {non_settings}"


def test_no_deprecated_use_container_width_and_no_auto_supabase_poll(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    from backend.services.storage_service import SupabaseStorageService
    from utils.storage_manager import LocalStorageManager

    # 1. Zero deprecated use_container_width anywhere under dashboard/
    dash_root = Path(__file__).resolve().parent.parent / "dashboard"
    for py_file in dash_root.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "use_container_width" not in content, f"Deprecated use_container_width found in {py_file}"

    # 2. Normal status summary must NOT call remote Supabase list_buckets() unless explicitly requested
    mock_client = MagicMock()
    svc = SupabaseStorageService(
        supabase_url="https://onjzamgxnlxmhbmtdibh.supabase.co",
        secret_key="sb_secret_mock_only",
        bucket="smoke-datasets",
        local_manager=LocalStorageManager(project_root=tmp_path),
        client=mock_client,
    )
    summary_default = svc.get_status_summary(check_remote=False)
    assert summary_default["storage_status"] == "OPTIONAL"
    assert summary_default["provider"] == "local"
    mock_client.storage.list_buckets.assert_not_called()

    # 3. Explicit remote verification runs only when check_remote=True
    mock_client.storage.list_buckets.return_value = []
    summary_explicit = svc.get_status_summary(check_remote=True)
    assert summary_explicit["storage_status"] == "BUCKET_MISSING"
    mock_client.storage.list_buckets.assert_called_once()

