"""Tests for project directory structure, config loading, and image/queue utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.config import PROJECT_ROOT, load_settings
from utils.image_utils import letterbox_resize, reconstruct_from_letterbox
from utils.performance import BoundedFrameQueue, PerformanceTracker
from utils.storage_manager import REQUIRED_DATASET_SUBDIRS, LocalStorageManager


def test_project_folder_structure() -> None:
    expected_dirs = [
        "backend",
        "backend/routes",
        "backend/services",
        "backend/schemas",
        "dashboard",
        "dashboard/components",
        "dashboard/pages",
        "models",
        "training",
        "dataset",
        "mobile",
        "utils",
        "config",
        "checkpoints",
        "outputs",
        "logs",
        "tests",
    ]
    for rel in expected_dirs:
        assert (PROJECT_ROOT / rel).is_dir(), f"Missing directory: {rel}"

    for sub in REQUIRED_DATASET_SUBDIRS:
        assert (PROJECT_ROOT / "dataset" / sub).is_dir(), f"Missing dataset subdir: {sub}"


def test_required_project_files_exist() -> None:
    expected_files = [
        ".env.example",
        ".gitignore",
        "requirements.txt",
        "README.md",
        "check_environment.py",
        "main.py",
        "config/settings.yaml",
        "backend/main.py",
        "dashboard/app.py",
    ]
    for rel in expected_files:
        assert (PROJECT_ROOT / rel).is_file(), f"Missing required file: {rel}"


def test_configuration_loading() -> None:
    settings = load_settings(PROJECT_ROOT / "config" / "settings.yaml")
    assert settings.camera.capture_width == 1280
    assert settings.camera.capture_height == 720
    assert settings.camera.target_fps == 30
    assert settings.model.input_width == 256
    assert settings.model.input_height == 256
    assert settings.processing.max_frame_queue == 2
    assert settings.processing.drop_stale_frames is True
    assert settings.storage.bucket == "smoke-datasets"


def test_letterbox_resize_and_reconstruction_preserves_dimensions() -> None:
    frame_720p = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, meta = letterbox_resize(frame_720p, target_width=256, target_height=256)
    assert padded.shape == (256, 256, 3)
    assert meta.resized_width == 256
    assert meta.resized_height == 144
    reconstructed = reconstruct_from_letterbox(padded, meta)
    assert reconstructed.shape == (720, 1280, 3)


def test_bounded_frame_queue_drops_stale_frames() -> None:
    q: BoundedFrameQueue[int] = BoundedFrameQueue(maxsize=2, drop_stale=True)
    assert q.push(1)
    assert q.push(2)
    assert q.push(3)
    assert len(q) == 2
    assert q.dropped_count == 1
    assert q.pop_latest() == 3
    assert len(q) == 0


def test_performance_tracker_reports_none_when_idle() -> None:
    tracker = PerformanceTracker()
    snap = tracker.snapshot()
    assert snap["fps"] is None
    assert snap["avg_latency_ms"] is None
    assert snap["total_frames"] == 0


def test_local_storage_manager_path_traversal_guard(tmp_path: Path) -> None:
    mgr = LocalStorageManager(project_root=tmp_path)
    with pytest.raises(ValueError):
        mgr.resolve_safe_path("../../outside.txt")
