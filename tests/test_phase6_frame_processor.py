"""Phase 6 tests for frame validation, RGB/BGR fidelity, letterboxing, and enhancement switch."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.config import AppSettings
from backend.services.frame_processor import FrameProcessor
from backend.services.model_service import ModelService
from utils.image_utils import frame_to_jpeg_bytes


def _build_processor(tmp_path: Path, enhancement_enabled: bool = True, with_model: bool = True) -> FrameProcessor:
    s = AppSettings()
    s.model.device = "cpu"
    s.processing.enable_gpu = False
    s.processing.enable_fp16 = False
    s.processing.enhancement_enabled = enhancement_enabled
    if with_model and Path("checkpoints/best_model.pth").is_file():
        s.model.checkpoint_path = "checkpoints/best_model.pth"
    else:
        s.model.checkpoint_path = str(tmp_path / "missing.pth")

    svc = ModelService(settings=s)
    if not with_model:
        svc._resolve_checkpoint_path = lambda _: tmp_path / "missing.pth"  # type: ignore[method-assign]
    svc.load_model()
    return FrameProcessor(model_service=svc, settings=s)


def test_empty_corrupted_and_invalid_dimensions_rejected(tmp_path: Path) -> None:
    proc = _build_processor(tmp_path, with_model=False)

    with pytest.raises(ValueError):
        proc.decode_frame_bytes(b"")

    with pytest.raises(ValueError):
        proc.decode_frame_bytes(b"corrupt_not_jpeg_bytes")

    with pytest.raises(ValueError):
        proc.validate_frame(np.array([], dtype=np.uint8))

    with pytest.raises(ValueError):
        proc.validate_frame(np.zeros((8, 8, 3), dtype=np.uint8))

    with pytest.raises(ValueError):
        proc.validate_frame(np.zeros((100, 100, 5), dtype=np.uint8))


def test_letterbox_720p_reconstruction_and_bgr_preservation(tmp_path: Path) -> None:
    if not Path("checkpoints/best_model.pth").is_file():
        pytest.skip("Trained checkpoint not present.")

    proc = _build_processor(tmp_path, enhancement_enabled=True, with_model=True)

    # Distinct blue (B=230) left half, red (R=230) right half at 1280x720
    frame_720p = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame_720p[:, :640] = (230, 30, 20)
    frame_720p[:, 640:] = (20, 30, 230)
    raw = frame_to_jpeg_bytes(frame_720p, quality=95)

    pkg = proc.process_frame_bytes(raw, frame_seq=1)
    assert pkg.enhancement_applied is True
    assert pkg.status_indicator == "MODEL READY"
    assert pkg.original_bgr.shape == (720, 1280, 3)
    assert pkg.enhanced_bgr is not None
    assert pkg.enhanced_bgr.shape == (720, 1280, 3)
    assert pkg.enhanced_bgr.dtype == np.uint8
    assert pkg.compare_bgr.shape == (720, 2560, 3)

    # Verify BGR channel orientation stayed intact (left remains blue-dominant, right red-dominant)
    left_mean = pkg.enhanced_bgr[:, :640].mean(axis=(0, 1))
    right_mean = pkg.enhanced_bgr[:, 640:].mean(axis=(0, 1))
    assert left_mean[0] > left_mean[2]
    assert right_mean[2] > right_mean[0]


def test_enhancement_disabled_switch_skips_cnn_and_preserves_original(tmp_path: Path) -> None:
    proc = _build_processor(tmp_path, enhancement_enabled=False, with_model=True)
    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    pkg = proc.process_bgr(frame, frame_seq=2)

    assert pkg.enhancement_applied is False
    assert pkg.status_indicator == "ENHANCEMENT DISABLED"
    assert pkg.enhanced_bgr is None
    assert pkg.enhanced_jpeg is None
    assert pkg.original_bgr.shape == (360, 640, 3)
    assert pkg.compare_bgr.shape == (360, 1280, 3)
    assert cv2.imdecode(np.frombuffer(pkg.original_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR).shape == (360, 640, 3)
