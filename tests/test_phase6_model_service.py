"""Phase 6 tests for single-load ModelService, CUDA/CPU fallback, and checkpoint safety."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from backend.config import AppSettings
from backend.services.model_service import ModelService


def _make_settings(checkpoint_path: str, device: str = "auto", enable_gpu: bool = True, precision: str = "fp32") -> AppSettings:
    s = AppSettings()
    s.model.checkpoint_path = checkpoint_path
    s.model.device = device
    s.model.precision = precision
    s.processing.enable_gpu = enable_gpu
    s.processing.enable_fp16 = False
    return s


def test_checkpoint_loads_only_once_and_fp32_default() -> None:
    ckpt = Path("checkpoints/best_model.pth")
    if not ckpt.is_file():
        pytest.skip("Trained checkpoint checkpoints/best_model.pth not present.")

    svc = ModelService(settings=_make_settings(str(ckpt)))
    assert svc.load_model() is True
    first_model_obj = svc._model
    assert svc.load_model() is True
    assert svc.prepare_inference() is True
    assert svc._model is first_model_obj

    stat = svc.get_phase6_status()
    assert stat["status_indicator"] == "MODEL READY"
    assert stat["checkpoint_loaded_once"] is True
    assert stat["load_count"] == 1
    assert stat["precision"] == "fp32"
    assert stat["trained"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_inference_runs_and_preserves_shape() -> None:
    ckpt = Path("checkpoints/best_model.pth")
    if not ckpt.is_file():
        pytest.skip("Trained checkpoint checkpoints/best_model.pth not present.")

    svc = ModelService(settings=_make_settings(str(ckpt), device="cuda", enable_gpu=True))
    assert svc.device == "cuda"
    assert svc.load_model() is True

    frame_256 = np.full((256, 256, 3), 128, dtype=np.uint8)
    out = svc.enhance_frame(frame_256)
    assert out.shape == (256, 256, 3)
    assert out.dtype == np.uint8


def test_cpu_fallback_inference() -> None:
    ckpt = Path("checkpoints/best_model.pth")
    if not ckpt.is_file():
        pytest.skip("Trained checkpoint checkpoints/best_model.pth not present.")

    svc = ModelService(settings=_make_settings(str(ckpt), device="cpu", enable_gpu=False))
    assert svc.device == "cpu"
    assert svc.load_model() is True

    frame_256 = np.full((256, 256, 3), 90, dtype=np.uint8)
    out = svc.enhance_frame(frame_256)
    assert out.shape == (256, 256, 3)
    assert out.dtype == np.uint8


def test_missing_checkpoint_reports_model_not_ready(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(ModelService, "_resolve_checkpoint_path", lambda self, _: tmp_path / "missing.pth")
    svc = ModelService(settings=_make_settings(str(tmp_path / "missing.pth")))
    assert svc.load_model() is False
    stat = svc.get_phase6_status()
    assert stat["model_status"] == "NOT_TRAINED"
    assert stat["status_indicator"] == "MODEL NOT READY"
    assert stat["loaded"] is False


def test_invalid_checkpoint_reports_load_error(monkeypatch, tmp_path: Path) -> None:
    bad_ckpt = tmp_path / "corrupt.pth"
    bad_ckpt.write_bytes(b"not a valid torch checkpoint")
    monkeypatch.setattr(ModelService, "_resolve_checkpoint_path", lambda self, _: bad_ckpt)

    svc = ModelService(settings=_make_settings(str(bad_ckpt)))
    assert svc.load_model() is False
    stat = svc.get_phase6_status()
    assert stat["model_status"] == "MODEL_LOAD_ERROR"
    assert stat["status_indicator"] == "MODEL NOT READY"
    assert stat["loaded"] is False
