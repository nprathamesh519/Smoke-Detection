"""Phase 6 tests for CUDA OOM handling, server resilience, and repeated-frame memory stability."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from backend.config import AppSettings
from backend.services.frame_processor import FrameProcessor
from backend.services.model_service import CudaInferenceError, ModelService


def test_cuda_oom_error_handled_without_crashing_and_preserves_original(monkeypatch) -> None:
    ckpt = Path("checkpoints/best_model.pth")
    if not ckpt.is_file():
        pytest.skip("Trained checkpoint checkpoints/best_model.pth not present.")

    s = AppSettings()
    s.model.checkpoint_path = str(ckpt)
    s.model.device = "cpu"
    s.processing.enable_gpu = False
    svc = ModelService(settings=s)
    assert svc.load_model() is True

    # Simulate CUDA runtime environment & OOM during model forward
    svc.device = "cuda"

    def _raise_oom(tensor_rgb):
        raise RuntimeError("CUDA out of memory. Tried to allocate 128.00 MiB")

    monkeypatch.setattr(svc._model, "forward", _raise_oom)
    proc = FrameProcessor(model_service=svc, settings=s)

    frame = np.full((240, 320, 3), 115, dtype=np.uint8)
    pkg = proc.process_bgr(frame, frame_seq=7)

    assert pkg.status_indicator == "GPU ERROR"
    assert pkg.enhancement_applied is False
    assert pkg.enhanced_bgr is None
    assert pkg.original_bgr.shape == (240, 320, 3)
    assert pkg.warning is not None and "GPU_ERROR" in pkg.warning

    # Calling ModelService.infer_rgb_tensor directly also raises CudaInferenceError cleanly
    t = torch.zeros((1, 3, 256, 256), dtype=torch.float32)
    with pytest.raises(CudaInferenceError):
        svc.infer_rgb_tensor(t)


def test_repeated_720p_frame_processing_does_not_leak_gpu_memory() -> None:
    ckpt = Path("checkpoints/best_model.pth")
    if not ckpt.is_file():
        pytest.skip("Trained checkpoint checkpoints/best_model.pth not present.")

    s = AppSettings()
    s.model.checkpoint_path = str(ckpt)
    s.model.device = "auto"
    s.processing.enable_gpu = True
    s.processing.enable_fp16 = False

    svc = ModelService(settings=s)
    assert svc.load_model() is True
    proc = FrameProcessor(model_service=svc, settings=s)

    frame = np.full((720, 1280, 3), 130, dtype=np.uint8)
    allocs = []
    for seq in range(6):
        pkg = proc.process_bgr(frame, frame_seq=seq + 1)
        assert pkg.enhanced_bgr is not None
        assert pkg.enhanced_bgr.shape == (720, 1280, 3)
        if svc.device == "cuda":
            allocs.append(torch.cuda.memory_allocated(0))

    if allocs:
        # After initial allocation, steady-state allocated bytes should not grow monotonically
        assert max(allocs[1:]) - min(allocs[1:]) < 2 * 1024 * 1024
