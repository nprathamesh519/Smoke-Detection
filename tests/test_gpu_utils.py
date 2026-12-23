"""Tests for NVIDIA GPU detection, CPU fallback, and tensor computation."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from utils import gpu_utils


def test_gpu_detection_returns_valid_structure() -> None:
    info = gpu_utils.get_gpu_info(preferred_device="auto", enable_gpu=True)
    assert info.status in ("SUCCESS", "WARNING", "ERROR")
    assert info.selected_device in ("cuda", "cpu")
    if info.cuda_available:
        assert info.device_name is not None
        assert info.total_vram_mb is not None and info.total_vram_mb > 0


def test_cpu_fallback_when_gpu_disabled() -> None:
    info = gpu_utils.get_gpu_info(preferred_device="auto", enable_gpu=False)
    assert info.selected_device == "cpu"
    assert info.fallback_mode is True


def test_cpu_fallback_when_cuda_unavailable() -> None:
    fake_torch = MagicMock()
    fake_torch.__version__ = "2.0.0-mock"
    fake_torch.version.cuda = None
    fake_torch.backends.cudnn.is_available.return_value = False
    fake_torch.cuda.is_available.return_value = False

    with patch("utils.gpu_utils._import_torch", return_value=fake_torch):
        info = gpu_utils.get_gpu_info(preferred_device="auto", enable_gpu=True)
        assert info.cuda_available is False
        assert info.selected_device == "cpu"
        assert info.fallback_mode is True
        assert info.status == "WARNING"


def test_tensor_computation_cpu_fallback() -> None:
    result = gpu_utils.run_tensor_computation_test(preferred_device="cpu", enable_gpu=False, matrix_size=64)
    assert result["status"] == "WARNING"
    assert result["device"] == "cpu"
    assert result["fallback_mode"] is True
    assert result["elapsed_ms"] is not None
