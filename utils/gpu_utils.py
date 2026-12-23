"""NVIDIA CUDA detection, GPU diagnostics, device selection, and tensor computation checks."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from utils.logger import get_gpu_logger

logger = get_gpu_logger()


@dataclass
class GPUInfo:
    """Snapshot of PyTorch/CUDA hardware and runtime state."""

    pytorch_version: str
    cuda_available: bool
    cuda_runtime_version: Optional[str]
    cudnn_version: Optional[str]
    device_count: int
    device_name: Optional[str]
    total_vram_mb: Optional[float]
    allocated_vram_mb: Optional[float]
    reserved_vram_mb: Optional[float]
    free_vram_mb: Optional[float]
    selected_device: str
    fallback_mode: bool
    status: str
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _import_torch():
    import torch  # noqa: WPS433

    return torch


def select_device(preferred: str = "auto", enable_gpu: bool = True) -> str:
    """Select 'cuda' or 'cpu' cleanly with automatic CPU fallback."""
    try:
        torch = _import_torch()
        cuda_ok = bool(torch.cuda.is_available())
    except Exception as exc:
        logger.warning("Failed to query CUDA availability during device selection: %s", exc)
        return "cpu"

    pref = (preferred or "auto").strip().lower()
    if not enable_gpu or pref == "cpu":
        return "cpu"
    if pref in ("auto", "cuda", "gpu"):
        return "cuda" if cuda_ok else "cpu"
    return "cuda" if cuda_ok else "cpu"


def get_gpu_info(preferred_device: str = "auto", enable_gpu: bool = True) -> GPUInfo:
    """Collect genuine NVIDIA GPU and PyTorch CUDA diagnostics without inventing specs."""
    try:
        torch = _import_torch()
    except Exception as exc:
        logger.error("PyTorch import failed: %s", exc)
        return GPUInfo(
            pytorch_version="unavailable",
            cuda_available=False,
            cuda_runtime_version=None,
            cudnn_version=None,
            device_count=0,
            device_name=None,
            total_vram_mb=None,
            allocated_vram_mb=None,
            reserved_vram_mb=None,
            free_vram_mb=None,
            selected_device="cpu",
            fallback_mode=True,
            status="ERROR",
            message=f"PyTorch unavailable: {exc}",
        )

    pytorch_version = getattr(torch, "__version__", "unknown")
    cuda_available = False
    device_count = 0
    cuda_runtime = getattr(torch.version, "cuda", None)
    cudnn_version = None
    try:
        if torch.backends.cudnn.is_available():
            cudnn_version = str(torch.backends.cudnn.version())
    except Exception:
        cudnn_version = None

    try:
        cuda_available = bool(torch.cuda.is_available())
        device_count = int(torch.cuda.device_count()) if cuda_available else 0
    except Exception as exc:
        logger.warning("CUDA detection raised an error; falling back to CPU: %s", exc)
        return GPUInfo(
            pytorch_version=pytorch_version,
            cuda_available=False,
            cuda_runtime_version=cuda_runtime,
            cudnn_version=cudnn_version,
            device_count=0,
            device_name=None,
            total_vram_mb=None,
            allocated_vram_mb=None,
            reserved_vram_mb=None,
            free_vram_mb=None,
            selected_device="cpu",
            fallback_mode=True,
            status="WARNING",
            message=f"CUDA error detected, using CPU fallback: {exc}",
        )

    selected = select_device(preferred=preferred_device, enable_gpu=enable_gpu)
    fallback_mode = selected == "cpu"

    if not cuda_available or device_count == 0:
        msg = "CUDA is unavailable; running in CPU fallback mode."
        logger.warning(msg)
        return GPUInfo(
            pytorch_version=pytorch_version,
            cuda_available=False,
            cuda_runtime_version=cuda_runtime,
            cudnn_version=cudnn_version,
            device_count=0,
            device_name=None,
            total_vram_mb=None,
            allocated_vram_mb=None,
            reserved_vram_mb=None,
            free_vram_mb=None,
            selected_device="cpu",
            fallback_mode=True,
            status="WARNING",
            message=msg,
        )

    try:
        props = torch.cuda.get_device_properties(0)
        device_name = props.name
        total_vram_mb = round(props.total_memory / (1024 ** 2), 2)
        allocated_vram_mb = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2)
        reserved_vram_mb = round(torch.cuda.memory_reserved(0) / (1024 ** 2), 2)
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_vram_mb = round(free_bytes / (1024 ** 2), 2)

        status = "SUCCESS" if selected == "cuda" else "WARNING"
        msg = (
            f"NVIDIA GPU ready: {device_name} ({total_vram_mb:.0f} MB VRAM)"
            if selected == "cuda"
            else f"GPU detected ({device_name}), but CPU mode selected."
        )
        return GPUInfo(
            pytorch_version=pytorch_version,
            cuda_available=True,
            cuda_runtime_version=cuda_runtime,
            cudnn_version=cudnn_version,
            device_count=device_count,
            device_name=device_name,
            total_vram_mb=total_vram_mb,
            allocated_vram_mb=allocated_vram_mb,
            reserved_vram_mb=reserved_vram_mb,
            free_vram_mb=free_vram_mb,
            selected_device=selected,
            fallback_mode=fallback_mode,
            status=status,
            message=msg,
        )
    except Exception as exc:
        logger.warning("Failed to inspect CUDA device properties; using CPU fallback: %s", exc)
        return GPUInfo(
            pytorch_version=pytorch_version,
            cuda_available=False,
            cuda_runtime_version=cuda_runtime,
            cudnn_version=cudnn_version,
            device_count=device_count,
            device_name=None,
            total_vram_mb=None,
            allocated_vram_mb=None,
            reserved_vram_mb=None,
            free_vram_mb=None,
            selected_device="cpu",
            fallback_mode=True,
            status="WARNING",
            message=f"CUDA inspection error; CPU fallback active: {exc}",
        )


def run_tensor_computation_test(
    preferred_device: str = "auto",
    enable_gpu: bool = True,
    matrix_size: int = 512,
) -> Dict[str, Any]:
    """Execute an actual PyTorch tensor matrix multiplication on the selected device."""
    try:
        torch = _import_torch()
    except Exception as exc:
        return {
            "status": "ERROR",
            "device": "cpu",
            "fallback_mode": True,
            "elapsed_ms": None,
            "checksum": None,
            "message": f"PyTorch unavailable: {exc}",
        }

    device_str = select_device(preferred=preferred_device, enable_gpu=enable_gpu)
    fallback_mode = device_str == "cpu"

    try:
        device = torch.device(device_str)
        start = time.perf_counter()
        a = torch.randn((matrix_size, matrix_size), device=device, dtype=torch.float32)
        b = torch.randn((matrix_size, matrix_size), device=device, dtype=torch.float32)
        c = torch.matmul(a, b)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        checksum = round(float(c.mean().item()), 6)
        del a, b, c
        if device.type == "cuda":
            torch.cuda.empty_cache()

        status = "SUCCESS" if device.type == "cuda" else "WARNING"
        msg = (
            f"CUDA tensor computation succeeded on {torch.cuda.get_device_name(0)} in {elapsed_ms} ms."
            if device.type == "cuda"
            else f"Tensor computation succeeded on CPU fallback in {elapsed_ms} ms."
        )
        logger.info(msg)
        return {
            "status": status,
            "device": device_str,
            "fallback_mode": fallback_mode,
            "elapsed_ms": elapsed_ms,
            "checksum": checksum,
            "message": msg,
        }
    except Exception as exc:
        logger.error("Tensor computation test failed on %s: %s", device_str, exc)
        # Attempt CPU fallback if CUDA computation itself failed
        if device_str == "cuda":
            try:
                start = time.perf_counter()
                a = torch.randn((matrix_size, matrix_size), device="cpu", dtype=torch.float32)
                b = torch.randn((matrix_size, matrix_size), device="cpu", dtype=torch.float32)
                c = torch.matmul(a, b)
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
                checksum = round(float(c.mean().item()), 6)
                return {
                    "status": "WARNING",
                    "device": "cpu",
                    "fallback_mode": True,
                    "elapsed_ms": elapsed_ms,
                    "checksum": checksum,
                    "message": f"CUDA compute failed ({exc}); CPU fallback succeeded in {elapsed_ms} ms.",
                }
            except Exception as cpu_exc:
                return {
                    "status": "ERROR",
                    "device": "cpu",
                    "fallback_mode": True,
                    "elapsed_ms": None,
                    "checksum": None,
                    "message": f"CUDA and CPU computation failed: {cpu_exc}",
                }
        return {
            "status": "ERROR",
            "device": device_str,
            "fallback_mode": True,
            "elapsed_ms": None,
            "checksum": None,
            "message": f"Tensor computation failed: {exc}",
        }
