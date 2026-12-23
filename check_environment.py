"""Hardware, CUDA, Python, OpenCV, memory, and SSD environment verification script."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

from utils.gpu_utils import get_gpu_info, run_tensor_computation_test
from utils.logger import get_app_logger, get_gpu_logger
from utils.storage_manager import LocalStorageManager

app_logger = get_app_logger()
gpu_logger = get_gpu_logger()


def _safe_opencv_version() -> str:
    try:
        import cv2  # noqa: WPS433

        return getattr(cv2, "__version__", "unknown")
    except Exception as exc:
        return f"ERROR ({exc})"


def _safe_system_ram() -> tuple[str, str]:
    try:
        import psutil  # noqa: WPS433

        mem = psutil.virtual_memory()
        total_gb = f"{mem.total / (1024 ** 3):.2f} GB"
        avail_gb = f"{mem.available / (1024 ** 3):.2f} GB"
        return total_gb, avail_gb
    except Exception as exc:
        return f"unavailable ({exc})", "unavailable"


def main() -> int:
    """Run full environment diagnostics and return 0 on SUCCESS/WARNING, 1 on ERROR."""
    project_root = Path(__file__).resolve().parent
    storage = LocalStorageManager(project_root=project_root)
    disk = storage.get_disk_usage()

    gpu = get_gpu_info(preferred_device="auto", enable_gpu=True)
    compute_test = run_tensor_computation_test(preferred_device="auto", enable_gpu=True)

    opencv_version = _safe_opencv_version()
    total_ram, avail_ram = _safe_system_ram()

    # Determine overall diagnostic status
    statuses = [gpu.status, compute_test["status"]]
    if "ERROR" in statuses or opencv_version.startswith("ERROR"):
        overall_status = "ERROR"
    elif "WARNING" in statuses:
        overall_status = "WARNING"
    else:
        overall_status = "SUCCESS"

    vram_str = f"{gpu.total_vram_mb:.0f} MB (Free: {gpu.free_vram_mb:.0f} MB)" if gpu.total_vram_mb else "N/A"
    lines = [
        "=" * 68,
        "AI-Based See Through Smoke System - Environment Diagnostics",
        "=" * 68,
        f"Python Version       : {sys.version.split()[0]}",
        f"OS Version           : {platform.system()} {platform.release()} ({platform.version()})",
        f"PyTorch Version      : {gpu.pytorch_version}",
        f"OpenCV Version       : {opencv_version}",
        f"CUDA Available       : {gpu.cuda_available}",
        f"CUDA Runtime Version : {gpu.cuda_runtime_version or 'N/A'}",
        f"NVIDIA GPU Name      : {gpu.device_name or 'N/A'}",
        f"GPU VRAM             : {vram_str}",
        f"Selected Device      : {gpu.selected_device} (CPU Fallback: {gpu.fallback_mode})",
        f"System RAM           : {total_ram} (Available: {avail_ram})",
        f"Available SSD Space  : {disk.free_gb:.2f} GB free / {disk.total_gb:.2f} GB total ({disk.path})",
        f"GPU Compute Test     : {compute_test['status']} - {compute_test['message']}",
        "-" * 68,
        f"OVERALL STATUS       : {overall_status}",
        "=" * 68,
    ]
    report = "\n".join(lines)
    print(report)

    app_logger.info("Environment check completed with status=%s", overall_status)
    gpu_logger.info(
        "GPU check | status=%s | cuda=%s | device=%s | compute=%s",
        gpu.status,
        gpu.cuda_available,
        gpu.device_name or "CPU",
        compute_test["status"],
    )
    return 1 if overall_status == "ERROR" else 0


if __name__ == "__main__":
    raise SystemExit(main())
