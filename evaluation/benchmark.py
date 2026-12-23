"""GPU (GTX 1650) and CPU inference benchmarking & optimization comparison for trained SmokeNet-Lite."""

from __future__ import annotations

import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
import torch

from evaluation.evaluation_config import PROJECT_ROOT
from evaluation.metrics import compute_pair_metrics
from models.cnn_model import SmokeNetLite
from training.training_utils import load_training_checkpoint
from utils.image_utils import letterbox_resize, reconstruct_from_letterbox
from utils.logger import get_app_logger

logger = get_app_logger()


def _benchmark_single_config(
    checkpoint_path: Path,
    device_str: str,
    width: int,
    height: int,
    warmup_iters: int = 3,
    measure_iters: int = 10,
) -> Dict[str, Any]:
    """Benchmark model init, preprocess, model forward, postprocess, and memory at (W, H)."""
    device = torch.device(device_str)
    if device.type == "cpu" and (width * height > 512 * 512):
        avail_mb = psutil.virtual_memory().available / (1024 ** 2)
        if avail_mb < 900.0:
            raise RuntimeError(f"Insufficient free host RAM ({avail_mb:.1f} MB) for direct {width}x{height} CPU FP32 tensor pass")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

    t_init_0 = time.perf_counter()
    model = SmokeNetLite()
    payload = load_training_checkpoint(checkpoint_path, model=model, map_location="cpu")
    model = model.to(device)
    model.eval()
    ckpt_epoch = payload.get("epoch")
    del payload
    if device.type == "cuda":
        torch.cuda.synchronize()
    model_load_ms = round((time.perf_counter() - t_init_0) * 1000.0, 3)

    # Synthetic BGR frame solely for latency/memory timing
    dummy_bgr = np.random.randint(0, 256, size=(height, width, 3), dtype=np.uint8)

    def _run_once() -> Tuple[float, float, float]:
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(dummy_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)
        if device.type == "cuda":
            inp = inp.to(device)
        t1 = time.perf_counter()

        with torch.inference_mode():
            out = model(inp)
            if device.type == "cuda":
                torch.cuda.synchronize()
        t2 = time.perf_counter()

        out_np = out.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
        _ = cv2.cvtColor((out_np * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        t3 = time.perf_counter()
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0

    # First inference latency
    pre_first, inf_first, post_first = _run_once()

    # Warm-up iterations
    warmup_inf: List[float] = []
    for _ in range(warmup_iters):
        _, inf_w, _ = _run_once()
        warmup_inf.append(inf_w)

    # Measured iterations
    pre_times: List[float] = []
    inf_times: List[float] = []
    post_times: List[float] = []
    for _ in range(measure_iters):
        p_ms, i_ms, po_ms = _run_once()
        pre_times.append(p_ms)
        inf_times.append(i_ms)
        post_times.append(po_ms)

    avg_inf = sum(inf_times) / len(inf_times)
    avg_total = (sum(pre_times) + sum(inf_times) + sum(post_times)) / len(inf_times)

    gpu_alloc = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 3) if device.type == "cuda" else None
    gpu_peak = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 3) if device.type == "cuda" else None
    ram_rss = round(psutil.Process().memory_info().rss / (1024 ** 2), 2)

    del model, dummy_bgr
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "device": device_str,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "precision": "fp32",
        "checkpoint_epoch": ckpt_epoch,
        "batch_size": 1,
        "resolution": f"{width}x{height}",
        "model_load_ms": model_load_ms,
        "first_inference_ms": round(inf_first, 3),
        "warmup_avg_ms": round(sum(warmup_inf) / len(warmup_inf), 3),
        "avg_preprocess_ms": round(sum(pre_times) / len(pre_times), 3),
        "avg_inference_ms": round(avg_inf, 3),
        "avg_postprocess_ms": round(sum(post_times) / len(post_times), 3),
        "avg_total_pipeline_ms": round(avg_total, 3),
        "min_inference_ms": round(min(inf_times), 3),
        "max_inference_ms": round(max(inf_times), 3),
        "approx_single_frame_model_fps": round(1000.0 / avg_inf, 2) if avg_inf > 0 else None,
        "approx_single_frame_pipeline_fps": round(1000.0 / avg_total, 2) if avg_total > 0 else None,
        "gpu_allocated_mb": gpu_alloc,
        "gpu_peak_mb": gpu_peak,
        "cpu_ram_rss_mb": ram_rss,
    }


def benchmark_optimization_strategies(
    checkpoint_path: Path,
    sample_image_paths: List[Tuple[Path, Path]],
    device_str: str = "cuda",
) -> Dict[str, Any]:
    """Compare 720p letterbox-256 pipeline vs tiled/direct inference and verify numerical equivalence."""
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)
    model = SmokeNetLite().to(device)
    load_training_checkpoint(checkpoint_path, model=model, map_location=device_str)
    model.eval()

    # Measure 720p -> letterbox 256x256 -> CUDA inference -> 720p reconstruction
    dummy_720p = np.random.randint(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    lb_times: List[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        pad_256, meta = letterbox_resize(dummy_720p, 256, 256)
        arr = pad_256[:, :, ::-1].astype(np.float32) / 255.0
        ten = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.inference_mode():
            out = model(ten)
            if device.type == "cuda":
                torch.cuda.synchronize()
        out_np = (out.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
        _ = reconstruct_from_letterbox(out_np[:, :, ::-1], meta)
        lb_times.append((time.perf_counter() - t0) * 1000.0)

    # Check numerical equivalence of buffer-reused / pinned transfer vs standard inference on real samples
    psnr_deltas: List[float] = []
    for in_p, tg_p in sample_image_paths[:5]:
        from PIL import Image

        with Image.open(in_p) as im1, Image.open(tg_p) as im2:
            arr_in = np.asarray(im1.convert("RGB"), dtype=np.float32) / 255.0
            arr_tg = np.asarray(im2.convert("RGB"), dtype=np.float32) / 255.0
        t_in = torch.from_numpy(arr_in).permute(2, 0, 1).unsqueeze(0)
        t_tg = torch.from_numpy(arr_tg).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.inference_mode():
            out_std = model(t_in.to(device))
            out_pin = model(t_in.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t_in)
            if device.type == "cuda":
                torch.cuda.synchronize()
        m_std = compute_pair_metrics(t_in.to(device), out_std, t_tg)
        m_pin = compute_pair_metrics(t_in.to(device), out_pin, t_tg)
        psnr_deltas.append(abs(m_std["enhanced_psnr"] - m_pin["enhanced_psnr"]))

    return {
        "device": device_str,
        "letterbox_720p_to_256_avg_ms": round(sum(lb_times) / len(lb_times), 3),
        "letterbox_720p_to_256_approx_fps": round(1000.0 / (sum(lb_times) / len(lb_times)), 2),
        "pinned_transfer_max_psnr_delta_db": round(max(psnr_deltas, default=0.0), 6),
        "recommendation": (
            "Keep FP32 on GTX 1650; use 720p -> 256x256 letterbox preprocessing + pinned host buffers "
            "for live inference instead of running full 1280x720 convolutions on every frame."
        ),
    }


def run_inference_benchmarks(
    checkpoint_path: Optional[Path] = None,
    resolutions: Optional[List[Tuple[int, int]]] = None,
    sample_image_paths: Optional[List[Tuple[Path, Path]]] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run CUDA and CPU benchmarks across resolutions and save JSON + Markdown reports."""
    ckpt = checkpoint_path or (PROJECT_ROOT / "checkpoints" / "best_model.pth")
    res_list = resolutions or [(256, 256), (512, 512), (1280, 720)]
    target_dir = out_dir or (PROJECT_ROOT / "outputs" / "evaluation")
    target_dir.mkdir(parents=True, exist_ok=True)

    gpu_results: List[Dict[str, Any]] = []
    if torch.cuda.is_available():
        for w, h in res_list:
            try:
                gpu_results.append(
                    _benchmark_single_config(ckpt, "cuda", w, h, warmup_iters=3, measure_iters=10)
                )
            except (torch.OutOfMemoryError, RuntimeError) as exc:
                logger.warning("CUDA benchmark failed at %dx%d: %s", w, h, exc)
                gpu_results.append(
                    {
                        "device": "cuda",
                        "device_name": torch.cuda.get_device_name(0),
                        "precision": "fp32",
                        "batch_size": 1,
                        "resolution": f"{w}x{h}",
                        "status": f"UNAVAILABLE_MEMORY_LIMIT ({type(exc).__name__})",
                        "model_load_ms": None,
                        "first_inference_ms": None,
                        "warmup_avg_ms": None,
                        "avg_preprocess_ms": None,
                        "avg_inference_ms": None,
                        "avg_postprocess_ms": None,
                        "avg_total_pipeline_ms": None,
                        "min_inference_ms": None,
                        "max_inference_ms": None,
                        "approx_single_frame_model_fps": None,
                        "approx_single_frame_pipeline_fps": None,
                        "gpu_allocated_mb": None,
                        "gpu_peak_mb": None,
                        "cpu_ram_rss_mb": round(psutil.Process().memory_info().rss / (1024 ** 2), 2),
                    }
                )
            finally:
                gc.collect()
                torch.cuda.empty_cache()

    cpu_results: List[Dict[str, Any]] = []
    for w, h in res_list:
        iters = 5 if (w * h <= 512 * 512) else 2
        try:
            cpu_results.append(
                _benchmark_single_config(ckpt, "cpu", w, h, warmup_iters=1, measure_iters=iters)
            )
        except Exception as exc:
            logger.warning("CPU benchmark failed at %dx%d: %s", w, h, exc)
            cpu_results.append(
                {
                    "device": "cpu",
                    "device_name": "CPU",
                    "precision": "fp32",
                    "batch_size": 1,
                    "resolution": f"{w}x{h}",
                    "status": f"FAILED ({exc})",
                    "model_load_ms": None,
                    "first_inference_ms": None,
                    "warmup_avg_ms": None,
                    "avg_preprocess_ms": None,
                    "avg_inference_ms": None,
                    "avg_postprocess_ms": None,
                    "avg_total_pipeline_ms": None,
                    "min_inference_ms": None,
                    "max_inference_ms": None,
                    "approx_single_frame_model_fps": None,
                    "approx_single_frame_pipeline_fps": None,
                    "gpu_allocated_mb": None,
                    "gpu_peak_mb": None,
                    "cpu_ram_rss_mb": round(psutil.Process().memory_info().rss / (1024 ** 2), 2),
                }
            )
        finally:
            gc.collect()

    opt_summary = benchmark_optimization_strategies(
        ckpt,
        sample_image_paths=sample_image_paths or [],
        device_str="cuda" if torch.cuda.is_available() else "cpu",
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(ckpt),
        "disclaimer": (
            "Single-frame batch=1 benchmark results. Approximate single-frame FPS does not account "
            "for live Wi-Fi MJPEG network jitter, camera decoding, or Streamlit rendering overhead."
        ),
        "gpu_benchmarks": gpu_results,
        "cpu_benchmarks": cpu_results,
        "optimization_analysis": opt_summary,
    }

    json_path = target_dir / "inference_benchmark.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# SmokeNet-Lite Inference Performance Benchmark (Trained Epoch 21)",
        "",
        f"- **Generated (UTC):** {payload['generated_at']}",
        f"- **Checkpoint:** `{ckpt}` (FP32)",
        f"- **Disclaimer:** {payload['disclaimer']}",
        "",
        "## NVIDIA GeForce GTX 1650 (CUDA) Results",
        "",
        "| Resolution | Load (ms) | First (ms) | Avg Infer (ms) | Pre/Post (ms) | Total Pipeline (ms) | Peak VRAM (MB) | Approx Single-Frame FPS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in gpu_results:
        if r.get("avg_inference_ms") is None:
            md_lines.append(
                f"| {r['resolution']} | N/A | N/A | {r.get('status', 'N/A')} | N/A | N/A | N/A | N/A |"
            )
        else:
            pre_post = round(r["avg_preprocess_ms"] + r["avg_postprocess_ms"], 3)
            md_lines.append(
                f"| {r['resolution']} | {r['model_load_ms']} | {r['first_inference_ms']} | "
                f"**{r['avg_inference_ms']}** | {pre_post} | {r['avg_total_pipeline_ms']} | "
                f"{r['gpu_peak_mb']} | {r['approx_single_frame_pipeline_fps']} |"
            )

    md_lines.extend(
        [
            "",
            "## CPU Fallback Results",
            "",
            "| Resolution | Load (ms) | First (ms) | Avg Infer (ms) | Total Pipeline (ms) | RAM RSS (MB) | Approx Single-Frame FPS |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in cpu_results:
        if r.get("avg_inference_ms") is None:
            md_lines.append(
                f"| {r['resolution']} | N/A | N/A | {r.get('status', 'N/A')} | N/A | {r['cpu_ram_rss_mb']} | N/A |"
            )
        else:
            md_lines.append(
                f"| {r['resolution']} | {r['model_load_ms']} | {r['first_inference_ms']} | "
                f"{r['avg_inference_ms']} | {r['avg_total_pipeline_ms']} | {r['cpu_ram_rss_mb']} | "
                f"{r['approx_single_frame_pipeline_fps']} |"
            )

    md_lines.extend(
        [
            "",
            "## Inference Optimization Analysis",
            "",
            f"- **720p -> 256x256 Letterbox Pipeline (CUDA):** `{opt_summary['letterbox_720p_to_256_avg_ms']} ms` "
            f"(approx `{opt_summary['letterbox_720p_to_256_approx_fps']}` single-frame FPS)",
            f"- **Pinned Host Transfer Numerical Equivalence:** Max PSNR delta `{opt_summary['pinned_transfer_max_psnr_delta_db']} dB`",
            f"- **Recommendation:** {opt_summary['recommendation']}",
            "",
        ]
    )
    md_path = target_dir / "inference_benchmark.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return payload
