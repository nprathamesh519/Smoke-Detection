"""Forward-pass verification and CPU/GPU architecture benchmark for SmokeNet-Lite."""

from __future__ import annotations

import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from models.cnn_model import SmokeNetLite
from models.model_config import SmokeNetConfig, load_model_config
from utils.model_utils import count_model_parameters, load_model_checkpoint, save_model_checkpoint


def verify_forward_passes(config: Optional[SmokeNetConfig] = None) -> Dict[str, Any]:
    """Verify shape, [0, 1] range, NaN/Inf freedom, gradients, and serialization."""
    cfg = config or load_model_config()
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")

    checks: List[Dict[str, Any]] = []
    for dev in devices:
        model = SmokeNetLite(config=cfg).to(dev)
        for batch_size in (1, 2):
            x = torch.rand((batch_size, 3, cfg.input_height, cfg.input_width), device=dev, dtype=torch.float32)
            model.eval()
            with torch.inference_mode():
                out = model(x)
            valid_shape = tuple(out.shape) == (batch_size, 3, cfg.input_height, cfg.input_width)
            min_v = float(out.min().item())
            max_v = float(out.max().item())
            in_range = (min_v >= 0.0) and (max_v <= 1.0)
            has_nan = bool(torch.isnan(out).any().item())
            has_inf = bool(torch.isinf(out).any().item())
            checks.append(
                {
                    "device": dev,
                    "batch_size": batch_size,
                    "input_shape": list(x.shape),
                    "output_shape": list(out.shape),
                    "shape_ok": valid_shape,
                    "min_val": round(min_v, 6),
                    "max_val": round(max_v, 6),
                    "range_ok": in_range,
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                }
            )

        # Gradient propagation check (batch size 1)
        model.train()
        x_grad = torch.rand((1, 3, cfg.input_height, cfg.input_width), device=dev, dtype=torch.float32)
        target = torch.rand_like(x_grad)
        pred = model(x_grad)
        loss = torch.nn.functional.l1_loss(pred, target)
        model.zero_grad(set_to_none=True)
        loss.backward()
        grads_ok = any(
            p.grad is not None and torch.isfinite(p.grad).all().item() and p.grad.abs().sum().item() > 0
            for p in model.parameters()
        )
        checks.append({"device": dev, "gradient_propagation_ok": grads_ok})

    # Checkpoint save & reload verification inside a temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "arch_test.pt"
        src_model = SmokeNetLite(config=cfg)
        save_model_checkpoint(src_model, ckpt_path, trained=False)
        reloaded, meta = load_model_checkpoint(ckpt_path, device="cpu", expected_config=cfg)
        test_in = torch.rand((1, 3, cfg.input_height, cfg.input_width), dtype=torch.float32)
        src_model.eval()
        with torch.inference_mode():
            diff = float((src_model(test_in) - reloaded(test_in)).abs().max().item())
        serialization_ok = (diff < 1e-6) and (meta.get("trained") is False)

    return {
        "checks": checks,
        "serialization_roundtrip_ok": serialization_ok,
    }


def _benchmark_device(
    config: SmokeNetConfig,
    device: str,
    warmup_iters: int = 5,
    measure_iters: int = 20,
) -> Dict[str, Any]:
    """Measure genuine initialization, warm-up, latency, and memory on one device (batch=1)."""
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

    t0 = time.perf_counter()
    model = SmokeNetLite(config=config).to(device)
    model.eval()
    if device == "cuda":
        torch.cuda.synchronize()
    init_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    x = torch.rand((1, 3, config.input_height, config.input_width), device=device, dtype=torch.float32)

    # First inference latency (cold forward)
    with torch.inference_mode():
        t1 = time.perf_counter()
        _ = model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        first_ms = round((time.perf_counter() - t1) * 1000.0, 3)

    # Warm-up runs
    warmup_times: List[float] = []
    with torch.inference_mode():
        for _ in range(warmup_iters):
            tw = time.perf_counter()
            _ = model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            warmup_times.append((time.perf_counter() - tw) * 1000.0)

    # Measured runs
    latencies: List[float] = []
    with torch.inference_mode():
        for _ in range(measure_iters):
            tm = time.perf_counter()
            _ = model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - tm) * 1000.0)

    gpu_alloc_mb: Optional[float] = None
    gpu_reserved_mb: Optional[float] = None
    gpu_peak_alloc_mb: Optional[float] = None
    gpu_name: Optional[str] = None
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_alloc_mb = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 3)
        gpu_reserved_mb = round(torch.cuda.memory_reserved(0) / (1024 ** 2), 3)
        gpu_peak_alloc_mb = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 3)

    total_params, _, param_mb = count_model_parameters(model)
    return {
        "device": device,
        "device_name": gpu_name or "CPU",
        "batch_size": 1,
        "input_resolution": f"{config.input_width}x{config.input_height}",
        "parameter_count": total_params,
        "parameter_size_mb": param_mb,
        "model_init_ms": init_ms,
        "first_inference_ms": first_ms,
        "warmup_avg_ms": round(sum(warmup_times) / len(warmup_times), 3),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 3),
        "min_latency_ms": round(min(latencies), 3),
        "max_latency_ms": round(max(latencies), 3),
        "gpu_memory_allocated_mb": gpu_alloc_mb,
        "gpu_memory_reserved_mb": gpu_reserved_mb,
        "gpu_peak_memory_allocated_mb": gpu_peak_alloc_mb,
    }


def run_architecture_benchmark(
    config: Optional[SmokeNetConfig] = None,
    workspace_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run CPU and GTX 1650 GPU benchmarks + forward verification and save JSON report."""
    root = (workspace_root or Path(__file__).resolve().parent.parent).resolve()
    cfg = config or load_model_config()

    verification = verify_forward_passes(cfg)
    cpu_bench = _benchmark_device(cfg, device="cpu", warmup_iters=3, measure_iters=10)
    gpu_bench: Optional[Dict[str, Any]] = None
    if torch.cuda.is_available():
        gpu_bench = _benchmark_device(cfg, device="cuda", warmup_iters=5, measure_iters=30)

    report = {
        "label": "UNTRAINED MODEL ARCHITECTURE BENCHMARK",
        "disclaimer": (
            "Untrained architecture latency is measured on synthetic batch=1 tensors at 256x256 "
            "and does not represent final end-to-end application performance."
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": cfg.name,
        "forward_verification": verification,
        "cpu_benchmark": cpu_bench,
        "gpu_benchmark": gpu_bench,
    }

    out_path = root / "outputs" / "architecture" / "benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_architecture_benchmark()
    print(json.dumps(res, indent=2))
