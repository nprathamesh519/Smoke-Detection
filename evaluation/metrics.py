"""Consistent RGB image quality metrics and statistical distribution summaries."""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Sequence

import torch

from training.metrics import compute_mae, compute_mse, compute_psnr, compute_ssim


def validate_rgb_tensor(tensor: torch.Tensor, name: str = "tensor") -> None:
    """Validate (B, 3, H, W) float tensor range and finiteness."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim != 4 or tensor.shape[1] != 3:
        raise ValueError(f"{name} must have shape (B, 3, H, W), got {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains NaN or Inf values.")


def compute_pair_metrics(
    hazy_input: torch.Tensor,
    enhanced_pred: torch.Tensor,
    clear_target: torch.Tensor,
    data_range: float = 1.0,
) -> Dict[str, float]:
    """Compute genuine input-vs-target and enhanced-vs-target restoration metrics."""
    validate_rgb_tensor(hazy_input, "hazy_input")
    validate_rgb_tensor(enhanced_pred, "enhanced_pred")
    validate_rgb_tensor(clear_target, "clear_target")

    if hazy_input.shape != clear_target.shape or enhanced_pred.shape != clear_target.shape:
        raise ValueError(
            f"Dimension mismatch: input={tuple(hazy_input.shape)}, "
            f"pred={tuple(enhanced_pred.shape)}, target={tuple(clear_target.shape)}"
        )

    in_psnr = compute_psnr(hazy_input, clear_target, data_range=data_range)
    en_psnr = compute_psnr(enhanced_pred, clear_target, data_range=data_range)
    in_ssim = compute_ssim(hazy_input, clear_target, data_range=data_range)
    en_ssim = compute_ssim(enhanced_pred, clear_target, data_range=data_range)
    in_mae = compute_mae(hazy_input, clear_target)
    en_mae = compute_mae(enhanced_pred, clear_target)
    in_mse = compute_mse(hazy_input, clear_target)
    en_mse = compute_mse(enhanced_pred, clear_target)

    return {
        "input_psnr": round(in_psnr, 6),
        "enhanced_psnr": round(en_psnr, 6),
        "psnr_improvement": round(en_psnr - in_psnr, 6),
        "input_ssim": round(in_ssim, 6),
        "enhanced_ssim": round(en_ssim, 6),
        "ssim_improvement": round(en_ssim - in_ssim, 6),
        "input_mae": round(in_mae, 6),
        "enhanced_mae": round(en_mae, 6),
        "mae_reduction": round(in_mae - en_mae, 6),
        "input_mse": round(in_mse, 6),
        "enhanced_mse": round(en_mse, 6),
    }


def compute_distribution_stats(values: Sequence[float]) -> Dict[str, Any]:
    """Compute mean, median, std, min, and max for a sequence of metric values."""
    vals = [float(v) for v in values]
    if not vals:
        return {"count": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    std_val = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "count": len(vals),
        "mean": round(statistics.mean(vals), 6),
        "median": round(statistics.median(vals), 6),
        "std": round(std_val, 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def summarize_paired_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate summary statistics across per-image metric rows."""
    keys = [
        "input_psnr",
        "enhanced_psnr",
        "psnr_improvement",
        "input_ssim",
        "enhanced_ssim",
        "ssim_improvement",
        "input_mae",
        "enhanced_mae",
        "mae_reduction",
        "input_mse",
        "enhanced_mse",
    ]
    summary: Dict[str, Any] = {
        "total_pairs": len(records),
        "negative_psnr_improvement_count": sum(1 for r in records if float(r["psnr_improvement"]) < 0.0),
        "negative_ssim_improvement_count": sum(1 for r in records if float(r["ssim_improvement"]) < 0.0),
        "metrics": {},
    }
    for k in keys:
        summary["metrics"][k] = compute_distribution_stats([float(r[k]) for r in records])
    return summary
