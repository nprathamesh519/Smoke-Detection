"""Automated image quality failure and artifact detection checks."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch


def _total_variation(tensor: torch.Tensor) -> float:
    dx = torch.abs(tensor[:, :, :, 1:] - tensor[:, :, :, :-1]).mean()
    dy = torch.abs(tensor[:, :, 1:, :] - tensor[:, :, :-1, :]).mean()
    return float((dx + dy).item())


def inspect_prediction_quality(
    input_tensor: torch.Tensor,
    pred_tensor: torch.Tensor,
    expected_shape: Optional[Tuple[int, ...]] = None,
    psnr_improvement: Optional[float] = None,
) -> Dict[str, Any]:
    """Inspect a single (1, 3, H, W) output tensor for quality failures without suppressing negatives."""
    flags: List[str] = []

    if expected_shape is not None and tuple(pred_tensor.shape) != tuple(expected_shape):
        flags.append(f"DIMENSION_MISMATCH:{tuple(pred_tensor.shape)}!={tuple(expected_shape)}")

    if torch.isnan(pred_tensor).any():
        flags.append("NAN_VALUES")
    if torch.isinf(pred_tensor).any():
        flags.append("INF_VALUES")

    if "NAN_VALUES" in flags or "INF_VALUES" in flags:
        return {
            "passed": False,
            "flags": flags,
            "mean_brightness": None,
            "brightness_delta": None,
            "max_channel_shift": None,
        }

    p_min = float(pred_tensor.min().item())
    p_max = float(pred_tensor.max().item())
    if p_min < -1e-5 or p_max > 1.0 + 1e-5:
        flags.append(f"UNEXPECTED_RANGE:[{p_min:.4f},{p_max:.4f}]")

    p_mean = float(pred_tensor.mean().item())
    p_std = float(pred_tensor.std().item())
    in_mean = float(input_tensor.mean().item())

    if p_mean < 0.02 and p_std < 0.01:
        flags.append("BLACK_IMAGE_OUTPUT")
    if p_mean > 0.98 and p_std < 0.01:
        flags.append("WHITE_IMAGE_OUTPUT")

    brightness_delta = abs(p_mean - in_mean)
    if brightness_delta > 0.35:
        flags.append(f"EXCESSIVE_BRIGHTNESS_SHIFT:{brightness_delta:.3f}")

    # Per-channel mean shift between input and prediction
    in_ch_means = input_tensor.mean(dim=(0, 2, 3))
    pred_ch_means = pred_tensor.mean(dim=(0, 2, 3))
    max_ch_shift = float(torch.abs(pred_ch_means - in_ch_means).max().item())
    if max_ch_shift > 0.35:
        flags.append(f"SEVERE_COLOR_SHIFT:{max_ch_shift:.3f}")

    # Extreme high-frequency noise/artifact spike check
    in_tv = max(1e-5, _total_variation(input_tensor))
    pred_tv = _total_variation(pred_tensor)
    tv_ratio = pred_tv / in_tv
    if tv_ratio > 5.0 and pred_tv > 0.15:
        flags.append(f"SEVERE_ARTIFACT_TV_RATIO:{tv_ratio:.2f}")

    if psnr_improvement is not None and psnr_improvement < 0.0:
        flags.append(f"NEGATIVE_PSNR_IMPROVEMENT:{psnr_improvement:.3f}")

    has_critical = any(
        not f.startswith("NEGATIVE_PSNR_IMPROVEMENT") for f in flags
    )
    return {
        "passed": not has_critical,
        "flags": flags,
        "mean_brightness": round(p_mean, 5),
        "brightness_delta": round(brightness_delta, 5),
        "max_channel_shift": round(max_ch_shift, 5),
        "tv_ratio": round(tv_ratio, 4),
    }
