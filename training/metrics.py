"""Image restoration evaluation metrics: PSNR, SSIM, MAE, MSE."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from training.losses import ssim_score_tensor


def compute_mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean Squared Error over [0, 1] RGB tensors."""
    with torch.no_grad():
        val = F.mse_loss(pred.float(), target.float()).item()
    return float(val)


def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean Absolute Error over [0, 1] RGB tensors."""
    with torch.no_grad():
        val = F.l1_loss(pred.float(), target.float()).item()
    return float(val)


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Peak Signal-to-Noise Ratio (dB) over [0, data_range] RGB tensors."""
    with torch.no_grad():
        pred_c = torch.clamp(pred.float(), 0.0, data_range)
        target_c = torch.clamp(target.float(), 0.0, data_range)
        mse = F.mse_loss(pred_c, target_c, reduction="mean").item()
        if mse <= 1e-12:
            return 100.0
        import math

        return float(10.0 * math.log10((data_range ** 2) / mse))


def compute_ssim(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Structural Similarity Index over [0, data_range] RGB tensors."""
    with torch.no_grad():
        pred_c = torch.clamp(pred.float(), 0.0, data_range)
        target_c = torch.clamp(target.float(), 0.0, data_range)
        return float(ssim_score_tensor(pred_c, target_c, data_range=data_range).item())


def evaluate_batch_metrics(
    hazy_input: torch.Tensor,
    enhanced_pred: torch.Tensor,
    clear_target: torch.Tensor,
) -> Dict[str, float]:
    """Compare both raw hazy input and enhanced output against clear ground truth."""
    return {
        "input_psnr": compute_psnr(hazy_input, clear_target),
        "enhanced_psnr": compute_psnr(enhanced_pred, clear_target),
        "input_ssim": compute_ssim(hazy_input, clear_target),
        "enhanced_ssim": compute_ssim(enhanced_pred, clear_target),
        "input_mae": compute_mae(hazy_input, clear_target),
        "enhanced_mae": compute_mae(enhanced_pred, clear_target),
        "input_mse": compute_mse(hazy_input, clear_target),
        "enhanced_mse": compute_mse(enhanced_pred, clear_target),
    }
