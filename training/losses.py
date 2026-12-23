"""Numerically stable Charbonnier, L1, differentiable SSIM, and combined restoration losses."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    return kernel_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def ssim_score_tensor(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Compute differentiable batch mean SSIM on (B, C, H, W) tensors in [0, data_range]."""
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch in SSIM: pred={tuple(pred.shape)}, target={tuple(target.shape)}")
    if pred.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, C, H, W), got {pred.ndim}D")

    pred_f = pred.float()
    target_f = target.float()
    channels = pred_f.shape[1]
    eff_win = min(window_size, pred_f.shape[2], pred_f.shape[3])
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)

    window = _gaussian_window(eff_win, sigma, channels, pred_f.device, pred_f.dtype)
    pad = eff_win // 2

    mu1 = F.conv2d(pred_f, window, padding=pad, groups=channels)
    mu2 = F.conv2d(target_f, window, padding=pad, groups=channels)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = torch.clamp(F.conv2d(pred_f * pred_f, window, padding=pad, groups=channels) - mu1_sq, min=0.0)
    sigma2_sq = torch.clamp(F.conv2d(target_f * target_f, window, padding=pad, groups=channels) - mu2_sq, min=0.0)
    sigma12 = F.conv2d(pred_f * target_f, window, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / (denominator + 1e-12)
    return torch.clamp(ssim_map.mean(), min=-1.0, max=1.0)


class CharbonnierLoss(nn.Module):
    """Smooth robust L1-variant loss: mean(sqrt((pred - target)^2 + eps^2))."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")
        self.eps_sq = float(eps) ** 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred.float() - target.float()
        return torch.mean(torch.sqrt(diff * diff + self.eps_sq))


class L1Loss(nn.Module):
    """Mean absolute error pixel loss."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(pred.float(), target.float())


class SSIMLoss(nn.Module):
    """Differentiable structural similarity loss: 1 - SSIM(pred, target)."""

    def __init__(self, window_size: int = 11, sigma: float = 1.5, data_range: float = 1.0) -> None:
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.data_range = data_range

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ssim_val = ssim_score_tensor(
            pred,
            target,
            window_size=self.window_size,
            sigma=self.sigma,
            data_range=self.data_range,
        )
        return torch.clamp(1.0 - ssim_val, min=0.0, max=2.0)


class CombinedRestorationLoss(nn.Module):
    """Weighted combination of Charbonnier reconstruction loss and SSIM structural loss."""

    def __init__(
        self,
        charbonnier_weight: float = 0.70,
        ssim_weight: float = 0.30,
        charbonnier_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        if charbonnier_weight < 0 or ssim_weight < 0 or (charbonnier_weight + ssim_weight) <= 0:
            raise ValueError("Loss weights must be non-negative and sum to > 0.")
        self.charbonnier_weight = float(charbonnier_weight)
        self.ssim_weight = float(ssim_weight)
        self.charbonnier = CharbonnierLoss(eps=charbonnier_eps)
        self.ssim = SSIMLoss()
        self.l1 = L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        l_char = self.charbonnier(pred, target)
        l_ssim = self.ssim(pred, target)
        with torch.no_grad():
            l_l1 = self.l1(pred, target)

        total = self.charbonnier_weight * l_char + self.ssim_weight * l_ssim
        if not torch.isfinite(total):
            raise FloatingPointError(
                f"Non-finite loss detected: total={total.item()}, char={l_char.item()}, ssim={l_ssim.item()}"
            )

        components = {
            "total_loss": float(total.detach().item()),
            "charbonnier_loss": float(l_char.detach().item()),
            "ssim_loss": float(l_ssim.detach().item()),
            "l1_loss": float(l_l1.detach().item()),
        }
        return total, components
