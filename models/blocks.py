"""Modular CNN building blocks compatible with batch size 1 and 4 GB GPU VRAM."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.attention import ChannelAttention


def make_group_norm(channels: int, desired_groups: int = 8) -> nn.GroupNorm:
    """Create GroupNorm with largest divisor <= desired_groups (safe for batch size 1)."""
    groups = math.gcd(channels, desired_groups)
    if groups == 0:
        groups = 1
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(num_groups=groups, num_channels=channels)


def make_activation(name: str = "silu") -> nn.Module:
    norm = name.strip().lower()
    if norm == "relu":
        return nn.ReLU(inplace=True)
    if norm == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError(f"Unsupported activation '{name}'")


class ConvBlock(nn.Module):
    """Standard 2D convolution + GroupNorm + activation.

    Input shape:  (B, in_channels, H, W)
    Output shape: (B, out_channels, H', W')
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        norm_groups: int = 8,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            make_group_norm(out_channels, norm_groups),
            make_activation(activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseSeparableConv(nn.Module):
    """Depthwise spatial conv followed by 1x1 pointwise conv + GroupNorm + activation.

    Input shape:  (B, in_channels, H, W)
    Output shape: (B, out_channels, H', W')
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        norm_groups: int = 8,
        activation: str = "silu",
        use_activation: bool = True,
    ) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=in_channels,
                bias=False,
            ),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            make_group_norm(out_channels, norm_groups),
        ]
        if use_activation:
            layers.append(make_activation(activation))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    """Lightweight residual feature block with optional depthwise separable conv and channel attention.

    Input shape:  (B, in_channels, H, W)
    Output shape: (B, out_channels, H, W)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        use_depthwise_separable: bool = True,
        attention_enabled: bool = True,
        norm_groups: int = 8,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        out_ch = out_channels or in_channels
        conv_cls = DepthwiseSeparableConv if use_depthwise_separable else ConvBlock

        self.conv1 = conv_cls(
            in_channels,
            out_ch,
            kernel_size=3,
            stride=1,
            padding=1,
            norm_groups=norm_groups,
            activation=activation,
        )
        if use_depthwise_separable:
            self.conv2 = DepthwiseSeparableConv(
                out_ch,
                out_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                norm_groups=norm_groups,
                activation=activation,
                use_activation=False,
            )
        else:
            self.conv2 = nn.Sequential(
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                make_group_norm(out_ch, norm_groups),
            )

        self.attention = ChannelAttention(out_ch) if attention_enabled else nn.Identity()
        self.shortcut = (
            nn.Conv2d(in_channels, out_ch, kernel_size=1, bias=False)
            if in_channels != out_ch
            else nn.Identity()
        )
        self.out_act = make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.attention(out)
        return self.out_act(out + residual)


class EncoderBlock(nn.Module):
    """Encoder stage returning (skip_features, downsampled_features).

    Input shape:  (B, in_channels, H, W)
    Output skip:  (B, out_channels, H, W)
    Output down:  (B, out_channels, H // 2, W // 2)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_residual_blocks: int = 1,
        use_depthwise_separable: bool = True,
        attention_enabled: bool = True,
        norm_groups: int = 8,
        activation: str = "silu",
        downsample: bool = True,
    ) -> None:
        super().__init__()
        blocks = [
            ResidualBlock(
                in_channels=in_channels if i == 0 else out_channels,
                out_channels=out_channels,
                use_depthwise_separable=use_depthwise_separable,
                attention_enabled=attention_enabled,
                norm_groups=norm_groups,
                activation=activation,
            )
            for i in range(max(1, num_residual_blocks))
        ]
        self.features = nn.Sequential(*blocks)
        if downsample:
            self.downsample = ConvBlock(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                norm_groups=norm_groups,
                activation=activation,
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        skip = self.features(x)
        down = self.downsample(skip) if self.downsample is not None else skip
        return skip, down


class DecoderBlock(nn.Module):
    """Bilinear upsampling + skip fusion + lightweight residual refinement.

    Input x:      (B, in_channels, H, W)
    Input skip:   (B, skip_channels, H_skip, W_skip)
    Output shape: (B, out_channels, H_skip, W_skip)
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        num_residual_blocks: int = 1,
        use_depthwise_separable: bool = True,
        attention_enabled: bool = True,
        norm_groups: int = 8,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=1, bias=False),
            make_group_norm(out_channels, norm_groups),
            make_activation(activation),
        )
        self.refine = nn.Sequential(
            *[
                ResidualBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    use_depthwise_separable=use_depthwise_separable,
                    attention_enabled=attention_enabled,
                    norm_groups=norm_groups,
                    activation=activation,
                )
                for _ in range(max(1, num_residual_blocks))
            ]
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        upsampled = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fuse(torch.cat([upsampled, skip], dim=1))
        return self.refine(fused)
