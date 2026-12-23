"""SmokeNet-Lite: Lightweight residual encoder-decoder CNN for smoke/haze restoration."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import ConvBlock, DecoderBlock, EncoderBlock, ResidualBlock
from models.model_config import SmokeNetConfig
from utils.model_utils import count_model_parameters, initialize_weights


class SmokeNetLite(nn.Module):
    """Lightweight residual encoder-decoder CNN with skip connections (UNTRAINED in Phase 3).

    Input tensor:  (B, 3, H, W) RGB image
    Output tensor: (B, 3, H, W) enhanced RGB image clamped to [0, 1]
    """

    ARCHITECTURE_VERSION = "1.0.0"

    def __init__(self, config: Optional[SmokeNetConfig] = None) -> None:
        super().__init__()
        self.config = config or SmokeNetConfig()
        channels = self.config.effective_channels()
        self.stage_channels: List[int] = channels
        self._pad_divisor: int = 2 ** len(channels)

        # Input stem: (B, 3, H, W) -> (B, c0, H, W)
        self.stem = ConvBlock(
            in_channels=self.config.input_channels,
            out_channels=channels[0],
            kernel_size=3,
            stride=1,
            padding=1,
            norm_groups=self.config.norm_groups,
            activation=self.config.activation,
        )

        # Encoder stages
        self.encoders = nn.ModuleList()
        in_ch = channels[0]
        for out_ch in channels:
            self.encoders.append(
                EncoderBlock(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    num_residual_blocks=1,
                    use_depthwise_separable=self.config.use_depthwise_separable,
                    attention_enabled=self.config.attention_enabled,
                    norm_groups=self.config.norm_groups,
                    activation=self.config.activation,
                    downsample=True,
                )
            )
            in_ch = out_ch

        # Bottleneck residual stack
        bottleneck_ch = channels[-1]
        bottleneck_blocks = 1 if self.config.lightweight_mode else self.config.residual_blocks
        self.bottleneck = nn.Sequential(
            *[
                ResidualBlock(
                    in_channels=bottleneck_ch,
                    out_channels=bottleneck_ch,
                    use_depthwise_separable=self.config.use_depthwise_separable,
                    attention_enabled=self.config.attention_enabled,
                    norm_groups=self.config.norm_groups,
                    activation=self.config.activation,
                )
                for _ in range(bottleneck_blocks)
            ]
        )

        # Decoder stages mirroring encoder in reverse with skip connections
        self.decoders = nn.ModuleList()
        dec_in = bottleneck_ch
        for skip_ch in reversed(channels):
            self.decoders.append(
                DecoderBlock(
                    in_channels=dec_in,
                    skip_channels=skip_ch,
                    out_channels=skip_ch,
                    num_residual_blocks=1,
                    use_depthwise_separable=self.config.use_depthwise_separable,
                    attention_enabled=self.config.attention_enabled,
                    norm_groups=self.config.norm_groups,
                    activation=self.config.activation,
                )
            )
            dec_in = skip_ch

        # Residual RGB prediction head: (B, c0, H, W) -> (B, 3, H, W)
        self.output_head = nn.Sequential(
            ConvBlock(
                in_channels=channels[0],
                out_channels=channels[0],
                kernel_size=3,
                stride=1,
                padding=1,
                norm_groups=self.config.norm_groups,
                activation=self.config.activation,
            ),
            nn.Conv2d(channels[0], self.config.output_channels, kernel_size=3, stride=1, padding=1),
        )

        initialize_weights(self)

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 4:
            raise ValueError(
                f"Expected 4D input tensor (B, C, H, W), got {x.ndim}D shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.config.input_channels:
            raise ValueError(
                f"Expected {self.config.input_channels} RGB channels, got {x.shape[1]}."
            )
        if x.shape[2] < 16 or x.shape[3] < 16:
            raise ValueError(
                f"Input spatial dimensions must be at least 16x16, got {tuple(x.shape[2:])}."
            )

    def _pad_to_divisor(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        _, _, h, w = x.shape
        pad_h = (self._pad_divisor - (h % self._pad_divisor)) % self._pad_divisor
        pad_w = (self._pad_divisor - (w % self._pad_divisor)) % self._pad_divisor
        if pad_h == 0 and pad_w == 0:
            return x, h, w
        mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
        padded = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        return padded, h, w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input(x)
        x_in, orig_h, orig_w = self._pad_to_divisor(x)

        feat = self.stem(x_in)
        skips: List[torch.Tensor] = []
        for encoder in self.encoders:
            skip, feat = encoder(feat)
            skips.append(skip)

        feat = self.bottleneck(feat)

        for decoder, skip in zip(self.decoders, reversed(skips)):
            feat = decoder(feat, skip)

        residual = self.output_head(feat)
        residual = residual[:, :, :orig_h, :orig_w]

        if self.config.residual_output:
            return torch.clamp(x + residual, 0.0, 1.0)
        return torch.sigmoid(residual)

    def parameter_summary(self) -> Dict[str, float | int]:
        total, trainable, size_mb = count_model_parameters(self)
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "parameter_size_mb": size_mb,
        }


# Backwards-compatible alias for Phase 1 imports
SmokeEnhancementCNN = SmokeNetLite
