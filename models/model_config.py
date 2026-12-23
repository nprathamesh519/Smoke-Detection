"""Validated configuration schema for SmokeNet-Lite architecture."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

from backend.config import load_settings


class SmokeNetConfig(BaseModel):
    """Architecture, device, and precision settings for SmokeNet-Lite."""

    name: str = "SmokeNet-Lite"
    input_channels: int = Field(default=3)
    output_channels: int = Field(default=3)
    input_width: int = Field(default=256, ge=16, le=2048)
    input_height: int = Field(default=256, ge=16, le=2048)
    encoder_channels: List[int] = Field(default_factory=lambda: [32, 64, 128, 192])
    residual_blocks: int = Field(default=2, ge=1, le=8)
    attention_enabled: bool = True
    residual_output: bool = True
    use_depthwise_separable: bool = True
    norm_groups: int = Field(default=8, ge=1, le=32)
    activation: str = "silu"
    lightweight_mode: bool = False
    device_mode: str = "auto"
    precision_mode: str = "auto"

    @field_validator("input_channels", "output_channels")
    @classmethod
    def _validate_rgb_channels(cls, value: int) -> int:
        if value != 3:
            raise ValueError(f"SmokeNet-Lite requires 3 RGB channels, got {value}.")
        return value

    @field_validator("encoder_channels")
    @classmethod
    def _validate_encoder_channels(cls, channels: List[int]) -> List[int]:
        if len(channels) not in (3, 4):
            raise ValueError(
                f"encoder_channels must have 3 or 4 stages, got {len(channels)}: {channels}"
            )
        if any(c <= 0 for c in channels):
            raise ValueError(f"All encoder channel counts must be positive, got {channels}")
        return channels

    @field_validator("activation")
    @classmethod
    def _validate_activation(cls, act: str) -> str:
        norm = act.strip().lower()
        if norm not in ("silu", "relu"):
            raise ValueError(f"Unsupported activation '{act}'. Choose 'silu' or 'relu'.")
        return norm

    @field_validator("device_mode")
    @classmethod
    def _validate_device_mode(cls, mode: str) -> str:
        norm = mode.strip().lower()
        if norm not in ("auto", "cuda", "cpu"):
            raise ValueError(f"Invalid device_mode '{mode}'. Choose 'auto', 'cuda', or 'cpu'.")
        return norm

    @field_validator("precision_mode")
    @classmethod
    def _validate_precision_mode(cls, mode: str) -> str:
        norm = mode.strip().lower()
        if norm not in ("auto", "fp32", "fp16"):
            raise ValueError(f"Invalid precision_mode '{mode}'. Choose 'auto', 'fp32', or 'fp16'.")
        return norm

    def effective_channels(self) -> List[int]:
        """Return stage channels, optionally slimmed when lightweight_mode is enabled."""
        if not self.lightweight_mode:
            return list(self.encoder_channels)
        return [max(16, (c * 3) // 4) for c in self.encoder_channels]

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


def load_model_config(config_path: Optional[str | Path] = None) -> SmokeNetConfig:
    """Load SmokeNetConfig from config/settings.yaml."""
    settings = load_settings(config_path=config_path)
    m = settings.model
    return SmokeNetConfig(
        name=m.name,
        input_channels=m.input_channels,
        output_channels=m.output_channels,
        input_width=m.input_width,
        input_height=m.input_height,
        encoder_channels=list(m.encoder_channels),
        residual_blocks=m.residual_blocks,
        attention_enabled=m.attention_enabled,
        residual_output=m.residual_output,
        use_depthwise_separable=m.use_depthwise_separable,
        device_mode=m.device,
        precision_mode=m.precision,
    )
