"""Tests for SmokeNet-Lite initialization, invalid configs, residual output, and gradients."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from models.attention import ChannelAttention
from models.blocks import ConvBlock, DecoderBlock, DepthwiseSeparableConv, EncoderBlock, ResidualBlock
from models.cnn_model import SmokeNetLite
from models.inference import SmokeInferenceEngine
from models.model_config import SmokeNetConfig, load_model_config


def test_model_initialization_from_settings() -> None:
    cfg = load_model_config()
    model = SmokeNetLite(config=cfg)
    assert cfg.name == "SmokeNet-Lite"
    assert len(model.encoders) == len(cfg.encoder_channels)
    assert len(model.decoders) == len(cfg.encoder_channels)


def test_invalid_configuration_handling() -> None:
    with pytest.raises(ValueError):
        SmokeNetConfig(input_channels=1)
    with pytest.raises(ValueError):
        SmokeNetConfig(output_channels=1)
    with pytest.raises(ValueError):
        SmokeNetConfig(encoder_channels=[32, 64])
    with pytest.raises(ValueError):
        SmokeNetConfig(encoder_channels=[32, -8, 64, 128])
    with pytest.raises(ValueError):
        SmokeNetConfig(device_mode="tpu")
    with pytest.raises(ValueError):
        SmokeNetConfig(precision_mode="int8")
    with pytest.raises(ValueError):
        SmokeNetConfig(activation="gelu")


def test_residual_output_range_and_no_nan_inf() -> None:
    model = SmokeNetLite().eval()
    x = torch.rand((1, 3, 256, 256), dtype=torch.float32)
    with torch.inference_mode():
        out = model(x)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()
    assert float(out.min().item()) >= 0.0
    assert float(out.max().item()) <= 1.0


def test_gradient_propagation() -> None:
    model = SmokeNetLite().train()
    x = torch.rand((1, 3, 64, 64), dtype=torch.float32)
    target = torch.rand((1, 3, 64, 64), dtype=torch.float32)
    pred = model(x)
    loss = torch.nn.functional.l1_loss(pred, target)
    loss.backward()

    has_nonzero_grad = any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.parameters()
    )
    assert has_nonzero_grad is True


def test_modular_blocks_and_inference_engine() -> None:
    x = torch.rand((1, 32, 64, 64))
    assert ConvBlock(32, 32)(x).shape == (1, 32, 64, 64)
    assert DepthwiseSeparableConv(32, 64)(x).shape == (1, 64, 64, 64)
    assert ResidualBlock(32, 32)(x).shape == (1, 32, 64, 64)
    assert ChannelAttention(32)(x).shape == (1, 32, 64, 64)

    skip, down = EncoderBlock(32, 64)(x)
    assert skip.shape == (1, 64, 64, 64)
    assert down.shape == (1, 64, 32, 32)
    assert DecoderBlock(64, 64, 32)(down, skip).shape == (1, 32, 64, 64)

    # Inference engine requires allow_untrained=True when no checkpoint exists
    engine = SmokeInferenceEngine(config=SmokeNetConfig(device_mode="cpu"))
    fake_img = np.zeros((180, 320, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError):
        engine.infer_rgb(fake_img, allow_untrained=False)

    res = engine.infer_rgb(fake_img, allow_untrained=True)
    assert res.image.shape == (180, 320, 3)
    assert res.trained is False
