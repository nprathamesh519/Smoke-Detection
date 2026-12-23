"""Tests for SmokeNet-Lite input validation, shape preservation, RGB channels, and odd dims."""

from __future__ import annotations

import pytest
import torch

from models.cnn_model import SmokeNetLite
from models.model_config import SmokeNetConfig


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("height,width", [(256, 256), (128, 192), (255, 255), (127, 193)])
def test_output_shape_preservation_and_odd_dimensions(batch_size: int, height: int, width: int) -> None:
    model = SmokeNetLite(config=SmokeNetConfig(device_mode="cpu")).eval()
    x = torch.rand((batch_size, 3, height, width), dtype=torch.float32)
    with torch.inference_mode():
        out = model(x)
    assert out.shape == (batch_size, 3, height, width)
    assert out.shape[1] == 3


def test_input_shape_validation() -> None:
    model = SmokeNetLite().eval()
    with pytest.raises(ValueError):
        model(torch.rand((3, 256, 256)))  # 3D instead of 4D
    with pytest.raises(ValueError):
        model(torch.rand((1, 1, 256, 256)))  # Grayscale instead of 3-channel RGB
    with pytest.raises(ValueError):
        model(torch.rand((1, 3, 8, 8)))  # Below minimum 16x16 spatial size
