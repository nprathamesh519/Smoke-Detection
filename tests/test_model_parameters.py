"""Tests for SmokeNet-Lite parameter counts, lightweight mode, and 4 GB VRAM budget."""

from __future__ import annotations

from models.cnn_model import SmokeNetLite
from models.model_config import SmokeNetConfig
from utils.model_utils import count_model_parameters


def test_parameter_counts_and_lightweight_mode() -> None:
    std_model = SmokeNetLite(config=SmokeNetConfig(lightweight_mode=False))
    lite_model = SmokeNetLite(config=SmokeNetConfig(lightweight_mode=True))

    std_total, std_train, std_mb = count_model_parameters(std_model)
    lite_total, lite_train, lite_mb = count_model_parameters(lite_model)

    assert std_total == std_train
    assert lite_total == lite_train
    assert std_total > 0
    assert lite_total < std_total
    # Lightweight for 4 GB VRAM (< 15 MB weights)
    assert std_mb < 15.0
    assert lite_mb < std_mb
