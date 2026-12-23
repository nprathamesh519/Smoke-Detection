"""Tests for SmokeNet-Lite checkpoint serialization, reload, and compatibility checks."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from models.cnn_model import SmokeNetLite
from models.model_config import SmokeNetConfig
from utils.model_utils import (
    REQUIRED_CHECKPOINT_KEYS,
    load_model_checkpoint,
    save_model_checkpoint,
)


def test_checkpoint_serialization_and_reload(tmp_path: Path) -> None:
    cfg = SmokeNetConfig(device_mode="cpu")
    model = SmokeNetLite(config=cfg).eval()
    ckpt_path = tmp_path / "test_smokenet.pt"

    save_model_checkpoint(model, ckpt_path, trained=False, metadata={"phase": "3-test"})
    assert ckpt_path.is_file()

    raw_payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    for key in REQUIRED_CHECKPOINT_KEYS:
        assert key in raw_payload
    assert raw_payload["checkpoint_metadata"]["trained"] is False

    reloaded, meta = load_model_checkpoint(ckpt_path, device="cpu", expected_config=cfg)
    assert meta["trained"] is False

    x = torch.rand((1, 3, 256, 256), dtype=torch.float32)
    with torch.inference_mode():
        diff = float((model(x) - reloaded(x)).abs().max().item())
    assert diff < 1e-6


def test_incompatible_checkpoint_rejected(tmp_path: Path) -> None:
    cfg = SmokeNetConfig(encoder_channels=[32, 64, 128, 192])
    model = SmokeNetLite(config=cfg)
    ckpt_path = tmp_path / "mismatch.pt"
    save_model_checkpoint(model, ckpt_path, trained=False)

    other_cfg = SmokeNetConfig(encoder_channels=[16, 32, 64, 128])
    with pytest.raises(ValueError):
        load_model_checkpoint(ckpt_path, device="cpu", expected_config=other_cfg)

    bad_path = tmp_path / "bad_payload.pt"
    torch.save({"model_state_dict": {}, "model_config": {"input_channels": 1, "output_channels": 3}}, bad_path)
    with pytest.raises(ValueError):
        load_model_checkpoint(bad_path, device="cpu")
