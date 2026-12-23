"""Tests for SmokeNet-Lite CPU fallback and CUDA execution when available."""

from __future__ import annotations

import pytest
import torch

from models.cnn_model import SmokeNetLite
from models.inference import SmokeInferenceEngine
from models.model_config import SmokeNetConfig


def test_cpu_execution_batch1_and_batch2() -> None:
    model = SmokeNetLite(config=SmokeNetConfig(device_mode="cpu")).to("cpu").eval()
    for b in (1, 2):
        x = torch.rand((b, 3, 128, 128), device="cpu")
        with torch.inference_mode():
            out = model(x)
        assert out.device.type == "cpu"
        assert out.shape == (b, 3, 128, 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_execution_and_fp16_safety() -> None:
    cfg = SmokeNetConfig(device_mode="cuda", precision_mode="auto")
    model = SmokeNetLite(config=cfg).to("cuda").eval()
    x = torch.rand((1, 3, 256, 256), device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        out = model(x)
    assert out.device.type == "cuda"
    assert out.shape == (1, 3, 256, 256)
    assert not torch.isnan(out).any()

    engine = SmokeInferenceEngine(config=cfg)
    import numpy as np

    frame = np.random.randint(0, 255, size=(256, 256, 3), dtype=np.uint8)
    res = engine.infer_rgb(frame, allow_untrained=True)
    assert res.device == "cuda"
    assert res.image.shape == (256, 256, 3)
