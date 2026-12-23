"""Automated Phase 5 unit tests using small synthetic fixtures in tmp_path."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from evaluation.benchmark import run_inference_benchmarks
from evaluation.image_quality import inspect_prediction_quality
from evaluation.metrics import compute_pair_metrics, summarize_paired_records, validate_rgb_tensor
from evaluation.visual_analysis import generate_paired_comparison_sheet
from models.cnn_model import SmokeNetLite
from models.model_config import SmokeNetConfig
from training.dataset_loader import load_manifest_records
from training.train_config import TrainingConfig
from training.training_utils import load_training_checkpoint, save_training_checkpoint


def _save_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_metrics_rgb_validation_and_ranges() -> None:
    with pytest.raises(ValueError):
        validate_rgb_tensor(torch.rand((1, 1, 64, 64)))  # non-RGB
    with pytest.raises(ValueError):
        validate_rgb_tensor(torch.tensor([[[[float("nan")]] * 16] * 16] * 3).permute(2, 0, 1, 3)[:1])

    nan_t = torch.rand((1, 3, 32, 32))
    nan_t[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        validate_rgb_tensor(nan_t)

    inp = torch.full((1, 3, 64, 64), 0.3)
    tgt = torch.full((1, 3, 64, 64), 0.7)
    pred = torch.full((1, 3, 64, 64), 0.65)
    m = compute_pair_metrics(inp, pred, tgt)
    assert m["enhanced_psnr"] > m["input_psnr"]
    assert m["enhanced_mae"] < m["input_mae"]
    assert m["mae_reduction"] > 0.0
    assert -1.0 <= m["enhanced_ssim"] <= 1.0

    summary = summarize_paired_records([m])
    assert summary["total_pairs"] == 1
    assert summary["metrics"]["enhanced_psnr"]["mean"] == pytest.approx(m["enhanced_psnr"])


def test_failure_detection_nan_inf_black_white_dims() -> None:
    inp = torch.full((1, 3, 64, 64), 0.5)

    nan_out = inp.clone()
    nan_out[0, 0, 0, 0] = float("nan")
    q_nan = inspect_prediction_quality(inp, nan_out, expected_shape=(1, 3, 64, 64))
    assert q_nan["passed"] is False
    assert "NAN_VALUES" in q_nan["flags"]

    inf_out = inp.clone()
    inf_out[0, 0, 0, 0] = float("inf")
    q_inf = inspect_prediction_quality(inp, inf_out, expected_shape=(1, 3, 64, 64))
    assert q_inf["passed"] is False
    assert "INF_VALUES" in q_inf["flags"]

    black_out = torch.zeros((1, 3, 64, 64))
    q_blk = inspect_prediction_quality(inp, black_out, expected_shape=(1, 3, 64, 64))
    assert q_blk["passed"] is False
    assert "BLACK_IMAGE_OUTPUT" in q_blk["flags"]

    white_out = torch.ones((1, 3, 64, 64))
    q_wht = inspect_prediction_quality(inp, white_out, expected_shape=(1, 3, 64, 64))
    assert q_wht["passed"] is False
    assert "WHITE_IMAGE_OUTPUT" in q_wht["flags"]

    wrong_shape = torch.full((1, 3, 32, 32), 0.5)
    q_dim = inspect_prediction_quality(inp, wrong_shape, expected_shape=(1, 3, 64, 64))
    assert q_dim["passed"] is False
    assert any(f.startswith("DIMENSION_MISMATCH") for f in q_dim["flags"])


def test_test_and_validation_manifest_isolation() -> None:
    # Verify real Phase 2 manifest strictly isolates Fo-Haze test from train & validation
    manifest = Path("dataset/metadata/processed_paired_manifest.csv")
    if not manifest.is_file():
        pytest.skip("Processed manifest not present")

    train_recs = load_manifest_records(manifest_path=manifest, split="train")
    val_reside = load_manifest_records(manifest_path=manifest, split="validation", dataset_names=["RESIDE_ITS"])
    val_hcgan = load_manifest_records(manifest_path=manifest, split="validation", dataset_names=["HCGAN_PAIRED"])
    test_fo = load_manifest_records(manifest_path=manifest, split="test", dataset_names=["FO_HAZE_TEST"])

    assert len(val_reside) == 1400
    assert len(val_hcgan) == 44
    assert len(test_fo) == 200
    assert {r["dataset_name"] for r in train_recs} == {"RESIDE_ITS", "HCGAN_PAIRED"}
    assert "FO_HAZE_TEST" not in {r["dataset_name"] for r in train_recs}


def test_comparison_sheet_cpu_cuda_and_benchmark_validation(tmp_path: Path) -> None:
    # Create synthetic checkpoint & sample pair
    cfg = SmokeNetConfig(device_mode="cpu")
    model = SmokeNetLite(config=cfg).to("cpu")
    t_cfg = TrainingConfig()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2)
    ckpt = tmp_path / "best_model.pth"
    save_training_checkpoint(
        path=ckpt,
        model=model,
        optimizer=opt,
        scheduler=sched,
        epoch=1,
        best_validation_metric=0.1,
        training_config=t_cfg,
        loss_history=[],
        dataset_manifest_hash="synthetic",
        trained=True,
    )

    reloaded = SmokeNetLite(config=cfg).to("cpu")
    payload = load_training_checkpoint(ckpt, reloaded, map_location="cpu")
    assert payload["checkpoint_metadata"]["trained"] is True

    in_path = tmp_path / "in.png"
    tg_path = tmp_path / "tg.png"
    _save_png(in_path, np.full((64, 64, 3), 100, dtype=np.uint8))
    _save_png(tg_path, np.full((64, 64, 3), 150, dtype=np.uint8))

    rows = [
        {
            "pair_id": "syn_1",
            "dataset_name": "SYNTHETIC",
            "processed_input_path": "in.png",
            "processed_target_path": "tg.png",
            "input_psnr": 10.0,
            "enhanced_psnr": 15.0,
            "psnr_improvement": 5.0,
            "input_ssim": 0.5,
            "enhanced_ssim": 0.8,
            "ssim_improvement": 0.3,
        }
    ]
    sheet_path = tmp_path / "sheet.png"
    generate_paired_comparison_sheet(reloaded, rows, "SYNTHETIC", sheet_path, tmp_path, torch.device("cpu"))
    assert sheet_path.is_file() and sheet_path.stat().st_size > 0

    bench = run_inference_benchmarks(
        checkpoint_path=ckpt,
        resolutions=[(64, 64)],
        sample_image_paths=[(in_path, tg_path)],
        out_dir=tmp_path / "eval_out",
    )
    assert len(bench["cpu_benchmarks"]) == 1
    assert bench["cpu_benchmarks"][0]["avg_inference_ms"] > 0
    if torch.cuda.is_available():
        assert len(bench["gpu_benchmarks"]) == 1
        assert bench["gpu_benchmarks"][0]["gpu_peak_mb"] > 0
    assert (tmp_path / "eval_out" / "inference_benchmark.json").is_file()
    assert (tmp_path / "eval_out" / "inference_benchmark.md").is_file()
