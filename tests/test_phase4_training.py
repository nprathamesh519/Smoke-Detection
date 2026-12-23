"""Automated Phase 4 unit tests using small synthetic fixtures in tmp_path."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from models.cnn_model import SmokeNetLite
from models.model_config import SmokeNetConfig
from training.dataset_loader import (
    PairedAugmentation,
    PairedSmokeDataset,
    create_balanced_sampler,
    load_manifest_records,
)
from training.losses import CharbonnierLoss, CombinedRestorationLoss, SSIMLoss
from training.metrics import compute_mae, compute_mse, compute_psnr, compute_ssim, evaluate_batch_metrics
from training.train import train_one_epoch
from training.train_config import TrainingConfig, load_training_config
from training.training_utils import load_training_checkpoint, save_training_checkpoint


def _write_rgb_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_training_config_defaults_fp32() -> None:
    cfg = load_training_config()
    assert cfg.precision.mode == "fp32"
    assert cfg.precision.experimental_fp16 is False
    assert cfg.training.batch_size == 1
    assert cfg.training.gradient_accumulation_steps == 4
    assert cfg.loss.charbonnier_weight == pytest.approx(0.70)
    assert cfg.loss.ssim_weight == pytest.approx(0.30)


def test_dataset_loader_rgb_correspondence_and_balanced_sampler(tmp_path: Path) -> None:
    # Create 4 synthetic RESIDE pairs + 2 synthetic HCGAN pairs
    manifest = tmp_path / "processed_paired_manifest.csv"
    rows = []
    for i in range(4):
        in_rel = f"reside/hazy/r_{i}.png"
        tg_rel = f"reside/clear/r_{i}.png"
        arr = np.full((64, 64, 3), i * 30, dtype=np.uint8)
        _write_rgb_png(tmp_path / in_rel, arr)
        _write_rgb_png(tmp_path / tg_rel, arr + 10)
        rows.append(["r_" + str(i), "RESIDE_ITS", "train", in_rel, tg_rel, 64, 64])

    for i in range(2):
        in_rel = f"hcgan/hazy/h_{i}.png"
        tg_rel = f"hcgan/gt/h_{i}.png"
        arr = np.full((64, 64, 3), 100 + i * 20, dtype=np.uint8)
        _write_rgb_png(tmp_path / in_rel, arr)
        _write_rgb_png(tmp_path / tg_rel, arr + 15)
        rows.append(["h_" + str(i), "HCGAN_PAIRED", "train", in_rel, tg_rel, 64, 64])

    with manifest.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "dataset_name", "split", "processed_input_path", "processed_target_path", "width", "height"])
        w.writerows(rows)

    recs = load_manifest_records(manifest_path=manifest, workspace_root=tmp_path, split="train")
    assert len(recs) == 6

    ds = PairedSmokeDataset(recs, workspace_root=tmp_path, transform=None, expected_size=(64, 64))
    sample = ds[0]
    assert sample["input"].shape == (3, 64, 64)
    assert sample["target"].shape == (3, 64, 64)
    assert sample["input"].dtype == torch.float32
    assert 0.0 <= float(sample["input"].min()) <= float(sample["input"].max()) <= 1.0

    # Verify balanced sampler draws roughly 50/50 over 400 draws
    sampler = create_balanced_sampler(recs, reside_weight=0.5, hcgan_weight=0.5, num_samples=400, seed=42)
    drawn = Counter(recs[idx]["dataset_name"] for idx in sampler)
    assert 150 <= drawn["RESIDE_ITS"] <= 250
    assert 150 <= drawn["HCGAN_PAIRED"] <= 250


def test_paired_augmentation_identical_geometry() -> None:
    # Asymmetric gradient image so any mismatch in flip/rotation is immediately detectable
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:16, :16, 0] = 255
    img_a = Image.fromarray(arr, mode="RGB")
    img_b = Image.fromarray(arr.copy(), mode="RGB")

    aug = PairedAugmentation(enabled=True, horizontal_flip_prob=1.0, vertical_flip_prob=1.0, rotate90_prob=1.0, seed=42)
    out_a, out_b = aug(img_a, img_b)
    assert np.array_equal(np.asarray(out_a), np.asarray(out_b))


def test_losses_nan_guard_and_metrics() -> None:
    pred = torch.rand((2, 3, 64, 64), dtype=torch.float32)
    target = torch.rand((2, 3, 64, 64), dtype=torch.float32)

    l_char = CharbonnierLoss()(pred, target)
    l_ssim = SSIMLoss()(pred, target)
    assert float(l_char) > 0.0
    assert 0.0 <= float(l_ssim) <= 2.0

    comb = CombinedRestorationLoss(charbonnier_weight=0.70, ssim_weight=0.30)
    total, parts = comb(pred, target)
    assert float(total) == pytest.approx(0.70 * parts["charbonnier_loss"] + 0.30 * parts["ssim_loss"], rel=1e-5)

    # NaN loss raises FloatingPointError
    nan_pred = pred.clone()
    nan_pred[0, 0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        comb(nan_pred, target)

    # Metrics sanity
    assert compute_psnr(target, target) == 100.0
    assert compute_ssim(target, target) == pytest.approx(1.0, abs=1e-4)
    assert compute_mae(target, target) == pytest.approx(0.0, abs=1e-6)
    assert compute_mse(target, target) == pytest.approx(0.0, abs=1e-6)
    batch_m = evaluate_batch_metrics(pred, target, target)
    assert batch_m["enhanced_psnr"] >= batch_m["input_psnr"]


def test_optimizer_scheduler_gradient_and_checkpoint_resume_cpu(tmp_path: Path) -> None:
    cfg = TrainingConfig()
    cfg.training.epochs = 4
    cfg.training.gradient_accumulation_steps = 2
    model = SmokeNetLite(config=SmokeNetConfig(device_mode="cpu")).to("cpu")
    criterion = CombinedRestorationLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)

    # Tiny synthetic loader
    records = []
    for i in range(4):
        in_p = tmp_path / f"in_{i}.png"
        tg_p = tmp_path / f"tg_{i}.png"
        _write_rgb_png(in_p, np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
        _write_rgb_png(tg_p, np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))
        records.append(
            {
                "pair_id": f"p_{i}",
                "dataset_name": "HCGAN_PAIRED",
                "split": "train",
                "processed_input_path": f"in_{i}.png",
                "processed_target_path": f"tg_{i}.png",
            }
        )

    ds = PairedSmokeDataset(records, workspace_root=tmp_path, expected_size=(64, 64))
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False)

    w_before = next(model.parameters()).detach().clone()
    lr_before = optimizer.param_groups[0]["lr"]
    res = train_one_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        optimizer=optimizer,
        device=torch.device("cpu"),
        grad_accum_steps=2,
        max_grad_norm=1.0,
    )
    scheduler.step()
    assert res["optimizer_steps"] == 2
    assert not torch.equal(w_before, next(model.parameters()).detach())
    assert optimizer.param_groups[0]["lr"] < lr_before

    ckpt_path = tmp_path / "latest_checkpoint.pth"
    save_training_checkpoint(
        path=ckpt_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        best_validation_metric=0.25,
        training_config=cfg,
        loss_history=[res],
        dataset_manifest_hash="abc123",
        trained=False,
    )

    resumed_model = SmokeNetLite(config=SmokeNetConfig(device_mode="cpu")).to("cpu")
    resumed_opt = torch.optim.AdamW(resumed_model.parameters(), lr=cfg.training.learning_rate)
    resumed_sched = torch.optim.lr_scheduler.CosineAnnealingLR(resumed_opt, T_max=4)
    loaded = load_training_checkpoint(ckpt_path, model=resumed_model, optimizer=resumed_opt, scheduler=resumed_sched)
    assert loaded["epoch"] == 1
    assert loaded["best_validation_metric"] == pytest.approx(0.25)
    assert resumed_opt.param_groups[0]["lr"] == pytest.approx(optimizer.param_groups[0]["lr"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_gpu_training_step_fp32() -> None:
    device = torch.device("cuda")
    model = SmokeNetLite(config=SmokeNetConfig(device_mode="cuda")).to(device)
    criterion = CombinedRestorationLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    inp = torch.rand((1, 3, 256, 256), device=device, dtype=torch.float32)
    tgt = torch.rand((1, 3, 256, 256), device=device, dtype=torch.float32)
    pred = model(inp)
    loss, _ = criterion(pred, tgt)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
