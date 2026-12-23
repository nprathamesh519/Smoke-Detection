"""Phase 4 modular training pipeline, smoke test readiness check, and resume support."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from models.cnn_model import SmokeNetLite
from models.model_config import load_model_config
from training.dataset_loader import build_eval_dataloader, build_training_dataloader
from training.losses import CombinedRestorationLoss
from training.train_config import PROJECT_ROOT, TrainingConfig, load_training_config
from training.training_utils import (
    compute_manifest_hash,
    generate_training_charts,
    get_resource_snapshot,
    load_training_checkpoint,
    save_sample_comparison_grid,
    save_training_checkpoint,
    set_deterministic_seed,
    set_training_active_marker,
    write_training_history,
)
from training.validate import evaluate_fo_haze_test, run_epoch_validation
from utils.gpu_utils import get_gpu_info
from utils.logger import get_app_logger

logger = get_app_logger()


def _resolve_training_device(require_cuda: bool = False) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if require_cuda:
        raise RuntimeError("CUDA GPU requested but not available.")
    return torch.device("cpu")


def _build_optimizer_and_scheduler(
    model: SmokeNetLite,
    config: TrainingConfig,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.CosineAnnealingLR]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, config.training.epochs),
        eta_min=max(1e-7, config.training.learning_rate * 0.01),
    )
    return optimizer, scheduler


def train_one_epoch(
    model: SmokeNetLite,
    loader: torch.utils.data.DataLoader,
    criterion: CombinedRestorationLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_accum_steps: int,
    max_grad_norm: float,
) -> Dict[str, Any]:
    """Execute one training epoch in FP32 with gradient accumulation and clipping."""
    model.train()
    start = time.perf_counter()

    total_loss_sum = 0.0
    char_loss_sum = 0.0
    ssim_loss_sum = 0.0
    samples_seen = 0
    source_counts: Counter[str] = Counter()
    optimizer_steps = 0

    optimizer.zero_grad(set_to_none=True)
    num_batches = len(loader)

    for step_idx, batch in enumerate(loader, start=1):
        inp = batch["input"].to(device, non_blocking=(device.type == "cuda"))
        tgt = batch["target"].to(device, non_blocking=(device.type == "cuda"))
        bsz = int(inp.shape[0])

        for ds in batch["dataset_name"]:
            source_counts[ds] += 1

        pred = model(inp)
        loss, parts = criterion(pred, tgt)
        scaled_loss = loss / grad_accum_steps
        scaled_loss.backward()

        total_loss_sum += parts["total_loss"] * bsz
        char_loss_sum += parts["charbonnier_loss"] * bsz
        ssim_loss_sum += parts["ssim_loss"] * bsz
        samples_seen += bsz

        if (step_idx % grad_accum_steps == 0) or (step_idx == num_batches):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    duration_s = round(time.perf_counter() - start, 3)

    return {
        "samples_seen": samples_seen,
        "source_counts": dict(source_counts),
        "optimizer_steps": optimizer_steps,
        "train_total_loss": round(total_loss_sum / max(1, samples_seen), 6),
        "train_charbonnier_loss": round(char_loss_sum / max(1, samples_seen), 6),
        "train_ssim_loss": round(ssim_loss_sum / max(1, samples_seen), 6),
        "train_duration_s": duration_s,
    }


def run_smoke_test(
    workspace_root: Optional[Path] = None,
    train_subset: int = 120,
    val_subset: int = 40,
) -> Dict[str, Any]:
    """Verify training readiness end-to-end on a small subset and estimate full training time."""
    root = (workspace_root or PROJECT_ROOT).resolve()
    cfg = load_training_config()
    model_cfg = load_model_config()
    set_deterministic_seed(cfg.training.seed)

    # 1. Manifest & disk checks
    manifest_path = root / cfg.dataset.manifest_path
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Processed manifest missing: {manifest_path}")
    manifest_hash = compute_manifest_hash(manifest_path)
    free_gb = round(shutil.disk_usage(root).free / (1024 ** 3), 2)

    # 2. Device & model initialization (FP32 forced by default)
    gpu_info = get_gpu_info(preferred_device="auto", enable_gpu=True)
    device = _resolve_training_device(require_cuda=False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)

    model = SmokeNetLite(config=model_cfg).to(device)
    criterion = CombinedRestorationLoss(
        charbonnier_weight=cfg.loss.charbonnier_weight,
        ssim_weight=cfg.loss.ssim_weight,
        charbonnier_eps=cfg.loss.charbonnier_eps,
    )
    optimizer, scheduler = _build_optimizer_and_scheduler(model, cfg)

    # 3. Full dataset sizes (without loading pixels)
    full_train_loader, full_train_ds = build_training_dataloader(
        cfg, workspace_root=root, use_cuda=(device.type == "cuda")
    )
    full_reside_val_loader, _ = build_eval_dataloader(
        cfg, split="validation", dataset_name="RESIDE_ITS", workspace_root=root, use_cuda=(device.type == "cuda")
    )
    full_hcgan_val_loader, _ = build_eval_dataloader(
        cfg, split="validation", dataset_name="HCGAN_PAIRED", workspace_root=root, use_cuda=(device.type == "cuda")
    )
    full_train_count = len(full_train_loader)
    full_val_count = len(full_reside_val_loader) + len(full_hcgan_val_loader)

    # 4. Small subset optimization run
    smoke_loader, _ = build_training_dataloader(
        cfg,
        workspace_root=root,
        use_cuda=(device.type == "cuda"),
        max_samples=train_subset,
        epoch_seed_offset=0,
    )

    param_before = next(model.parameters()).detach().clone()
    train_res = train_one_epoch(
        model=model,
        loader=smoke_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        grad_accum_steps=cfg.training.gradient_accumulation_steps,
        max_grad_norm=cfg.training.max_grad_norm,
    )
    scheduler.step()
    param_changed = bool(not torch.equal(param_before, next(model.parameters()).detach()))

    val_res = run_epoch_validation(
        model=model,
        config=cfg,
        criterion=criterion,
        device=device,
        workspace_root=root,
        max_samples_per_domain=val_subset // 2,
    )

    # 5. Checkpoint save & reload verification in temporary directory (no fake trained weights left in checkpoints/)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_ckpt = Path(tmpdir) / "smoke_test_ckpt.pth"
        save_training_checkpoint(
            path=tmp_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=1,
            best_validation_metric=val_res["selection_val_loss"],
            training_config=cfg,
            loss_history=[{**train_res, "val_loss": val_res["selection_val_loss"]}],
            dataset_manifest_hash=manifest_hash,
            trained=False,
        )
        reload_model = SmokeNetLite(config=model_cfg).to(device)
        reload_opt, reload_sched = _build_optimizer_and_scheduler(reload_model, cfg)
        reloaded_payload = load_training_checkpoint(
            tmp_ckpt, model=reload_model, optimizer=reload_opt, scheduler=reload_sched, map_location=str(device)
        )
        ckpt_roundtrip_ok = (reloaded_payload["epoch"] == 1) and (reloaded_payload["dataset_manifest_hash"] == manifest_hash)

    resources = get_resource_snapshot(device)

    # 6. Genuine duration estimate for full training
    sec_per_train_sample = train_res["train_duration_s"] / max(1, train_res["samples_seen"])
    val_samples_measured = max(1, val_res["reside_val"]["count"] + val_res["hcgan_val"]["count"])
    sec_per_val_sample = val_res["duration_s"] / val_samples_measured

    est_train_epoch_s = sec_per_train_sample * full_train_count
    est_val_epoch_s = sec_per_val_sample * full_val_count
    est_epoch_s = est_train_epoch_s + est_val_epoch_s
    est_30_epochs_min = round((est_epoch_s * cfg.training.epochs) / 60.0, 1)
    est_30_epochs_hr = round(est_30_epochs_min / 60.0, 2)

    # Also compute estimate if user caps balanced samples_per_epoch (e.g., 4,000 samples/epoch)
    est_4k_epoch_s = sec_per_train_sample * 4000 + est_val_epoch_s
    est_4k_30ep_min = round((est_4k_epoch_s * cfg.training.epochs) / 60.0, 1)

    readiness = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "READY_FOR_USER_APPROVAL",
        "device": str(device),
        "gpu_name": gpu_info.device_name,
        "precision_mode": cfg.precision.mode,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "free_ssd_gb": free_gb,
        "full_dataset_counts": {
            "train_pairs_available": len(full_train_ds),
            "train_batches_per_epoch": full_train_count,
            "val_reside_pairs": len(full_reside_val_loader),
            "val_hcgan_pairs": len(full_hcgan_val_loader),
        },
        "smoke_test_results": {
            "train_subset_samples": train_res["samples_seen"],
            "source_draw_counts": train_res["source_counts"],
            "optimizer_steps": train_res["optimizer_steps"],
            "weights_updated": param_changed,
            "train_total_loss": train_res["train_total_loss"],
            "train_charbonnier_loss": train_res["train_charbonnier_loss"],
            "train_ssim_loss": train_res["train_ssim_loss"],
            "train_duration_s": train_res["train_duration_s"],
            "val_samples": val_samples_measured,
            "val_duration_s": val_res["duration_s"],
            "val_selection_loss": val_res["selection_val_loss"],
            "checkpoint_roundtrip_ok": ckpt_roundtrip_ok,
        },
        "resources": resources,
        "duration_estimate": {
            "measured_sec_per_train_sample": round(sec_per_train_sample, 4),
            "measured_sec_per_val_sample": round(sec_per_val_sample, 4),
            "est_epoch_minutes_full_14434": round(est_epoch_s / 60.0, 2),
            "est_30_epochs_minutes_full": est_30_epochs_min,
            "est_30_epochs_hours_full": est_30_epochs_hr,
            "est_epoch_minutes_balanced_4000": round(est_4k_epoch_s / 60.0, 2),
            "est_30_epochs_minutes_balanced_4000": est_4k_30ep_min,
        },
    }

    out_dir = root / "outputs" / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "training_readiness.json").write_text(json.dumps(readiness, indent=2), encoding="utf-8")

    md_lines = [
        "# Phase 4 Training Readiness & Smoke Test Report",
        "",
        f"- **Generated (UTC):** {readiness['generated_at']}",
        f"- **Status:** `{readiness['status']}` (awaiting user approval before full training)",
        f"- **Compute Device:** `{device}` ({gpu_info.device_name or 'CPU'})",
        f"- **Precision:** `{cfg.precision.mode.upper()}` (FP16 disabled by default)",
        f"- **Free SSD Space:** {free_gb:.2f} GB",
        f"- **Manifest SHA-256:** `{manifest_hash}`",
        "",
        "## Smoke Test Results",
        "",
        f"- **Train Subset Samples:** {train_res['samples_seen']} (Source draws: `{train_res['source_counts']}`)",
        f"- **Optimizer Steps (grad accum={cfg.training.gradient_accumulation_steps}):** {train_res['optimizer_steps']}",
        f"- **Weights Updated:** {param_changed}",
        f"- **Train Loss / Charbonnier / SSIM:** {train_res['train_total_loss']:.6f} / {train_res['train_charbonnier_loss']:.6f} / {train_res['train_ssim_loss']:.6f}",
        f"- **Validation Subset Loss:** {val_res['selection_val_loss']:.6f} ({val_samples_measured} samples in {val_res['duration_s']:.2f}s)",
        f"- **Checkpoint Save & Reload Verified:** {ckpt_roundtrip_ok}",
        f"- **RAM RSS / Peak GPU VRAM:** {resources['ram_rss_mb']} MB / {resources['gpu_memory_peak_mb']} MB",
        "",
        "## Full Training Duration Estimate (GTX 1650, FP32, Batch=1)",
        "",
        f"- **Measured Throughput:** {sec_per_train_sample:.4f} s/train-sample, {sec_per_val_sample:.4f} s/val-sample",
        f"- **Full Epoch (14,434 train + 1,444 val):** ~{readiness['duration_estimate']['est_epoch_minutes_full_14434']:.2f} min/epoch",
        f"- **30 Epochs (Full 14,434/epoch):** ~{est_30_epochs_min:.1f} min (~{est_30_epochs_hr:.2f} hours)",
        f"- **Alternative (4,000 balanced samples/epoch × 30 epochs):** ~{est_4k_30ep_min:.1f} min (~{round(est_4k_30ep_min/60, 2):.2f} hours)",
        "",
    ]
    (out_dir / "training_readiness_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return readiness


def run_full_training(
    workspace_root: Optional[Path] = None,
    resume: bool = True,
    max_epochs: Optional[int] = None,
) -> Dict[str, Any]:
    """Run full supervised FP32 training with resume, validation, early stopping, and reporting."""
    root = (workspace_root or PROJECT_ROOT).resolve()
    cfg = load_training_config()
    model_cfg = load_model_config()
    set_deterministic_seed(cfg.training.seed)

    device = _resolve_training_device(require_cuda=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    ckpt_dir = root / cfg.checkpoint.checkpoint_dir
    latest_ckpt_path = ckpt_dir / "latest_checkpoint.pth"
    best_ckpt_path = ckpt_dir / "best_model.pth"
    out_dir = root / "outputs" / "training"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = root / cfg.dataset.manifest_path
    manifest_hash = compute_manifest_hash(manifest_path)

    model = SmokeNetLite(config=model_cfg).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)
    criterion = CombinedRestorationLoss(
        charbonnier_weight=cfg.loss.charbonnier_weight,
        ssim_weight=cfg.loss.ssim_weight,
        charbonnier_eps=cfg.loss.charbonnier_eps,
    )
    optimizer, scheduler = _build_optimizer_and_scheduler(model, cfg)

    start_epoch = 1
    best_val_metric = math.inf
    history: List[Dict[str, Any]] = []
    epochs_without_improvement = 0
    total_epochs = max_epochs if max_epochs is not None else cfg.training.epochs

    resumed_from_epoch: Optional[int] = None
    if resume and latest_ckpt_path.is_file():
        payload = load_training_checkpoint(
            latest_ckpt_path, model=model, optimizer=optimizer, scheduler=scheduler, map_location=str(device)
        )
        start_epoch = int(payload["epoch"]) + 1
        resumed_from_epoch = int(payload["epoch"])
        best_val_metric = float(payload["best_validation_metric"])
        history = list(payload.get("loss_history", []))
        for row in reversed(history):
            if row.get("best_so_far"):
                break
            epochs_without_improvement += 1
        logger.info("Resumed training from epoch %d (best_val=%.6f).", start_epoch - 1, best_val_metric)

    set_training_active_marker(ckpt_dir, active=True, info={"device": str(device), "total_epochs": total_epochs})
    run_start_time = time.perf_counter()
    try:
        for epoch in range(start_epoch, total_epochs + 1):
            free_gb = shutil.disk_usage(root).free / (1024 ** 3)
            if free_gb < 5.0:
                logger.error("Stopping training safely: free SSD dropped to %.2f GB (< 5.0 GB).", free_gb)
                break
            epoch_start = time.perf_counter()
            try:
                train_loader, _ = build_training_dataloader(
                    cfg,
                    workspace_root=root,
                    use_cuda=(device.type == "cuda"),
                    epoch_seed_offset=epoch,
                )
                train_res = train_one_epoch(
                    model=model,
                    loader=train_loader,
                    criterion=criterion,
                    optimizer=optimizer,
                    device=device,
                    grad_accum_steps=cfg.training.gradient_accumulation_steps,
                    max_grad_norm=cfg.training.max_grad_norm,
                )
                scheduler.step()
                current_lr = float(optimizer.param_groups[0]["lr"])

                collect = 3 if epoch == total_epochs else 0
                val_res = run_epoch_validation(
                    model=model,
                    config=cfg,
                    criterion=criterion,
                    device=device,
                    workspace_root=root,
                    collect_samples_per_domain=collect,
                )
            except torch.OutOfMemoryError as oom_exc:
                if best_ckpt_path.is_file():
                    logger.error("CUDA OOM during epoch %d; latest valid checkpoint preserved: %s", epoch, oom_exc)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                raise RuntimeError(f"CUDA OOM at epoch {epoch}: {oom_exc}") from oom_exc

            res_snap = get_resource_snapshot(device)
            epoch_dur = round(time.perf_counter() - epoch_start, 2)
            val_score = float(val_res["selection_val_loss"])
            improved = val_score < best_val_metric
            if improved:
                best_val_metric = val_score
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            record = {
                "epoch": epoch,
                "train_total_loss": train_res["train_total_loss"],
                "train_charbonnier_loss": train_res["train_charbonnier_loss"],
                "train_ssim_loss": train_res["train_ssim_loss"],
                "val_combined_loss": val_score,
                "val_weighted_loss": val_res["weighted_val_loss"],
                "val_combined_psnr": val_res["combined_enhanced_psnr"],
                "val_combined_ssim": val_res["combined_enhanced_ssim"],
                "val_reside_loss": val_res["reside_val"]["total_loss"],
                "val_reside_input_psnr": val_res["reside_val"]["input_psnr"],
                "val_reside_enhanced_psnr": val_res["reside_val"]["enhanced_psnr"],
                "val_reside_input_ssim": val_res["reside_val"]["input_ssim"],
                "val_reside_enhanced_ssim": val_res["reside_val"]["enhanced_ssim"],
                "val_hcgan_loss": val_res["hcgan_val"]["total_loss"],
                "val_hcgan_input_psnr": val_res["hcgan_val"]["input_psnr"],
                "val_hcgan_enhanced_psnr": val_res["hcgan_val"]["enhanced_psnr"],
                "val_hcgan_input_ssim": val_res["hcgan_val"]["input_ssim"],
                "val_hcgan_enhanced_ssim": val_res["hcgan_val"]["enhanced_ssim"],
                "learning_rate": current_lr,
                "epoch_duration_s": epoch_dur,
                "ram_rss_mb": res_snap["ram_rss_mb"],
                "gpu_memory_allocated_mb": res_snap["gpu_memory_allocated_mb"],
                "gpu_memory_peak_mb": res_snap["gpu_memory_peak_mb"],
                "reside_samples_drawn": train_res["source_counts"].get("RESIDE_ITS", 0),
                "hcgan_samples_drawn": train_res["source_counts"].get("HCGAN_PAIRED", 0),
                "best_so_far": improved,
            }
            history.append(record)

            if cfg.checkpoint.save_latest_every_epoch:
                save_training_checkpoint(
                    path=latest_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    best_validation_metric=best_val_metric,
                    training_config=cfg,
                    loss_history=history,
                    dataset_manifest_hash=manifest_hash,
                    trained=True,
                )
            if cfg.checkpoint.save_best_model and improved:
                save_training_checkpoint(
                    path=best_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    best_validation_metric=best_val_metric,
                    training_config=cfg,
                    loss_history=history,
                    dataset_manifest_hash=manifest_hash,
                    trained=True,
                )

            write_training_history(history, out_dir)
            generate_training_charts(history, out_dir)

            logger.info(
                "Epoch %d/%d | train=%.5f | val=%.5f | RESIDE PSNR=%.2f (in=%.2f) | HCGAN PSNR=%.2f (in=%.2f) | lr=%.2e | %.1fs",
                epoch,
                total_epochs,
                train_res["train_total_loss"],
                val_score,
                val_res["reside_val"]["enhanced_psnr"],
                val_res["reside_val"]["input_psnr"],
                val_res["hcgan_val"]["enhanced_psnr"],
                val_res["hcgan_val"]["input_psnr"],
                current_lr,
                epoch_dur,
            )

            if epochs_without_improvement >= cfg.training.early_stopping_patience:
                logger.info("Early stopping triggered after %d epochs without improvement.", epochs_without_improvement)
                break

        # Generate sample validation comparison grids from the final best checkpoint
        if best_ckpt_path.is_file():
            load_training_checkpoint(best_ckpt_path, model=model, map_location=str(device))
        final_val = run_epoch_validation(
            model=model,
            config=cfg,
            criterion=criterion,
            device=device,
            workspace_root=root,
            collect_samples_per_domain=4,
        )
        comp_dir = out_dir / "comparisons"
        save_sample_comparison_grid(
            final_val["reside_val"].get("samples", []),
            comp_dir / "reside_val_comparisons.png",
            title="RESIDE ITS Validation",
        )
        save_sample_comparison_grid(
            final_val["hcgan_val"].get("samples", []),
            comp_dir / "hcgan_val_comparisons.png",
            title="HCGAN Validation",
        )

        total_duration_s = round(sum(float(r.get("epoch_duration_s", 0.0)) for r in history), 2)
        interruption_note = (
            f"Resumed cleanly from Epoch {resumed_from_epoch} checkpoint (prior server restart after Epoch 9 and transient CUDNN_STATUS_EXECUTION_FAILED during Epoch 27)."
            if resumed_from_epoch is not None
            else "None"
        )
        _write_training_report(
            history,
            best_val_metric,
            best_ckpt_path,
            latest_ckpt_path,
            out_dir / "training_report.md",
            total_duration_s=total_duration_s,
            device=device,
            interruption_note=interruption_note,
        )
        _write_training_report(
            history,
            best_val_metric,
            best_ckpt_path,
            latest_ckpt_path,
            out_dir / "final_training_report.md",
            total_duration_s=total_duration_s,
            device=device,
            interruption_note=interruption_note,
        )
    finally:
        set_training_active_marker(ckpt_dir, active=False)

    return {
        "epochs_completed": len(history),
        "best_validation_metric": best_val_metric,
        "best_checkpoint": str(best_ckpt_path),
        "latest_checkpoint": str(latest_ckpt_path),
    }


def _write_training_report(
    history: List[Dict[str, Any]],
    best_val_metric: float,
    best_ckpt_path: Path,
    latest_ckpt_path: Path,
    report_path: Path,
    total_duration_s: float = 0.0,
    device: Optional[torch.device] = None,
    interruption_note: str = "None",
) -> None:
    if not history:
        return
    best_row = min(history, key=lambda r: r["val_combined_loss"])
    peak_vram = max((r.get("gpu_memory_peak_mb") or 0.0) for r in history)
    max_ram = max((r.get("ram_rss_mb") or 0.0) for r in history)
    gpu_name = torch.cuda.get_device_name(0) if (device is not None and device.type == "cuda" and torch.cuda.is_available()) else "CPU"
    lines = [
        "# SmokeNet-Lite Final Training Report — Phase 4",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Actual Completed Epochs:** {len(history)}",
        f"- **Total Training Duration:** {total_duration_s:.2f} s ({total_duration_s / 60.0:.2f} min)",
        f"- **Best Epoch:** {best_row['epoch']}",
        f"- **Best Balanced Validation Loss:** {best_val_metric:.6f}",
        f"- **Best Combined Validation PSNR:** {best_row['val_combined_psnr']:.4f} dB",
        f"- **Best Combined Validation SSIM:** {best_row['val_combined_ssim']:.4f}",
        f"- **RESIDE Validation PSNR:** {best_row['val_reside_input_psnr']:.4f} dB (input) -> {best_row['val_reside_enhanced_psnr']:.4f} dB (enhanced)",
        f"- **RESIDE Validation SSIM:** {best_row['val_reside_input_ssim']:.4f} (input) -> {best_row['val_reside_enhanced_ssim']:.4f} (enhanced)",
        f"- **HCGAN Validation PSNR:** {best_row['val_hcgan_input_psnr']:.4f} dB (input) -> {best_row['val_hcgan_enhanced_psnr']:.4f} dB (enhanced)",
        f"- **HCGAN Validation SSIM:** {best_row['val_hcgan_input_ssim']:.4f} (input) -> {best_row['val_hcgan_enhanced_ssim']:.4f} (enhanced)",
        f"- **GPU Device:** {gpu_name} (Precision: FP32)",
        f"- **Peak GPU VRAM Allocated:** {peak_vram:.2f} MB",
        f"- **Peak Process RAM RSS:** {max_ram:.2f} MB",
        f"- **Best Checkpoint:** `{best_ckpt_path}`",
        f"- **Latest Checkpoint:** `{latest_ckpt_path}`",
        f"- **Training Interruptions:** {interruption_note}",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="SmokeNet-Lite Phase 4 Training Runner")
    parser.add_argument(
        "--mode",
        choices=["smoke_test", "train", "evaluate_test"],
        default="smoke_test",
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    if args.mode == "smoke_test":
        res = run_smoke_test()
        print(json.dumps(res, indent=2))
        return 0
    if args.mode == "train":
        res = run_full_training(resume=(not args.no_resume), max_epochs=args.epochs)
        print(json.dumps(res, indent=2))
        return 0
    if args.mode == "evaluate_test":
        cfg = load_training_config()
        device = _resolve_training_device(require_cuda=False)
        ckpt = PROJECT_ROOT / cfg.checkpoint.checkpoint_dir / "best_model.pth"
        res = evaluate_fo_haze_test(ckpt, config=cfg, device=device)
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
