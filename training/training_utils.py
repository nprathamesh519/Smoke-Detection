"""Training utilities: determinism, atomic checkpoints, resource telemetry, curves, and comparisons."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw

from models.cnn_model import SmokeNetLite
from models.model_config import SmokeNetConfig
from training.train_config import PROJECT_ROOT, TrainingConfig
from utils.logger import get_app_logger

logger = get_app_logger()

REQUIRED_TRAINING_CKPT_KEYS = (
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "epoch",
    "best_validation_metric",
    "model_config",
    "training_config",
    "loss_history",
    "random_seed",
    "dataset_manifest_hash",
    "framework_version",
)

TRAINING_LOCK_FILENAME = ".training_in_progress"


def set_deterministic_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_manifest_hash(manifest_path: Path) -> str:
    """Compute SHA-256 of the processed dataset manifest CSV."""
    if not manifest_path.is_file():
        return "missing"
    digest = hashlib.sha256()
    with manifest_path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def get_resource_snapshot(device: torch.device) -> Dict[str, Optional[float]]:
    """Capture genuine process RSS RAM and CUDA memory telemetry."""
    rss_mb = round(psutil.Process().memory_info().rss / (1024 ** 2), 2)
    gpu_alloc = None
    gpu_peak = None
    if device.type == "cuda" and torch.cuda.is_available():
        gpu_alloc = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2)
        gpu_peak = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2)
    return {
        "ram_rss_mb": rss_mb,
        "gpu_memory_allocated_mb": gpu_alloc,
        "gpu_memory_peak_mb": gpu_peak,
    }


def set_training_active_marker(checkpoint_dir: Path, active: bool, info: Optional[Dict[str, Any]] = None) -> None:
    """Create or clear a training-in-progress marker file for backend status reporting."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    marker = checkpoint_dir / TRAINING_LOCK_FILENAME
    if active:
        payload = {"started_at": datetime.now(timezone.utc).isoformat(), **(info or {})}
        marker.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    elif marker.exists():
        marker.unlink()


def save_training_checkpoint(
    path: Path,
    model: SmokeNetLite,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_validation_metric: float,
    training_config: TrainingConfig,
    loss_history: List[Dict[str, Any]],
    dataset_manifest_hash: str,
    trained: bool = True,
) -> Path:
    """Atomically write a resumable training checkpoint containing all required metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else {},
        "epoch": int(epoch),
        "best_validation_metric": float(best_validation_metric),
        "model_config": model.config.to_dict(),
        "training_config": training_config.to_dict(),
        "loss_history": list(loss_history),
        "random_seed": int(training_config.training.seed),
        "dataset_manifest_hash": str(dataset_manifest_hash),
        "framework_version": str(torch.__version__),
        "architecture_version": model.ARCHITECTURE_VERSION,
        "checkpoint_metadata": {
            "trained": bool(trained),
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "epoch": int(epoch),
        },
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    logger.info("Saved training checkpoint atomically to %s (epoch=%d, trained=%s).", path, epoch, trained)
    return path


def load_training_checkpoint(
    path: Path,
    model: SmokeNetLite,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: str = "cpu",
) -> Dict[str, Any]:
    """Load and validate a training checkpoint for safe resume."""
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    payload = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Invalid training checkpoint payload type.")
    missing = [k for k in REQUIRED_TRAINING_CKPT_KEYS if k not in payload]
    if missing:
        raise ValueError(f"Training checkpoint missing required keys: {missing}")

    cfg_dict = payload["model_config"]
    SmokeNetConfig(**cfg_dict)  # Validate config structure
    if cfg_dict.get("encoder_channels") != model.config.encoder_channels:
        raise ValueError("Checkpoint encoder_channels do not match current SmokeNet-Lite model.")

    model.load_state_dict(payload["model_state_dict"], strict=True)
    if optimizer is not None and payload.get("optimizer_state_dict"):
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict"):
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return payload


def write_training_history(history: List[Dict[str, Any]], out_dir: Path) -> None:
    """Persist epoch training history to CSV and JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "training_metrics.json"
    json_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    csv_path = out_dir / "training_history.csv"
    if not history:
        return
    fieldnames = list(history[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def _draw_line_chart(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    title: str,
    series: List[Tuple[str, List[float], Tuple[int, int, int]]],
) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(248, 251, 255), outline=(186, 230, 253), width=2)
    draw.text((x0 + 12, y0 + 10), title, fill=(12, 74, 110))

    px0, py0, px1, py1 = x0 + 50, y0 + 42, x1 - 24, y1 - 36
    draw.line([px0, py0, px0, py1], fill=(148, 163, 184), width=1)
    draw.line([px0, py1, px1, py1], fill=(148, 163, 184), width=1)

    all_vals = [v for _, vals, _ in series for v in vals if v is not None]
    if not all_vals:
        draw.text((px0 + 16, (py0 + py1) // 2), "No data points", fill=(100, 116, 139))
        return

    vmin, vmax = min(all_vals), max(all_vals)
    if abs(vmax - vmin) < 1e-9:
        vmax = vmin + 1e-3

    draw.text((x0 + 8, py0 - 4), f"{vmax:.4f}", fill=(71, 85, 105))
    draw.text((x0 + 8, py1 - 10), f"{vmin:.4f}", fill=(71, 85, 105))

    legend_x = x0 + 14
    for label, vals, color in series:
        n = len(vals)
        if n == 1:
            cx = (px0 + px1) // 2
            cy = py1 - int(((vals[0] - vmin) / (vmax - vmin)) * (py1 - py0))
            draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=color)
        elif n > 1:
            pts = []
            for i, val in enumerate(vals):
                cx = px0 + int((i / (n - 1)) * (px1 - px0))
                cy = py1 - int(((val - vmin) / (vmax - vmin)) * (py1 - py0))
                pts.append((cx, cy))
            draw.line(pts, fill=color, width=2)
            for cx, cy in pts:
                draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=color)
        draw.rectangle([legend_x, y1 - 22, legend_x + 12, y1 - 12], fill=color)
        draw.text((legend_x + 16, y1 - 24), label, fill=(30, 41, 59))
        legend_x += max(110, len(label) * 7 + 30)


def generate_training_charts(history: List[Dict[str, Any]], out_dir: Path) -> None:
    """Render training_curves.png and validation_metrics.png from real epoch logs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not history:
        return

    # 1. Training curves: Train Loss, Charbonnier, SSIM, Val Loss, LR
    img1 = Image.new("RGB", (1100, 720), (255, 255, 255))
    d1 = ImageDraw.Draw(img1)
    d1.rectangle([0, 0, 1100, 52], fill=(235, 245, 255))
    d1.text((24, 18), "SmokeNet-Lite Training Curves & Learning Rate", fill=(12, 74, 110))

    _draw_line_chart(
        d1,
        (24, 70, 538, 376),
        "Total Loss (Train vs Combined Validation)",
        [
            ("Train Loss", [h["train_total_loss"] for h in history], (2, 132, 199)),
            ("Val Loss", [h["val_combined_loss"] for h in history], (220, 38, 38)),
        ],
    )
    _draw_line_chart(
        d1,
        (562, 70, 1076, 376),
        "Train Loss Components (Charbonnier & SSIM)",
        [
            ("Charbonnier", [h["train_charbonnier_loss"] for h in history], (14, 165, 233)),
            ("SSIM Loss", [h["train_ssim_loss"] for h in history], (3, 105, 161)),
        ],
    )
    _draw_line_chart(
        d1,
        (24, 396, 1076, 696),
        "CosineAnnealingLR Schedule",
        [("Learning Rate", [h["learning_rate"] for h in history], (2, 132, 199))],
    )
    img1.save(out_dir / "training_curves.png", format="PNG")

    # 2. Validation metrics: RESIDE & HCGAN PSNR and SSIM
    img2 = Image.new("RGB", (1100, 440), (255, 255, 255))
    d2 = ImageDraw.Draw(img2)
    d2.rectangle([0, 0, 1100, 52], fill=(235, 245, 255))
    d2.text((24, 18), "SmokeNet-Lite Validation PSNR & SSIM (RESIDE vs HCGAN)", fill=(12, 74, 110))

    _draw_line_chart(
        d2,
        (24, 70, 538, 412),
        "Validation Enhanced PSNR (dB)",
        [
            ("RESIDE PSNR", [h["val_reside_enhanced_psnr"] for h in history], (2, 132, 199)),
            ("HCGAN PSNR", [h["val_hcgan_enhanced_psnr"] for h in history], (16, 185, 129)),
        ],
    )
    _draw_line_chart(
        d2,
        (562, 70, 1076, 412),
        "Validation Enhanced SSIM",
        [
            ("RESIDE SSIM", [h["val_reside_enhanced_ssim"] for h in history], (2, 132, 199)),
            ("HCGAN SSIM", [h["val_hcgan_enhanced_ssim"] for h in history], (16, 185, 129)),
        ],
    )
    img2.save(out_dir / "validation_metrics.png", format="PNG")


def save_sample_comparison_grid(
    samples: List[Dict[str, Any]],
    out_path: Path,
    title: str,
) -> None:
    """Render side-by-side Original Hazy | CNN Enhanced | Ground-Truth Clear comparisons."""
    if not samples:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 256, 256
    pad = 16
    header_h = 44
    cap_h = 34
    canvas_w = pad * 4 + w * 3
    canvas_h = header_h + len(samples) * (h + cap_h + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas_w, header_h], fill=(235, 245, 255))
    draw.text((pad, 14), f"{title} - Hazy Input | CNN Enhanced | Clear Ground Truth", fill=(12, 74, 110))

    y = header_h + pad
    for item in samples:
        for col_idx, key in enumerate(("input_img", "enhanced_img", "target_img")):
            pil_img = item[key]
            canvas.paste(pil_img, (pad + col_idx * (w + pad), y))
        caption = (
            f"{item['dataset_name']} | {item['pair_id']} | "
            f"PSNR: {item['input_psnr']:.2f} -> {item['enhanced_psnr']:.2f} dB | "
            f"SSIM: {item['input_ssim']:.4f} -> {item['enhanced_ssim']:.4f}"
        )
        draw.text((pad, y + h + 6), caption, fill=(30, 41, 59))
        y += h + cap_h + pad

    canvas.save(out_path, format="PNG")
