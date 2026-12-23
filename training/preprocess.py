"""Memory-efficient, aspect-ratio-preserving image preprocessing for Phase 2."""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil
from PIL import Image, ImageOps

from backend.config import get_settings
from utils.logger import get_app_logger

logger = get_app_logger()


def letterbox_pil_rgb(
    img: Image.Image,
    target_width: int = 256,
    target_height: int = 256,
    pad_color: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Apply EXIF orientation, convert to RGB, and letterbox-resize without aspect distortion."""
    oriented = ImageOps.exif_transpose(img)
    rgb = oriented.convert("RGB") if oriented.mode != "RGB" else oriented
    orig_w, orig_h = rgb.size

    scale = min(target_width / orig_w, target_height / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resample = Image.Resampling.LANCZOS if scale < 1.0 else Image.Resampling.BICUBIC
    resized = rgb.resize((new_w, new_h), resample=resample)

    canvas = Image.new("RGB", (target_width, target_height), pad_color)
    pad_left = (target_width - new_w) // 2
    pad_top = (target_height - new_h) // 2
    canvas.paste(resized, (pad_left, pad_top))

    meta = {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "resized_w": new_w,
        "resized_h": new_h,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "scale": round(scale, 6),
    }
    return canvas, meta


def preprocess_single_image(
    src_path: Path,
    dst_path: Path,
    target_width: int = 256,
    target_height: int = 256,
    overwrite: bool = False,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Load one image, validate & letterbox to RGB PNG, save to disk, and release RAM immediately."""
    if dst_path.is_file() and dst_path.stat().st_size > 0 and not overwrite:
        return True, {"skipped": True}

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(src_path) as img:
            processed, meta = letterbox_pil_rgb(
                img, target_width=target_width, target_height=target_height
            )
            processed.save(dst_path, format="PNG", optimize=False)
        return True, meta
    except Exception as exc:
        logger.error("Failed preprocessing %s: %s", src_path, exc)
        return False, {"error": str(exc)}


def _processed_pair_destinations(
    processed_root: Path,
    dataset_name: str,
    split: str,
    input_path: Path,
    target_path: Path,
) -> Tuple[Path, Path]:
    if dataset_name == "RESIDE_ITS":
        base = processed_root / "reside" / split
        return (
            base / "hazy" / f"{input_path.stem}.png",
            base / "clear" / f"{target_path.stem}.png",
        )
    if dataset_name == "HCGAN_PAIRED":
        base = processed_root / "smoke" / split
        return (
            base / "hazy" / f"{input_path.stem}.png",
            base / "gt" / f"{target_path.stem}.png",
        )
    if dataset_name == "FO_HAZE_TEST":
        base = processed_root / "smoke" / "test"
        return (
            base / "hazy" / f"{input_path.stem}.png",
            base / "gt" / f"{target_path.stem}.png",
        )
    raise ValueError(f"Unknown paired dataset_name: {dataset_name}")


def run_preprocessing(
    workspace_root: Optional[Path] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Stream-process validated paired and unpaired images one at a time on CPU."""
    root = (workspace_root or Path(__file__).resolve().parent.parent).resolve()
    settings = get_settings()
    prep_cfg = settings.preprocessing

    target_w = prep_cfg.target_width
    target_h = prep_cfg.target_height
    min_free_gb = prep_cfg.min_free_ssd_gb
    workers = prep_cfg.workers

    meta_dir = root / "dataset" / "metadata"
    paired_csv = meta_dir / "paired_manifest.csv"
    unpaired_csv = meta_dir / "unpaired_manifest.csv"
    if not paired_csv.is_file():
        raise FileNotFoundError(f"Missing {paired_csv}; run training/validate_pairs.py first.")

    processed_root = root / "dataset" / "processed"
    stats = Counter()
    peak_rss_mb = 0.0
    processed_pairs_rows: List[Dict[str, Any]] = []

    def _check_resources(step_idx: int) -> None:
        nonlocal peak_rss_mb
        rss_mb = psutil.Process().memory_info().rss / (1024 ** 2)
        if rss_mb > peak_rss_mb:
            peak_rss_mb = rss_mb
        if step_idx % 500 == 0:
            free_gb = shutil.disk_usage(processed_root).free / (1024 ** 3)
            if free_gb < min_free_gb:
                raise RuntimeError(
                    f"Stopping preprocessing safely: free SSD {free_gb:.2f} GB < {min_free_gb:.2f} GB"
                )

    # 1. Process paired datasets row by row
    with paired_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, start=1):
            _check_resources(idx)
            if row["pair_status"] != "VALID":
                stats["paired_skipped_invalid"] += 1
                continue

            src_in = root / row["input_path"]
            src_tg = root / row["target_path"]
            dst_in, dst_tg = _processed_pair_destinations(
                processed_root,
                row["dataset_name"],
                row["split"],
                src_in,
                src_tg,
            )

            ok_in, meta_in = preprocess_single_image(
                src_in, dst_in, target_width=target_w, target_height=target_h, overwrite=overwrite
            )
            ok_tg, meta_tg = preprocess_single_image(
                src_tg, dst_tg, target_width=target_w, target_height=target_h, overwrite=overwrite
            )

            if ok_in and ok_tg:
                stats[f"paired_ok_{row['dataset_name']}_{row['split']}"] += 1
                stats["paired_processed_ok"] += 1
                processed_pairs_rows.append(
                    {
                        "pair_id": row["pair_id"],
                        "dataset_name": row["dataset_name"],
                        "split": row["split"],
                        "processed_input_path": dst_in.relative_to(root).as_posix(),
                        "processed_target_path": dst_tg.relative_to(root).as_posix(),
                        "width": target_w,
                        "height": target_h,
                    }
                )
            else:
                stats["paired_failed"] += 1

    # Save processed paired manifest
    proc_manifest_path = meta_dir / "processed_paired_manifest.csv"
    with proc_manifest_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "pair_id",
                "dataset_name",
                "split",
                "processed_input_path",
                "processed_target_path",
                "width",
                "height",
            ],
        )
        writer.writeheader()
        writer.writerows(processed_pairs_rows)

    # 2. Process unpaired smoke dataset separately (clear and real_smoke kept isolated)
    if unpaired_csv.is_file():
        with unpaired_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=1):
                _check_resources(idx)
                if not row["validation_status"].startswith("VALID"):
                    stats["unpaired_skipped_invalid"] += 1
                    continue
                src = root / row["image_path"]
                domain = row["image_type"]
                dst = processed_root / "smoke" / "unpaired" / domain / f"{src.stem}.png"
                ok, _ = preprocess_single_image(
                    src, dst, target_width=target_w, target_height=target_h, overwrite=overwrite
                )
                if ok:
                    stats[f"unpaired_ok_{domain}"] += 1
                    stats["unpaired_processed_ok"] += 1
                else:
                    stats["unpaired_failed"] += 1

    _check_resources(0)
    free_ssd_after = round(shutil.disk_usage(processed_root).free / (1024 ** 3), 2)
    status = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_resolution": {"width": target_w, "height": target_h},
        "output_format": prep_cfg.output_format,
        "aspect_strategy": prep_cfg.aspect_strategy,
        "workers": workers,
        "peak_process_rss_mb": round(peak_rss_mb, 2),
        "available_ssd_gb_after": free_ssd_after,
        "counts": dict(stats),
    }
    status_path = meta_dir / "preprocessing_status.json"
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    logger.info(
        "Preprocessing complete | paired_ok=%d | unpaired_ok=%d | peak_rss=%.1f MB | free_ssd=%.2f GB",
        stats["paired_processed_ok"],
        stats["unpaired_processed_ok"],
        peak_rss_mb,
        free_ssd_after,
    )
    return status


if __name__ == "__main__":
    summary = run_preprocessing(overwrite=False)
    print(json.dumps(summary, indent=2))
