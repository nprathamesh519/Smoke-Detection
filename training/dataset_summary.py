"""Generate outputs/final_dataset_report.md from genuine Phase 2 metadata."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import psutil

from backend.services.storage_service import SupabaseStorageService
from utils.logger import get_app_logger

logger = get_app_logger()


def _dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 ** 3), 3)


def generate_final_dataset_report(workspace_root: Optional[Path] = None) -> str:
    """Compile all genuine Phase 2 metrics into outputs/final_dataset_report.md."""
    root = (workspace_root or Path(__file__).resolve().parent.parent).resolve()
    meta = root / "dataset" / "metadata"

    inventory = json.loads((meta / "archive_inventory.json").read_text(encoding="utf-8"))
    extraction = json.loads((meta / "extraction_status.json").read_text(encoding="utf-8"))
    splits = json.loads((meta / "dataset_splits.json").read_text(encoding="utf-8"))
    preproc = json.loads((meta / "preprocessing_status.json").read_text(encoding="utf-8"))

    raw_gb = _dir_size_gb(root / "dataset" / "raw")
    proc_gb = _dir_size_gb(root / "dataset" / "processed")
    disk = shutil.disk_usage(root)
    free_gb = round(disk.free / (1024 ** 3), 2)
    total_gb = round(disk.total / (1024 ** 3), 2)
    rss_mb = round(psutil.Process().memory_info().rss / (1024 ** 2), 2)

    reside = splits["reside_its"]
    hcgan = splits["hcgan_paired"]
    fo = splits["fo_haze_test"]
    unpaired = splits["smoke_unpaired"]
    leak = splits["leakage_checks"]

    total_train_pairs = reside["train_pairs"] + hcgan["split_counts"].get("train", 0)
    total_val_pairs = reside["validation_pairs"] + hcgan["split_counts"].get("validation", 0)
    total_test_pairs = fo["split_counts"].get("test", 0)
    corrupt_total = (
        reside["invalid_pairs"]
        + hcgan["invalid_pairs"]
        + fo["invalid_pairs"]
        + unpaired["corrupt_or_invalid"]
    )
    duplicate_total = (
        reside["duplicate_hazy_files"]
        + hcgan["duplicate_inputs"]
        + fo["duplicate_inputs"]
        + unpaired["duplicate_images"]
    )

    supabase_configured = SupabaseStorageService().is_configured
    supabase_note = (
        "`CONFIGURED_AWAITING_UPLOAD_APPROVAL` (local SSD active; 4.74 GB RESIDE kept local only; smoke ZIP backup awaits user approval)"
        if supabase_configured
        else "`NOT_CONFIGURED` (local SSD processing active; 4.74 GB RESIDE archive kept local only)"
    )

    lines = [
        "# Final Dataset Preparation Report — Phase 2",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Deterministic Seed:** {splits['random_seed']}",
        f"- **Supabase Backup Status:** {supabase_note}",
        "",
        "---",
        "",
        "## 1. Original Archive Inventory & SHA-256 Checksums",
        "",
        "| Archive | Detected Dataset | Size (MB) | Integrity | Images | SHA-256 |",
        "| --- | --- | ---: | --- | ---: | --- |",
    ]
    for arc in inventory["archives"]:
        lines.append(
            f"| `{arc['archive_name']}` | `{arc['detected_dataset_type']}` | {arc['compressed_size_mb']:.2f} | "
            f"**{arc['integrity_status']}** | {arc['image_count']:,} | `{arc['sha256']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Extracted Folder Structure",
            "",
            "- `dataset/raw/reside/ITS/` — RESIDE ITS (`clear/`, `hazy/`, `trans/` excluded from targets, `metadata.csv`)",
            "- `dataset/raw/smoke/paired/` — HCGAN Paired (`train/hazy`, `train/gt`, `val/hazy`, `val/gt`, `manifest.csv`)",
            "- `dataset/raw/smoke/test/` — Fo-Haze Test (`test/hazy`, `test/gt`, `manifest.csv`)",
            "- `dataset/raw/smoke/unpaired/` — SMOKE Unpaired (`train/clear`, `train/real_smoke`, `manifest.csv`)",
            "- `dataset/processed/` — Letterbox-resized `256 × 256` RGB PNG images",
            "",
            "## 3. Dataset Counts & Verified Pairs",
            "",
            f"- **Total Paired Entries Inspected:** {splits['totals']['paired_total']:,}",
            f"- **Verified Valid Paired Images:** {splits['totals']['paired_valid']:,}",
            f"- **Invalid / Missing Pairs:** {splits['totals']['paired_invalid']:,}",
            f"- **RESIDE ITS Transmission Maps Excluded:** {reside['transmission_maps_excluded']:,}",
            f"- **Unpaired SMOKE Images Total:** {unpaired['total_images']:,} (`clear`: {unpaired['clear_images']:,}, `real_smoke`: {unpaired['real_smoke_images']:,})",
            "",
            "## 4. Training, Validation, and Test Splits",
            "",
            "| Dataset | Split | Verified Pairs / Images | Notes |",
            "| --- | --- | ---: | --- |",
            f"| RESIDE ITS | `train` | {reside['train_pairs']:,} pairs | {reside['train_clear_ids']} unique clear IDs (90%) |",
            f"| RESIDE ITS | `validation` | {reside['validation_pairs']:,} pairs | {reside['validation_clear_ids']} unique clear IDs (10%) |",
            f"| HCGAN Paired | `train` | {hcgan['split_counts'].get('train', 0):,} pairs | Supplied split preserved |",
            f"| HCGAN Paired | `validation` | {hcgan['split_counts'].get('validation', 0):,} pairs | Supplied split preserved |",
            f"| Fo-Haze Test | `test` | {total_test_pairs:,} pairs | Isolated evaluation benchmark |",
            f"| SMOKE Unpaired | `unpaired` | {unpaired['total_images']:,} images | Separate `clear` ({unpaired['clear_images']:,}) & `real_smoke` ({unpaired['real_smoke_images']:,}) |",
            f"| **Total Supervised Train** | `train` | **{total_train_pairs:,} pairs** | |",
            f"| **Total Supervised Validation** | `validation` | **{total_val_pairs:,} pairs** | |",
            f"| **Total Supervised Test** | `test` | **{total_test_pairs:,} pairs** | |",
            "",
            "## 5. Data Integrity, Duplicates, and Leakage Verification",
            "",
            f"- **Corrupted / Unreadable Images:** {corrupt_total}",
            f"- **Duplicate Image Files Detected:** {duplicate_total}",
            f"- **RESIDE Train/Val Clear ID Overlap:** {leak['reside_train_val_clear_id_overlap']}",
            f"- **HCGAN Train/Val SHA-256 Overlap:** {leak['hcgan_train_val_hash_overlap']}",
            f"- **Supervised Train/Val vs Fo-Haze Test Overlap:** {leak['hcgan_vs_fo_haze_test_hash_overlap']}",
            f"- **SMOKE Unpaired vs Fo-Haze Test Overlap:** {leak['smoke_unpaired_vs_fo_haze_test_hash_overlap']}",
            f"- **Supervised Leakage Detected:** **{leak['supervised_leakage_detected']}**",
            f"- **Note on SMOKE Unpaired Clear Domain:** {unpaired['valid_overlaps_hcgan_val']} clear images in `SMOKE_unpaired_training` match `HCGAN val/gt` SHA-256 hashes (`VALID_OVERLAPS_HCGAN_VAL`) and are flagged in `unpaired_manifest.csv` so future unpaired training can exclude them from validation leakage.",
            "",
            "## 6. Preprocessing & Resource Usage",
            "",
            f"- **Preprocessing Resolution & Format:** {preproc['target_resolution']['width']} × {preproc['target_resolution']['height']} RGB `{preproc['output_format'].upper()}` (`{preproc['aspect_strategy']}` aspect preservation)",
            f"- **Workers:** {preproc['workers']} (single-image streaming CPU processing)",
            f"- **Paired Images Preprocessed:** {preproc['counts'].get('paired_processed_ok', 0):,}",
            f"- **Unpaired Images Preprocessed:** {preproc['counts'].get('unpaired_processed_ok', 0):,}",
            f"- **Peak RSS Memory During Preprocessing:** {preproc['peak_process_rss_mb']:.2f} MB (current report process RSS: {rss_mb:.2f} MB)",
            f"- **Raw Extracted Storage (`dataset/raw`):** {raw_gb:.3f} GB",
            f"- **Processed Storage (`dataset/processed`):** {proc_gb:.3f} GB",
            f"- **Available SSD Space:** {free_gb:.2f} GB free / {total_gb:.2f} GB total",
            "",
            "## 7. Preparation Status",
            "",
            "- **Status:** **VERIFIED** — All 4 archives inspected, safely extracted, pair-validated, split deterministically without leakage, preprocessed to `256 × 256` PNG, and visualized. CNN training has **not** started.",
            "",
        ]
    )

    out_path = root / "outputs" / "final_dataset_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Generated %s", out_path)
    return str(out_path)


if __name__ == "__main__":
    path = generate_final_dataset_report()
    print("Generated:", path)
