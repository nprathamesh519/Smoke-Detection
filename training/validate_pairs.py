"""Dataset pair validation, readability checks, deterministic splitting, and leakage verification."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil
from PIL import Image, ImageOps

from backend.config import get_settings
from utils.logger import get_app_logger

logger = get_app_logger()

PAIRED_CSV_COLUMNS = [
    "pair_id",
    "dataset_name",
    "input_path",
    "target_path",
    "input_width",
    "input_height",
    "target_width",
    "target_height",
    "pair_status",
    "validation_reason",
    "split",
]

UNPAIRED_CSV_COLUMNS = [
    "image_id",
    "dataset_name",
    "image_path",
    "image_type",
    "width",
    "height",
    "format",
    "validation_status",
]


def _file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _inspect_image_one(path: Path) -> Tuple[bool, int, int, str, str, str]:
    """Open and decode a single image safely without retaining it in memory."""
    if not path.is_file():
        return False, 0, 0, "", "", "MISSING_FILE"
    try:
        with Image.open(path) as img:
            fmt = (img.format or path.suffix.lstrip(".")).upper()
            transposed = ImageOps.exif_transpose(img)
            w, h = transposed.size
            mode = transposed.mode
            transposed.load()
            if w <= 0 or h <= 0:
                return False, w, h, mode, fmt, "INVALID_DIMENSIONS"
            if mode not in ("RGB", "RGBA", "L", "P", "CMYK", "I;16", "I"):
                return False, w, h, mode, fmt, f"UNSUPPORTED_MODE:{mode}"
            return True, w, h, mode, fmt, "OK"
    except Exception as exc:
        return False, 0, 0, "", "", f"CORRUPT:{exc}"


def _rel_str(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _validate_reside_its(
    root: Path,
    reside_dir: Path,
    seed: int = 42,
    train_ratio: float = 0.9,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Validate RESIDE ITS pairs from metadata.csv and split deterministically by clear image_id."""
    meta_csv = reside_dir / "metadata.csv"
    if not meta_csv.is_file():
        raise FileNotFoundError(f"RESIDE ITS metadata.csv not found at {meta_csv}")

    rows_raw: List[Dict[str, str]] = []
    with meta_csv.open("r", encoding="utf-8", newline="") as fh:
        rows_raw = list(csv.DictReader(fh))

    # Deterministic split over unique clear image_id
    image_ids = sorted({r["image_id"].strip() for r in rows_raw}, key=lambda x: (int(x) if x.isdigit() else 0, x))
    rng = random.Random(seed)
    shuffled_ids = list(image_ids)
    rng.shuffle(shuffled_ids)
    n_train = int(round(len(shuffled_ids) * train_ratio))
    train_id_set = set(shuffled_ids[:n_train])

    paired_rows: List[Dict[str, Any]] = []
    stats = Counter()
    clear_cache: Dict[str, Tuple[bool, int, int, str, str, str]] = {}
    clear_hashes: Dict[str, str] = {}
    hazy_hashes_seen: Dict[str, str] = {}
    duplicate_hazy = 0

    for rec in rows_raw:
        img_id = rec["image_id"].strip()
        split = "train" if img_id in train_id_set else "validation"
        clear_rel = rec["clear_image_path"].strip().replace("\\", "/")
        if clear_rel.startswith("trans/"):
            stats["trans_rejected"] += 1
            continue
        clear_abs = reside_dir / clear_rel

        if clear_rel not in clear_cache:
            clear_cache[clear_rel] = _inspect_image_one(clear_abs)
            if clear_cache[clear_rel][0]:
                clear_hashes[clear_rel] = _file_sha256(clear_abs)

        c_ok, cw, ch, _, _, c_reason = clear_cache[clear_rel]

        hazy_list = ast.literal_eval(rec["hazy_image_paths"])
        for h_rel_raw in hazy_list:
            h_rel = str(h_rel_raw).strip().replace("\\", "/")
            if h_rel.startswith("trans/"):
                stats["trans_rejected"] += 1
                continue
            h_abs = reside_dir / h_rel
            h_ok, hw, hh, _, _, h_reason = _inspect_image_one(h_abs)

            # Verify RESIDE naming convention: <image_id>_<variant>_<beta>.png
            stem_prefix = Path(h_rel).name.split("_")[0]
            name_match = stem_prefix == img_id

            reason_parts = []
            if not c_ok:
                reason_parts.append(f"target:{c_reason}")
                stats["invalid_target"] += 1
            if not h_ok:
                reason_parts.append(f"input:{h_reason}")
                stats["invalid_input"] += 1
            if not name_match:
                reason_parts.append(f"filename_id_mismatch:{stem_prefix}!={img_id}")
                stats["mismatch"] += 1

            if c_ok and h_ok:
                if (hw, hh) != (cw, ch):
                    reason_parts.append(f"dimension_mismatch:{hw}x{hh}!={cw}x{ch}")
                    stats["dim_mismatch"] += 1

                h_sha = _file_sha256(h_abs)
                if h_sha in hazy_hashes_seen:
                    duplicate_hazy += 1
                else:
                    hazy_hashes_seen[h_sha] = h_rel

            pair_status = "VALID" if not reason_parts else "INVALID"
            if pair_status == "VALID":
                stats["valid"] += 1
            else:
                stats["invalid"] += 1

            paired_rows.append(
                {
                    "pair_id": f"reside_its_{Path(h_rel).stem}",
                    "dataset_name": "RESIDE_ITS",
                    "input_path": _rel_str(h_abs, root),
                    "target_path": _rel_str(clear_abs, root),
                    "input_width": hw,
                    "input_height": hh,
                    "target_width": cw,
                    "target_height": ch,
                    "pair_status": pair_status,
                    "validation_reason": "OK" if not reason_parts else ";".join(reason_parts),
                    "split": split,
                }
            )

    summary = {
        "total_clear_ids": len(image_ids),
        "train_clear_ids": len(train_id_set),
        "validation_clear_ids": len(image_ids) - len(train_id_set),
        "valid_pairs": stats["valid"],
        "invalid_pairs": stats["invalid"],
        "duplicate_hazy_files": duplicate_hazy,
        "transmission_maps_excluded": len(list((reside_dir / "trans").glob("*"))) if (reside_dir / "trans").is_dir() else 0,
        "clear_hashes": clear_hashes,
        "train_hashes": {
            r["input_path"]: True for r in paired_rows if r["split"] == "train"
        },
        "clear_ids_by_split": {
            "train": sorted(train_id_set, key=lambda x: (int(x) if x.isdigit() else 0, x)),
            "validation": sorted(set(image_ids) - train_id_set, key=lambda x: (int(x) if x.isdigit() else 0, x)),
        },
    }
    return paired_rows, summary


def _validate_manifest_pairs(
    root: Path,
    base_dir: Path,
    dataset_name: str,
    default_split: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Validate HCGAN or Fo-Haze paired manifests with SHA-256 and dimension checks."""
    manifest_csv = base_dir / "manifest.csv"
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"{dataset_name} manifest.csv not found at {manifest_csv}")

    with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        records = list(csv.DictReader(fh))

    paired_rows: List[Dict[str, Any]] = []
    stats = Counter()
    hashes_by_split: Dict[str, set[str]] = defaultdict(set)
    seen_input_hashes: set[str] = set()
    dup_inputs = 0

    for idx, rec in enumerate(records, start=1):
        split_raw = (rec.get("split") or default_split or "test").strip().lower()
        split = "validation" if split_raw in ("val", "valid", "validation") else split_raw

        h_rel = rec["hazy"].strip().replace("\\", "/")
        g_rel = rec["gt"].strip().replace("\\", "/")
        h_abs = base_dir / h_rel
        g_abs = base_dir / g_rel

        h_ok, hw, hh, _, _, h_reason = _inspect_image_one(h_abs)
        g_ok, gw, gh, _, _, g_reason = _inspect_image_one(g_abs)

        reasons = []
        if not h_ok:
            reasons.append(f"input:{h_reason}")
        if not g_ok:
            reasons.append(f"target:{g_reason}")

        # Verify manifest SHA-256 integrity if present
        exp_h_sha = (rec.get("hazy_sha256") or "").strip().lower()
        exp_g_sha = (rec.get("gt_sha256") or "").strip().lower()
        if h_ok:
            actual_h_sha = _file_sha256(h_abs)
            hashes_by_split[split].add(actual_h_sha)
            if actual_h_sha in seen_input_hashes:
                dup_inputs += 1
            seen_input_hashes.add(actual_h_sha)
            if exp_h_sha and actual_h_sha != exp_h_sha:
                reasons.append("input_sha256_mismatch")
        if g_ok:
            actual_g_sha = _file_sha256(g_abs)
            hashes_by_split[split].add(actual_g_sha)
            if exp_g_sha and actual_g_sha != exp_g_sha:
                reasons.append("target_sha256_mismatch")

        # Filename stem correspondence check
        if Path(h_rel).stem != Path(g_rel).stem:
            reasons.append(f"stem_mismatch:{Path(h_rel).stem}!={Path(g_rel).stem}")

        if h_ok and g_ok and (hw, hh) != (gw, gh):
            reasons.append(f"dimension_mismatch:{hw}x{hh}!={gw}x{gh}")

        pair_status = "VALID" if not reasons else "INVALID"
        stats[pair_status] += 1
        stats[f"split_{split}"] += 1

        pair_idx = rec.get("pair_index") or str(idx)
        paired_rows.append(
            {
                "pair_id": f"{dataset_name.lower()}_{pair_idx}_{Path(h_rel).stem}",
                "dataset_name": dataset_name,
                "input_path": _rel_str(h_abs, root),
                "target_path": _rel_str(g_abs, root),
                "input_width": hw,
                "input_height": hh,
                "target_width": gw,
                "target_height": gh,
                "pair_status": pair_status,
                "validation_reason": "OK" if not reasons else ";".join(reasons),
                "split": split,
            }
        )

    summary = {
        "total_pairs": len(paired_rows),
        "valid_pairs": stats["VALID"],
        "invalid_pairs": stats["INVALID"],
        "duplicate_inputs": dup_inputs,
        "split_counts": {k.replace("split_", ""): v for k, v in stats.items() if k.startswith("split_")},
        "hashes_by_split": {k: sorted(v) for k, v in hashes_by_split.items()},
    }
    return paired_rows, summary


def _validate_unpaired_smoke(
    root: Path,
    unpaired_dir: Path,
    hcgan_val_hashes: set[str],
    fo_haze_hashes: set[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Validate unpaired SMOKE images, preserving separation between clear and real_smoke."""
    manifest_csv = unpaired_dir / "manifest.csv"
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"SMOKE unpaired manifest.csv not found at {manifest_csv}")

    with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        records = list(csv.DictReader(fh))

    unpaired_rows: List[Dict[str, Any]] = []
    stats = Counter()
    seen_hashes: set[str] = set()
    dup_count = 0
    val_overlap = 0
    test_overlap = 0

    for idx, rec in enumerate(records, start=1):
        rel_path = rec["path"].strip().replace("\\", "/")
        domain = rec["domain"].strip().lower()
        abs_path = unpaired_dir / rel_path
        ok, w, h, _, fmt, reason = _inspect_image_one(abs_path)

        exp_sha = (rec.get("sha256") or "").strip().lower()
        val_status = reason
        if ok:
            actual_sha = _file_sha256(abs_path)
            if actual_sha in seen_hashes:
                dup_count += 1
            seen_hashes.add(actual_sha)
            if exp_sha and actual_sha != exp_sha:
                val_status = "SHA256_MISMATCH"
            elif actual_sha in fo_haze_hashes:
                test_overlap += 1
                val_status = "LEAK_FO_HAZE_TEST"
            elif actual_sha in hcgan_val_hashes:
                val_overlap += 1
                val_status = "VALID_OVERLAPS_HCGAN_VAL"
            else:
                val_status = "VALID"
        stats[val_status] += 1
        stats[f"domain_{domain}"] += 1

        unpaired_rows.append(
            {
                "image_id": f"smoke_{domain}_{idx:04d}",
                "dataset_name": "SMOKE_UNPAIRED",
                "image_path": _rel_str(abs_path, root),
                "image_type": domain,
                "width": w,
                "height": h,
                "format": fmt,
                "validation_status": val_status,
            }
        )

    summary = {
        "total_images": len(unpaired_rows),
        "clear_images": stats["domain_clear"],
        "real_smoke_images": stats["domain_real_smoke"],
        "valid_no_val_overlap": stats["VALID"],
        "valid_overlaps_hcgan_val": val_overlap,
        "test_leak_count": test_overlap,
        "duplicate_images": dup_count,
        "corrupt_or_invalid": sum(
            v for k, v in stats.items()
            if not k.startswith("domain_") and not k.startswith("VALID")
        ),
    }
    return unpaired_rows, summary


def validate_all_datasets(workspace_root: Optional[Path] = None) -> Dict[str, Any]:
    """Run validation across RESIDE ITS, HCGAN, Fo-Haze, and SMOKE Unpaired datasets."""
    root = (workspace_root or Path(__file__).resolve().parent.parent).resolve()
    settings = get_settings()
    seed = settings.preprocessing.random_seed
    train_ratio = settings.preprocessing.reside_train_ratio

    raw_root = root / "dataset" / "raw"
    reside_rows, reside_sum = _validate_reside_its(
        root, raw_root / "reside" / "ITS", seed=seed, train_ratio=train_ratio
    )
    hcgan_rows, hcgan_sum = _validate_manifest_pairs(
        root, raw_root / "smoke" / "paired", dataset_name="HCGAN_PAIRED"
    )
    fo_rows, fo_sum = _validate_manifest_pairs(
        root, raw_root / "smoke" / "test", dataset_name="FO_HAZE_TEST", default_split="test"
    )

    hcgan_train_hashes = set(hcgan_sum["hashes_by_split"].get("train", []))
    hcgan_val_hashes = set(hcgan_sum["hashes_by_split"].get("validation", []))
    fo_test_hashes = set(fo_sum["hashes_by_split"].get("test", []))

    unpaired_rows, unpaired_sum = _validate_unpaired_smoke(
        root,
        raw_root / "smoke" / "unpaired",
        hcgan_val_hashes=hcgan_val_hashes,
        fo_haze_hashes=fo_test_hashes,
    )

    # Leakage checks across supervised splits
    hcgan_train_val_leak = len(hcgan_train_hashes & hcgan_val_hashes)
    hcgan_fo_leak = len((hcgan_train_hashes | hcgan_val_hashes) & fo_test_hashes)
    reside_train_ids = set(reside_sum["clear_ids_by_split"]["train"])
    reside_val_ids = set(reside_sum["clear_ids_by_split"]["validation"])
    reside_id_leak = len(reside_train_ids & reside_val_ids)

    all_paired = reside_rows + hcgan_rows + fo_rows

    meta_dir = root / "dataset" / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    paired_csv_path = meta_dir / "paired_manifest.csv"
    with paired_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PAIRED_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(all_paired)

    unpaired_csv_path = meta_dir / "unpaired_manifest.csv"
    with unpaired_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=UNPAIRED_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(unpaired_rows)

    splits_summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "reside_its": {
            "train_ratio": train_ratio,
            "total_clear_ids": reside_sum["total_clear_ids"],
            "train_clear_ids": reside_sum["train_clear_ids"],
            "validation_clear_ids": reside_sum["validation_clear_ids"],
            "valid_pairs": reside_sum["valid_pairs"],
            "invalid_pairs": reside_sum["invalid_pairs"],
            "duplicate_hazy_files": reside_sum["duplicate_hazy_files"],
            "transmission_maps_excluded": reside_sum["transmission_maps_excluded"],
            "train_pairs": sum(1 for r in reside_rows if r["split"] == "train"),
            "validation_pairs": sum(1 for r in reside_rows if r["split"] == "validation"),
            "clear_ids_by_split": reside_sum["clear_ids_by_split"],
        },
        "hcgan_paired": {
            "total_pairs": hcgan_sum["total_pairs"],
            "valid_pairs": hcgan_sum["valid_pairs"],
            "invalid_pairs": hcgan_sum["invalid_pairs"],
            "duplicate_inputs": hcgan_sum["duplicate_inputs"],
            "split_counts": hcgan_sum["split_counts"],
        },
        "fo_haze_test": {
            "total_pairs": fo_sum["total_pairs"],
            "valid_pairs": fo_sum["valid_pairs"],
            "invalid_pairs": fo_sum["invalid_pairs"],
            "duplicate_inputs": fo_sum["duplicate_inputs"],
            "split_counts": fo_sum["split_counts"],
        },
        "smoke_unpaired": unpaired_sum,
        "leakage_checks": {
            "reside_train_val_clear_id_overlap": reside_id_leak,
            "hcgan_train_val_hash_overlap": hcgan_train_val_leak,
            "hcgan_vs_fo_haze_test_hash_overlap": hcgan_fo_leak,
            "smoke_unpaired_vs_fo_haze_test_hash_overlap": unpaired_sum["test_leak_count"],
            "smoke_unpaired_clear_overlapping_hcgan_val": unpaired_sum["valid_overlaps_hcgan_val"],
            "supervised_leakage_detected": (reside_id_leak + hcgan_train_val_leak + hcgan_fo_leak + unpaired_sum["test_leak_count"]) > 0,
        },
        "totals": {
            "paired_total": len(all_paired),
            "paired_valid": sum(1 for r in all_paired if r["pair_status"] == "VALID"),
            "paired_invalid": sum(1 for r in all_paired if r["pair_status"] != "VALID"),
            "unpaired_total": len(unpaired_rows),
        },
        "process_rss_mb": round(psutil.Process().memory_info().rss / (1024 ** 2), 2),
    }

    splits_path = meta_dir / "dataset_splits.json"
    splits_path.write_text(json.dumps(splits_summary, indent=2), encoding="utf-8")
    logger.info(
        "Validation complete | paired_valid=%d/%d | unpaired=%d | leakage=%s | rss=%.1f MB",
        splits_summary["totals"]["paired_valid"],
        splits_summary["totals"]["paired_total"],
        splits_summary["totals"]["unpaired_total"],
        splits_summary["leakage_checks"]["supervised_leakage_detected"],
        splits_summary["process_rss_mb"],
    )
    return splits_summary


if __name__ == "__main__":
    res = validate_all_datasets()
    print(json.dumps({k: v for k, v in res.items() if k != "reside_its"} | {
        "reside_its": {k: v for k, v in res["reside_its"].items() if k != "clear_ids_by_split"}
    }, indent=2))
