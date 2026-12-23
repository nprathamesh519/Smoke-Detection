"""Safe, streaming, resume-capable ZIP extraction for verified dataset archives."""

from __future__ import annotations

import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

from training.inspect_archives import inspect_workspace_archives, is_safe_zip_member
from utils.logger import get_storage_logger

logger = get_storage_logger()

DATASET_TARGET_MAP = {
    "RESIDE_ITS": Path("dataset/raw/reside/ITS"),
    "SMOKE_UNPAIRED": Path("dataset/raw/smoke/unpaired"),
    "HCGAN_PAIRED": Path("dataset/raw/smoke/paired"),
    "FO_HAZE_TEST": Path("dataset/raw/smoke/test"),
}


def _safe_target_file(target_root: Path, member_name: str) -> Path:
    if not is_safe_zip_member(member_name):
        raise ValueError(f"Unsafe ZIP member path detected: {member_name}")
    rel = Path(*[p for p in member_name.replace("\\", "/").split("/") if p])
    dest = (target_root / rel).resolve()
    try:
        dest.relative_to(target_root.resolve())
    except ValueError as exc:
        raise ValueError(f"Path traversal blocked for {member_name}") from exc
    return dest


def extract_archive_streaming(
    archive_path: Path,
    target_dir: Path,
    min_free_gb: float = 15.0,
    chunk_size: int = 1024 * 1024,
) -> Dict[str, Any]:
    """Stream-extract a ZIP archive to target_dir without loading the archive into RAM."""
    archive_path = archive_path.resolve()
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    extracted = 0
    skipped_existing = 0
    directories = 0

    with zipfile.ZipFile(archive_path, mode="r") as zf:
        infos = zf.infolist()
        total_uncompressed = sum(i.file_size for i in infos if not i.is_dir())
        disk = shutil.disk_usage(target_dir)
        free_gb = disk.free / (1024 ** 3)
        required_gb = total_uncompressed / (1024 ** 3)

        if free_gb < (required_gb + min_free_gb):
            raise RuntimeError(
                f"Insufficient SSD space for {archive_path.name}: free={free_gb:.2f} GB, "
                f"needed={required_gb:.2f} GB + {min_free_gb:.2f} GB margin."
            )

        for idx, info in enumerate(infos, start=1):
            if info.is_dir():
                directories += 1
                continue

            dest = _safe_target_file(target_dir, info.filename)
            dest.parent.mkdir(parents=True, exist_ok=True)

            # Resume-safe check: skip if identical-sized file already exists
            if dest.is_file() and dest.stat().st_size == info.file_size:
                skipped_existing += 1
                continue

            with zf.open(info, mode="r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=chunk_size)
            extracted += 1

            # Periodic SSD guard every 2,000 files
            if idx % 2000 == 0:
                cur_free_gb = shutil.disk_usage(target_dir).free / (1024 ** 3)
                if cur_free_gb < min_free_gb:
                    raise RuntimeError(
                        f"Stopping extraction early: free SSD dropped to {cur_free_gb:.2f} GB (< {min_free_gb:.2f} GB)."
                    )

    actual_files = sum(
        1 for p in target_dir.rglob("*") if p.is_file() and p.name != ".gitkeep"
    )
    expected_files = sum(1 for i in infos if not i.is_dir())
    verified = actual_files >= expected_files

    ram_used_mb = round(psutil.Process().memory_info().rss / (1024 ** 2), 2)
    logger.info(
        "Extraction complete | archive=%s | target=%s | extracted=%d | skipped=%d | verified=%s | rss=%.1f MB",
        archive_path.name,
        target_dir,
        extracted,
        skipped_existing,
        verified,
        ram_used_mb,
    )
    return {
        "archive_name": archive_path.name,
        "target_dir": str(target_dir),
        "expected_files": expected_files,
        "extracted_files": extracted,
        "skipped_existing": skipped_existing,
        "actual_files_on_disk": actual_files,
        "count_verified": verified,
        "status": "VERIFIED" if verified else "WARNING",
        "process_rss_mb": ram_used_mb,
    }


def extract_all_datasets(
    workspace_root: Optional[Path] = None,
    min_free_gb: float = 15.0,
) -> Dict[str, Any]:
    """Extract all verified workspace dataset archives into dataset/raw/."""
    root = (workspace_root or Path(__file__).resolve().parent.parent).resolve()
    inv_path = root / "dataset" / "metadata" / "archive_inventory.json"

    if inv_path.is_file():
        inventory = json.loads(inv_path.read_text(encoding="utf-8"))
    else:
        inventory = inspect_workspace_archives(workspace_root=root, verify_crc=True, write_outputs=True)

    if not inventory.get("disk_space_sufficient", False):
        raise RuntimeError(
            f"Insufficient SSD space ({inventory.get('available_ssd_gb')} GB free)."
        )

    results: List[Dict[str, Any]] = []
    for arc in inventory["archives"]:
        if arc["integrity_status"] != "VALID":
            raise RuntimeError(f"Archive {arc['archive_name']} failed integrity check: {arc['integrity_status']}")
        if arc["unsafe_paths"]:
            raise RuntimeError(f"Archive {arc['archive_name']} contains unsafe paths.")

        dtype = arc["detected_dataset_type"]
        rel_target = DATASET_TARGET_MAP.get(dtype)
        if rel_target is None:
            raise RuntimeError(
                f"Unrecognized dataset type '{dtype}' for {arc['archive_name']}; stopping for confirmation."
            )

        res = extract_archive_streaming(
            archive_path=Path(arc["archive_path"]),
            target_dir=root / rel_target,
            min_free_gb=min_free_gb,
        )
        res["dataset_type"] = dtype
        results.append(res)

    status_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "available_ssd_gb_after": round(shutil.disk_usage(root).free / (1024 ** 3), 2),
        "extractions": results,
    }
    out_path = root / "dataset" / "metadata" / "extraction_status.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(status_report, indent=2), encoding="utf-8")
    return status_report


if __name__ == "__main__":
    summary = extract_all_datasets()
    print(f"Extraction finished. Free SSD after extraction: {summary['available_ssd_gb_after']} GB")
    for item in summary["extractions"]:
        print(
            f" - {item['archive_name']} -> {item['target_dir']} | "
            f"extracted={item['extracted_files']}, skipped={item['skipped_existing']}, "
            f"on_disk={item['actual_files_on_disk']}/{item['expected_files']} ({item['status']})"
        )
