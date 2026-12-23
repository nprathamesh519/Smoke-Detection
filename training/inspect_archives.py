"""Memory-safe ZIP archive discovery, checksum, integrity, and structure inspection."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

from utils.logger import get_app_logger

logger = get_app_logger()

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
METADATA_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".xml"}
NESTED_ARCHIVE_EXTENSIONS = {".zip", ".tar", ".gz", ".bz2", ".7z", ".rar"}


@dataclass
class ArchiveInspectionResult:
    archive_name: str
    archive_path: str
    compressed_size_bytes: int
    compressed_size_mb: float
    sha256: str
    integrity_status: str
    corrupt_entry: Optional[str]
    unsafe_paths: List[str]
    total_entries: int
    file_count: int
    directory_count: int
    image_count: int
    metadata_file_count: int
    nested_archive_count: int
    estimated_extracted_bytes: int
    estimated_extracted_mb: float
    extension_counts: Dict[str, int]
    top_level_folders: Dict[str, int]
    folder_breakdown: Dict[str, Dict[str, Any]]
    metadata_files: List[str]
    metadata_previews: Dict[str, str]
    nested_archives: List[str]
    detected_dataset_type: str
    identification_confidence: str
    identification_reasons: List[str]
    recommended_target_dir: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_safe_zip_member(member_name: str) -> bool:
    """Validate that a ZIP member path does not escape target extraction directory."""
    if not member_name or "\x00" in member_name:
        return False
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        return False
    parts = PurePosixPath(normalized).parts
    if ".." in parts:
        return False
    return True


def compute_sha256_streaming(file_path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Compute SHA-256 without loading the archive into RAM."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _identify_dataset_from_contents(
    folder_breakdown: Dict[str, Dict[str, Any]],
    extension_counts: Dict[str, int],
    metadata_previews: Dict[str, str],
    image_count: int,
) -> tuple[str, str, List[str]]:
    """Identify dataset strictly from internal folders, file counts, and metadata previews."""
    folders_lower = {k.lower(): k for k in folder_breakdown.keys()}
    reasons: List[str] = []
    preview_text = "\n".join(metadata_previews.values()).lower()

    has_clear = any("clear" in f for f in folders_lower)
    has_hazy = any("hazy" in f for f in folders_lower)
    has_trans = any("trans" in f for f in folders_lower)

    # Check RESIDE ITS signature by internal folders + counts
    if has_clear and has_hazy and has_trans:
        clear_imgs = sum(v["images"] for k, v in folder_breakdown.items() if "clear" in k.lower())
        hazy_imgs = sum(v["images"] for k, v in folder_breakdown.items() if "hazy" in k.lower())
        trans_imgs = sum(v["images"] for k, v in folder_breakdown.items() if "trans" in k.lower())
        reasons.append(
            f"Detected clear ({clear_imgs} imgs), hazy ({hazy_imgs} imgs), and trans ({trans_imgs} imgs) folders."
        )
        if clear_imgs >= 1000 and hazy_imgs >= 10000 and trans_imgs >= 10000:
            reasons.append("Image counts match RESIDE-ITS scale (~1,399 clear / ~13,990 hazy / ~13,990 trans).")
            return "RESIDE_ITS", "HIGH", reasons
        return "RESIDE_LIKE_PAIRED", "MEDIUM", reasons

    # Check unpaired real smoke signature before paired checks
    has_real_smoke = any("real_smoke" in f or "nonsmoke" in f or "non_smoke" in f for f in folders_lower)
    if has_real_smoke and not has_hazy and not has_trans:
        reasons.append(
            f"Detected unpaired smoke/clear folders ({list(folder_breakdown.keys())}) without paired hazy/gt targets."
        )
        return "SMOKE_UNPAIRED", "HIGH", reasons

    # Check HCGAN paired train/val signature
    has_train = any("train" in f.split("/") for f in folders_lower)
    has_val = any(any(part in ("val", "valid", "validation") for part in f.split("/")) for f in folders_lower)
    if (has_train or has_val) and has_hazy and (has_clear or any("gt" in f or "target" in f for f in folders_lower)):
        reasons.append("Detected train/validation split directories with hazy/clear/GT subfolders.")
        if "hcgan" in preview_text or any("hcgan" in f for f in folders_lower):
            reasons.append("Metadata/folder references HCGAN.")
        return "HCGAN_PAIRED", "HIGH", reasons

    # Check Fo-Haze test signature
    has_test_like = any(
        any(tok in f for tok in ("haze", "hazy", "fog", "fo_haze", "fo-haze", "test"))
        for f in folders_lower
    )
    if has_test_like and (has_clear or any("gt" in f or "clear" in f or "clean" in f for f in folders_lower)):
        reasons.append("Detected paired hazy/clear evaluation folders without training splits.")
        return "FO_HAZE_TEST", "HIGH" if image_count <= 1000 else "MEDIUM", reasons

    # Check general unpaired smoke signature
    has_smoke_folder = any("smoke" in f for f in folders_lower)
    if has_smoke_folder:
        reasons.append(f"Detected smoke folders ({list(folder_breakdown.keys())[:8]}) for unpaired training.")
        return "SMOKE_UNPAIRED", "MEDIUM", reasons

    # Fallback inspection using folder names + image counts
    reasons.append(f"Unclassified internal folders: {list(folder_breakdown.keys())[:10]} ({image_count} images).")
    return "UNKNOWN", "LOW", reasons


def _recommend_target_dir(dataset_type: str) -> Optional[str]:
    mapping = {
        "RESIDE_ITS": "dataset/raw/reside/ITS",
        "SMOKE_UNPAIRED": "dataset/raw/smoke/unpaired",
        "HCGAN_PAIRED": "dataset/raw/smoke/paired",
        "FO_HAZE_TEST": "dataset/raw/smoke/test",
    }
    return mapping.get(dataset_type)


def inspect_single_archive(archive_path: Path, verify_crc: bool = True) -> ArchiveInspectionResult:
    """Inspect a single ZIP archive streamingly without extracting files to disk."""
    archive_path = archive_path.resolve()
    size_bytes = archive_path.stat().st_size
    size_mb = round(size_bytes / (1024 ** 2), 2)
    logger.info("Inspecting archive %s (%.2f MB)...", archive_path.name, size_mb)

    sha256 = compute_sha256_streaming(archive_path)

    ext_counts: Counter[str] = Counter()
    top_folders: Counter[str] = Counter()
    folder_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"files": 0, "images": 0, "bytes": 0, "samples": []}
    )
    unsafe_paths: List[str] = []
    metadata_files: List[str] = []
    metadata_previews: Dict[str, str] = {}
    nested_archives: List[str] = []

    total_entries = 0
    file_count = 0
    dir_count = 0
    image_count = 0
    estimated_bytes = 0
    integrity_status = "VALID"
    corrupt_entry: Optional[str] = None

    try:
        with zipfile.ZipFile(archive_path, mode="r") as zf:
            infos = zf.infolist()
            total_entries = len(infos)

            for info in infos:
                name = info.filename
                if not is_safe_zip_member(name):
                    unsafe_paths.append(name)

                if info.is_dir():
                    dir_count += 1
                    continue

                file_count += 1
                estimated_bytes += info.file_size
                norm = name.replace("\\", "/")
                parts = [p for p in norm.split("/") if p]
                top_key = parts[0] if len(parts) > 1 else "(root)"
                top_folders[top_key] += 1

                # Summarize up to 3 directory levels to keep inventory concise
                parent_parts = parts[:-1][:3]
                folder_key = "/".join(parent_parts) if parent_parts else "(root)"
                fstat = folder_stats[folder_key]
                fstat["files"] += 1
                fstat["bytes"] += info.file_size
                if len(fstat["samples"]) < 5:
                    fstat["samples"].append(parts[-1])

                suffix = Path(norm).suffix.lower() or "(no_ext)"
                ext_counts[suffix] += 1

                if suffix in IMAGE_EXTENSIONS:
                    image_count += 1
                    fstat["images"] += 1
                elif suffix in METADATA_EXTENSIONS or "readme" in parts[-1].lower():
                    metadata_files.append(norm)
                    if len(metadata_previews) < 10:
                        try:
                            with zf.open(info, "r") as mf:
                                raw_bytes = mf.read(4096)
                            metadata_previews[norm] = raw_bytes.decode("utf-8", errors="replace")
                        except Exception:
                            pass
                elif suffix in NESTED_ARCHIVE_EXTENSIONS:
                    nested_archives.append(norm)

            if verify_crc:
                bad_file = zf.testzip()
                if bad_file is not None:
                    integrity_status = "CORRUPT"
                    corrupt_entry = bad_file
    except zipfile.BadZipFile as exc:
        integrity_status = "CORRUPT"
        corrupt_entry = f"BadZipFile: {exc}"
    except Exception as exc:
        integrity_status = "ERROR"
        corrupt_entry = str(exc)

    folder_breakdown = {
        k: {
            "files": v["files"],
            "images": v["images"],
            "size_mb": round(v["bytes"] / (1024 ** 2), 2),
            "samples": v["samples"],
        }
        for k, v in sorted(folder_stats.items())
    }

    dataset_type, confidence, reasons = _identify_dataset_from_contents(
        folder_breakdown=folder_breakdown,
        extension_counts=dict(ext_counts),
        metadata_previews=metadata_previews,
        image_count=image_count,
    )
    if unsafe_paths:
        reasons.append(f"WARNING: {len(unsafe_paths)} unsafe ZIP path(s) detected.")

    return ArchiveInspectionResult(
        archive_name=archive_path.name,
        archive_path=str(archive_path),
        compressed_size_bytes=size_bytes,
        compressed_size_mb=size_mb,
        sha256=sha256,
        integrity_status=integrity_status,
        corrupt_entry=corrupt_entry,
        unsafe_paths=unsafe_paths,
        total_entries=total_entries,
        file_count=file_count,
        directory_count=dir_count,
        image_count=image_count,
        metadata_file_count=len(metadata_files),
        nested_archive_count=len(nested_archives),
        estimated_extracted_bytes=estimated_bytes,
        estimated_extracted_mb=round(estimated_bytes / (1024 ** 2), 2),
        extension_counts=dict(ext_counts.most_common()),
        top_level_folders=dict(top_folders.most_common()),
        folder_breakdown=folder_breakdown,
        metadata_files=metadata_files[:50],
        metadata_previews=metadata_previews,
        nested_archives=nested_archives,
        detected_dataset_type=dataset_type,
        identification_confidence=confidence,
        identification_reasons=reasons,
        recommended_target_dir=_recommend_target_dir(dataset_type),
    )


def inspect_workspace_archives(
    workspace_root: Optional[Path] = None,
    verify_crc: bool = True,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    """Discover and inspect all top-level ZIP archives in the workspace."""
    root = (workspace_root or Path(__file__).resolve().parent.parent).resolve()
    zip_files = sorted(root.glob("*.zip"), key=lambda p: p.name.lower())

    results: List[ArchiveInspectionResult] = [
        inspect_single_archive(zp, verify_crc=verify_crc) for zp in zip_files
    ]

    total_compressed_mb = round(sum(r.compressed_size_mb for r in results), 2)
    total_estimated_mb = round(sum(r.estimated_extracted_mb for r in results), 2)
    disk = shutil.disk_usage(root)
    free_gb = round(disk.free / (1024 ** 3), 2)
    estimated_gb = round(total_estimated_mb / 1024.0, 2)

    inventory = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "workspace_root": str(root),
        "archive_count": len(results),
        "total_compressed_mb": total_compressed_mb,
        "total_estimated_extracted_mb": total_estimated_mb,
        "total_estimated_extracted_gb": estimated_gb,
        "available_ssd_gb": free_gb,
        "disk_space_sufficient": free_gb > (estimated_gb + 20.0),
        "archives": [r.to_dict() for r in results],
    }

    if write_outputs:
        meta_path = root / "dataset" / "metadata" / "archive_inventory.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")

        report_path = root / "outputs" / "dataset_inspection_report.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(_render_inspection_markdown(inventory), encoding="utf-8")
        logger.info("Wrote %s and %s.", meta_path, report_path)

    return inventory


def _render_inspection_markdown(inventory: Dict[str, Any]) -> str:
    lines = [
        "# Dataset Archive Inspection Report",
        "",
        f"- **Generated (UTC):** {inventory['generated_at']}",
        f"- **Workspace Root:** `{inventory['workspace_root']}`",
        f"- **Archives Found:** {inventory['archive_count']}",
        f"- **Total Compressed Size:** {inventory['total_compressed_mb']:.2f} MB",
        f"- **Total Estimated Extracted Size:** {inventory['total_estimated_extracted_mb']:.2f} MB ({inventory['total_estimated_extracted_gb']:.2f} GB)",
        f"- **Available SSD Space:** {inventory['available_ssd_gb']:.2f} GB",
        f"- **Disk Space Sufficient:** {inventory['disk_space_sufficient']}",
        "",
        "---",
        "",
    ]
    for item in inventory["archives"]:
        lines.extend(
            [
                f"## `{item['archive_name']}`",
                "",
                f"- **Archive Size:** {item['compressed_size_mb']:.2f} MB ({item['compressed_size_bytes']:,} bytes)",
                f"- **SHA-256:** `{item['sha256']}`",
                f"- **ZIP Integrity Status:** **{item['integrity_status']}**"
                + (f" (corrupt entry: `{item['corrupt_entry']}`)" if item["corrupt_entry"] else ""),
                f"- **Unsafe Paths:** {len(item['unsafe_paths'])}",
                f"- **Total Files / Images / Metadata / Nested Archives:** "
                f"{item['file_count']:,} / {item['image_count']:,} / {item['metadata_file_count']} / {item['nested_archive_count']}",
                f"- **Estimated Extracted Size:** {item['estimated_extracted_mb']:.2f} MB",
                f"- **Detected Dataset Identity:** `{item['detected_dataset_type']}` (Confidence: **{item['identification_confidence']}**)",
                f"- **Recommended Raw Target:** `{item['recommended_target_dir']}`",
                f"- **Extension Counts:** `{item['extension_counts']}`",
                "- **Identification Reasons:**",
            ]
        )
        for reason in item["identification_reasons"]:
            lines.append(f"  - {reason}")
        lines.append("- **Detected Internal Folder Structure (up to depth 3):**")
        for folder, info in item["folder_breakdown"].items():
            lines.append(
                f"  - `{folder}` — {info['files']:,} files ({info['images']:,} images, {info['size_mb']:.2f} MB), samples: `{info['samples']}`"
            )
        if item["metadata_files"]:
            lines.append(f"- **Metadata / README Files:** `{item['metadata_files'][:20]}`")
        if item["nested_archives"]:
            lines.append(f"- **Nested Archives:** `{item['nested_archives']}`")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    summary = inspect_workspace_archives(verify_crc=True, write_outputs=True)
    print(f"Inspected {summary['archive_count']} archive(s). Total estimated extraction: {summary['total_estimated_extracted_gb']:.2f} GB. Free SSD: {summary['available_ssd_gb']:.2f} GB.")
    for arc in summary["archives"]:
        print(
            f" - {arc['archive_name']}: {arc['detected_dataset_type']} ({arc['identification_confidence']}) "
            f"| {arc['integrity_status']} | {arc['image_count']} images | {arc['estimated_extracted_mb']} MB"
        )
