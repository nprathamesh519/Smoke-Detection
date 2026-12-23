"""Local SSD dataset directory and archive inspection manager."""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.logger import get_storage_logger

logger = get_storage_logger()

EXPECTED_DATASET_ARCHIVES = (
    "SMOKE_unpaired_training.zip",
    "HCGAN_training_pairs.zip",
    "Fo_Haze_test_200.zip",
)

REQUIRED_DATASET_SUBDIRS = (
    "raw/smoke/unpaired",
    "raw/smoke/paired",
    "raw/smoke/test",
    "raw/reside/ITS",
    "processed/smoke/train",
    "processed/smoke/validation",
    "processed/smoke/test",
    "processed/reside/train",
    "processed/reside/validation",
    "processed/reside/test",
    "metadata",
)


@dataclass
class DiskUsageInfo:
    path: str
    total_gb: float
    used_gb: float
    free_gb: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LocalStorageManager:
    """Manages local SSD dataset directories, disk diagnostics, and safe file checks."""

    def __init__(self, project_root: Optional[str | Path] = None, dataset_dir: str | Path = "dataset") -> None:
        self.project_root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parent.parent
        raw_dataset_path = Path(dataset_dir)
        self.dataset_dir = (
            raw_dataset_path.resolve()
            if raw_dataset_path.is_absolute()
            else (self.project_root / raw_dataset_path).resolve()
        )

    def resolve_safe_path(self, relative_or_path: str | Path, base_dir: Optional[Path] = None) -> Path:
        """Resolve a path safely within base_dir (defaults to project_root) to prevent traversal."""
        root = (base_dir or self.project_root).resolve()
        candidate = Path(relative_or_path)
        resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Unsafe path outside allowed directory {root}: {relative_or_path}") from exc
        return resolved

    def ensure_dataset_structure(self) -> Dict[str, bool]:
        """Verify and create any missing local dataset subdirectories without touching existing files."""
        status: Dict[str, bool] = {}
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        for rel in REQUIRED_DATASET_SUBDIRS:
            target = self.dataset_dir / rel
            target.mkdir(parents=True, exist_ok=True)
            status[rel] = target.is_dir()
        return status

    def get_disk_usage(self, target_path: Optional[Path] = None) -> DiskUsageInfo:
        """Inspect available SSD storage for the dataset directory or project root."""
        probe = target_path or (self.dataset_dir if self.dataset_dir.exists() else self.project_root)
        usage = shutil.disk_usage(probe)
        gb = 1024 ** 3
        return DiskUsageInfo(
            path=str(probe),
            total_gb=round(usage.total / gb, 2),
            used_gb=round(usage.used / gb, 2),
            free_gb=round(usage.free / gb, 2),
        )

    def check_local_file_exists(self, file_path: str | Path) -> bool:
        """Check whether a local file exists and is a regular non-empty file."""
        p = Path(file_path)
        if not p.is_absolute():
            p = self.project_root / p
        return p.is_file() and p.stat().st_size > 0

    def find_dataset_archives(self) -> Dict[str, Dict[str, Any]]:
        """Locate expected dataset ZIP archives in dataset/raw or workspace root without modifying them."""
        results: Dict[str, Dict[str, Any]] = {}
        search_dirs: List[Path] = [
            self.dataset_dir / "raw" / "smoke" / "unpaired",
            self.dataset_dir / "raw" / "smoke" / "paired",
            self.dataset_dir / "raw" / "smoke" / "test",
            self.dataset_dir / "raw" / "reside" / "ITS",
            self.dataset_dir / "raw",
            self.project_root,
        ]
        for archive_name in EXPECTED_DATASET_ARCHIVES:
            found_path: Optional[Path] = None
            for folder in search_dirs:
                candidate = folder / archive_name
                if candidate.is_file():
                    found_path = candidate
                    break
            results[archive_name] = {
                "found": found_path is not None,
                "path": str(found_path) if found_path else None,
                "size_mb": round(found_path.stat().st_size / (1024 ** 2), 2) if found_path else None,
            }
        return results

    def get_directory_summary(self) -> Dict[str, Any]:
        """Return directory presence, file counts, disk usage, and archive detection."""
        subdirs_ok = all((self.dataset_dir / rel).is_dir() for rel in REQUIRED_DATASET_SUBDIRS)
        file_count = 0
        ext_meta = self.dataset_dir / "metadata" / "extraction_status.json"
        if ext_meta.is_file():
            try:
                import json

                data = json.loads(ext_meta.read_text(encoding="utf-8"))
                file_count = sum(int(item.get("actual_files_on_disk", 0)) for item in data.get("extractions", []))
            except Exception:
                file_count = 0
        elif self.dataset_dir.exists():
            # Fast fallback for small/unextracted workspaces
            for item in self.dataset_dir.rglob("*"):
                if item.is_file() and item.name != ".gitkeep":
                    file_count += 1
                    if file_count >= 5000:
                        break
        disk = self.get_disk_usage()
        archives = self.find_dataset_archives()
        return {
            "dataset_dir": str(self.dataset_dir),
            "exists": self.dataset_dir.is_dir(),
            "structure_complete": subdirs_ok,
            "dataset_file_count": file_count,
            "disk_usage": disk.to_dict(),
            "expected_archives": archives,
        }
