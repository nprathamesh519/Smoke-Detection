"""Memory-efficient on-demand paired Dataset, paired augmentations, and source-balanced DataLoader."""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from training.train_config import PROJECT_ROOT, TrainingConfig
from utils.logger import get_app_logger

logger = get_app_logger()


def describe_dataset_status(dataset_root: str | Path = "dataset") -> dict:
    """Report dataset manifest readiness without loading images into RAM."""
    root = Path(dataset_root).resolve()
    manifest = root / "metadata" / "processed_paired_manifest.csv"
    return {
        "phase": "Phase 4",
        "ready_for_training": manifest.is_file(),
        "dataset_root": str(root),
        "manifest_path": str(manifest),
        "message": "Processed paired manifest ready." if manifest.is_file() else "Missing processed_paired_manifest.csv.",
    }


class PairedAugmentation:
    """Identical geometric augmentations applied simultaneously to hazy input and clear target."""

    def __init__(
        self,
        enabled: bool = True,
        horizontal_flip_prob: float = 0.5,
        vertical_flip_prob: float = 0.25,
        rotate90_prob: float = 0.5,
        random_crop_prob: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        self.enabled = enabled
        self.horizontal_flip_prob = horizontal_flip_prob
        self.vertical_flip_prob = vertical_flip_prob
        self.rotate90_prob = rotate90_prob
        self.random_crop_prob = random_crop_prob
        self.rng = random.Random(seed)

    def __call__(self, inp_img: Image.Image, tgt_img: Image.Image) -> Tuple[Image.Image, Image.Image]:
        if not self.enabled:
            return inp_img, tgt_img

        if inp_img.size != tgt_img.size:
            raise ValueError(f"Paired image dimensions differ: input={inp_img.size}, target={tgt_img.size}")

        if self.rng.random() < self.horizontal_flip_prob:
            inp_img = ImageOps.mirror(inp_img)
            tgt_img = ImageOps.mirror(tgt_img)

        if self.rng.random() < self.vertical_flip_prob:
            inp_img = ImageOps.flip(inp_img)
            tgt_img = ImageOps.flip(tgt_img)

        if self.rng.random() < self.rotate90_prob:
            k = self.rng.choice((1, 2, 3))
            angle = k * 90
            inp_img = inp_img.rotate(angle)
            tgt_img = tgt_img.rotate(angle)

        if self.random_crop_prob > 0.0 and self.rng.random() < self.random_crop_prob:
            w, h = inp_img.size
            crop_w = max(32, int(round(w * 0.875)))
            crop_h = max(32, int(round(h * 0.875)))
            if w > crop_w and h > crop_h:
                x0 = self.rng.randint(0, w - crop_w)
                y0 = self.rng.randint(0, h - crop_h)
                box = (x0, y0, x0 + crop_w, y0 + crop_h)
                inp_img = inp_img.crop(box).resize((w, h), resample=Image.Resampling.BILINEAR)
                tgt_img = tgt_img.crop(box).resize((w, h), resample=Image.Resampling.BILINEAR)

        return inp_img, tgt_img


class PairedSmokeDataset(Dataset):
    """On-demand PyTorch Dataset reading processed RGB image pairs from disk."""

    def __init__(
        self,
        records: Sequence[Dict[str, str]],
        workspace_root: Optional[Path] = None,
        transform: Optional[PairedAugmentation] = None,
        expected_size: Optional[Tuple[int, int]] = (256, 256),
    ) -> None:
        self.root = (workspace_root or PROJECT_ROOT).resolve()
        self.records = list(records)
        self.transform = transform
        self.expected_size = expected_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        in_path = self.root / rec["processed_input_path"]
        tg_path = self.root / rec["processed_target_path"]

        with Image.open(in_path) as im_in:
            inp_rgb = ImageOps.exif_transpose(im_in).convert("RGB")
        with Image.open(tg_path) as im_tg:
            tgt_rgb = ImageOps.exif_transpose(im_tg).convert("RGB")

        if inp_rgb.size != tgt_rgb.size:
            raise ValueError(
                f"Input/target dimension mismatch for {rec['pair_id']}: {inp_rgb.size} vs {tgt_rgb.size}"
            )
        if self.expected_size is not None and inp_rgb.size != self.expected_size:
            raise ValueError(
                f"Unexpected image size for {rec['pair_id']}: got {inp_rgb.size}, expected {self.expected_size}"
            )

        if self.transform is not None:
            inp_rgb, tgt_rgb = self.transform(inp_rgb, tgt_rgb)

        inp_arr = np.asarray(inp_rgb, dtype=np.float32) / 255.0
        tgt_arr = np.asarray(tgt_rgb, dtype=np.float32) / 255.0

        inp_tensor = torch.from_numpy(np.ascontiguousarray(inp_arr)).permute(2, 0, 1)
        tgt_tensor = torch.from_numpy(np.ascontiguousarray(tgt_arr)).permute(2, 0, 1)

        return {
            "input": inp_tensor,
            "target": tgt_tensor,
            "pair_id": rec["pair_id"],
            "dataset_name": rec["dataset_name"],
            "split": rec["split"],
        }


def load_manifest_records(
    manifest_path: Optional[str | Path] = None,
    workspace_root: Optional[Path] = None,
    split: Optional[str] = None,
    dataset_names: Optional[Sequence[str]] = None,
    exclude_dataset_names: Optional[Sequence[str]] = None,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Read rows from processed_paired_manifest.csv without caching image pixels."""
    root = (workspace_root or PROJECT_ROOT).resolve()
    m_path = Path(manifest_path) if manifest_path else (root / "dataset" / "metadata" / "processed_paired_manifest.csv")
    if not m_path.is_absolute():
        m_path = (root / m_path).resolve()
    if not m_path.is_file():
        raise FileNotFoundError(f"Processed paired manifest not found: {m_path}")

    allowed_ds = set(dataset_names) if dataset_names else None
    excluded_ds = set(exclude_dataset_names) if exclude_dataset_names else set()

    rows: List[Dict[str, str]] = []
    with m_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if split is not None and row["split"] != split:
                continue
            ds = row["dataset_name"]
            if allowed_ds is not None and ds not in allowed_ds:
                continue
            if ds in excluded_ds:
                continue
            rows.append(row)

    if max_samples is not None and len(rows) > max_samples:
        # Take a deterministic stratified slice across datasets when building small subsets
        by_ds: Dict[str, List[Dict[str, str]]] = {}
        for r in rows:
            by_ds.setdefault(r["dataset_name"], []).append(r)
        rng = random.Random(seed)
        selected: List[Dict[str, str]] = []
        per_ds = max(1, max_samples // max(1, len(by_ds)))
        for ds_key in sorted(by_ds.keys()):
            pool = list(by_ds[ds_key])
            rng.shuffle(pool)
            selected.extend(pool[:per_ds])
        if len(selected) < max_samples:
            remaining = [r for r in rows if r not in selected]
            rng.shuffle(remaining)
            selected.extend(remaining[: max_samples - len(selected)])
        rows = selected[:max_samples]

    return rows


def create_balanced_sampler(
    records: Sequence[Dict[str, str]],
    reside_weight: float = 0.5,
    hcgan_weight: float = 0.5,
    num_samples: Optional[int] = None,
    seed: int = 42,
) -> WeightedRandomSampler:
    """Create a source-balanced WeightedRandomSampler (~50% RESIDE_ITS, ~50% HCGAN_PAIRED)."""
    counts = Counter(r["dataset_name"] for r in records)
    if not counts:
        raise ValueError("Cannot create sampler from empty record list.")

    target_weights = {
        "RESIDE_ITS": float(reside_weight),
        "HCGAN_PAIRED": float(hcgan_weight),
    }

    sample_weights: List[float] = []
    for r in records:
        ds = r["dataset_name"]
        ds_target = target_weights.get(ds, 1.0 / max(1, len(counts)))
        sample_weights.append(ds_target / counts[ds])

    generator = torch.Generator()
    generator.manual_seed(seed)
    n_draws = num_samples if num_samples is not None else len(records)

    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=n_draws,
        replacement=True,
        generator=generator,
    )


def build_training_dataloader(
    config: TrainingConfig,
    workspace_root: Optional[Path] = None,
    use_cuda: bool = False,
    max_samples: Optional[int] = None,
    epoch_seed_offset: int = 0,
) -> Tuple[DataLoader, PairedSmokeDataset]:
    """Build the training DataLoader with source balancing and paired augmentation."""
    root = (workspace_root or PROJECT_ROOT).resolve()
    records = load_manifest_records(
        manifest_path=config.dataset.manifest_path,
        workspace_root=root,
        split="train",
        exclude_dataset_names=["FO_HAZE_TEST"],
        max_samples=max_samples,
        seed=config.training.seed,
    )
    if not records:
        raise RuntimeError("No training records found in processed_paired_manifest.csv.")

    aug = PairedAugmentation(
        enabled=config.augmentation.enabled,
        horizontal_flip_prob=config.augmentation.horizontal_flip_prob,
        vertical_flip_prob=config.augmentation.vertical_flip_prob,
        rotate90_prob=config.augmentation.rotate90_prob,
        random_crop_prob=config.augmentation.random_crop_prob,
        seed=config.training.seed + epoch_seed_offset,
    )
    dataset = PairedSmokeDataset(
        records=records,
        workspace_root=root,
        transform=aug,
        expected_size=(config.model.input_width, config.model.input_height),
    )

    sampler = None
    shuffle = True
    if config.dataset.balance_sources:
        present_sources = {r["dataset_name"] for r in records}
        if len(present_sources) > 1:
            sampler = create_balanced_sampler(
                records=records,
                reside_weight=config.dataset.reside_weight,
                hcgan_weight=config.dataset.hcgan_weight,
                num_samples=config.training.samples_per_epoch or len(records),
                seed=config.training.seed + epoch_seed_offset,
            )
            shuffle = False

    loader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=config.loader.num_workers,
        pin_memory=(config.loader.pin_memory and use_cuda),
        persistent_workers=(config.loader.persistent_workers and config.loader.num_workers > 0),
    )
    return loader, dataset


def build_eval_dataloader(
    config: TrainingConfig,
    split: str,
    dataset_name: Optional[str] = None,
    workspace_root: Optional[Path] = None,
    use_cuda: bool = False,
    max_samples: Optional[int] = None,
) -> Tuple[DataLoader, PairedSmokeDataset]:
    """Build a deterministic validation or Fo-Haze test DataLoader (no augmentation)."""
    root = (workspace_root or PROJECT_ROOT).resolve()
    ds_filter = [dataset_name] if dataset_name else None
    excluded = ["FO_HAZE_TEST"] if split != "test" else None
    records = load_manifest_records(
        manifest_path=config.dataset.manifest_path,
        workspace_root=root,
        split=split,
        dataset_names=ds_filter,
        exclude_dataset_names=excluded,
        max_samples=max_samples,
        seed=config.training.seed,
    )
    dataset = PairedSmokeDataset(
        records=records,
        workspace_root=root,
        transform=None,
        expected_size=(config.model.input_width, config.model.input_height),
    )
    loader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.loader.num_workers,
        pin_memory=(config.loader.pin_memory and use_cuda),
        persistent_workers=False,
    )
    return loader, dataset
