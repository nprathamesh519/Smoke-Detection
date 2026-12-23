"""Validated configuration schema and loader for Phase 4 CNN training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAINING_CONFIG_PATH = PROJECT_ROOT / "config" / "training.yaml"


class TrainModelSection(BaseModel):
    name: str = "SmokeNet-Lite"
    input_width: int = Field(default=256, ge=32, le=2048)
    input_height: int = Field(default=256, ge=32, le=2048)


class TrainHyperparamsSection(BaseModel):
    epochs: int = Field(default=30, ge=1, le=1000)
    batch_size: int = Field(default=1, ge=1, le=64)
    gradient_accumulation_steps: int = Field(default=4, ge=1, le=64)
    learning_rate: float = Field(default=0.0001, gt=0.0, le=1.0)
    weight_decay: float = Field(default=0.00001, ge=0.0, le=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0, le=100.0)
    seed: int = 42
    early_stopping_patience: int = Field(default=7, ge=1, le=200)
    samples_per_epoch: Optional[int] = Field(default=None, ge=1)


class OptimizerSection(BaseModel):
    name: str = "AdamW"


class SchedulerSection(BaseModel):
    name: str = "CosineAnnealingLR"


class PrecisionSection(BaseModel):
    mode: str = "fp32"
    experimental_fp16: bool = False

    @field_validator("mode")
    @classmethod
    def _validate_mode(cls, val: str) -> str:
        norm = val.strip().lower()
        if norm not in ("fp32", "fp16"):
            raise ValueError(f"Unsupported training precision mode '{val}'. Use 'fp32' or 'fp16'.")
        return norm


class DatasetSection(BaseModel):
    manifest_path: str = "dataset/metadata/processed_paired_manifest.csv"
    balance_sources: bool = True
    reside_weight: float = Field(default=0.5, gt=0.0)
    hcgan_weight: float = Field(default=0.5, gt=0.0)


class AugmentationSection(BaseModel):
    enabled: bool = True
    horizontal_flip_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    vertical_flip_prob: float = Field(default=0.25, ge=0.0, le=1.0)
    rotate90_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    random_crop_prob: float = Field(default=0.0, ge=0.0, le=1.0)


class LossSection(BaseModel):
    charbonnier_weight: float = Field(default=0.70, ge=0.0, le=10.0)
    ssim_weight: float = Field(default=0.30, ge=0.0, le=10.0)
    charbonnier_eps: float = Field(default=1e-3, gt=0.0, le=1.0)


class LoaderSection(BaseModel):
    num_workers: int = Field(default=0, ge=0, le=8)
    pin_memory: bool = True
    persistent_workers: bool = False


class CheckpointSection(BaseModel):
    checkpoint_dir: str = "checkpoints"
    save_latest_every_epoch: bool = True
    save_best_model: bool = True


class TrainingConfig(BaseModel):
    model: TrainModelSection = Field(default_factory=TrainModelSection)
    training: TrainHyperparamsSection = Field(default_factory=TrainHyperparamsSection)
    optimizer: OptimizerSection = Field(default_factory=OptimizerSection)
    scheduler: SchedulerSection = Field(default_factory=SchedulerSection)
    precision: PrecisionSection = Field(default_factory=PrecisionSection)
    dataset: DatasetSection = Field(default_factory=DatasetSection)
    augmentation: AugmentationSection = Field(default_factory=AugmentationSection)
    loss: LossSection = Field(default_factory=LossSection)
    loader: LoaderSection = Field(default_factory=LoaderSection)
    checkpoint: CheckpointSection = Field(default_factory=CheckpointSection)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


def load_training_config(config_path: Optional[str | Path] = None) -> TrainingConfig:
    """Load and validate config/training.yaml."""
    path = Path(config_path) if config_path else DEFAULT_TRAINING_CONFIG_PATH
    if not path.is_file():
        return TrainingConfig()
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(raw).__name__}")
    return TrainingConfig(**raw)
