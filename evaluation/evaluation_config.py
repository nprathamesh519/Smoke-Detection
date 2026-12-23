"""Configuration schema for Phase 5 evaluation and benchmarking."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class EvaluationConfig(BaseModel):
    """Settings for model evaluation, qualitative inspection, robustness, and benchmarks."""

    checkpoint_path: str = "checkpoints/best_model.pth"
    paired_manifest_path: str = "dataset/metadata/processed_paired_manifest.csv"
    unpaired_manifest_path: str = "dataset/metadata/unpaired_manifest.csv"
    output_dir: str = "outputs/evaluation"
    precision: str = "fp32"
    device: str = "auto"
    random_seed: int = 42
    real_smoke_sample_count: int = Field(default=16, ge=1, le=200)
    robustness_sample_count: int = Field(default=20, ge=1, le=200)
    benchmark_resolutions: List[Tuple[int, int]] = Field(
        default_factory=lambda: [(256, 256), (512, 512), (1280, 720)]
    )
    benchmark_warmup_iters: int = Field(default=3, ge=1, le=50)
    benchmark_measure_iters: int = Field(default=10, ge=1, le=100)
