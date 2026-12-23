"""Additive FastAPI endpoints serving verified Phase 5 model evaluation & benchmark data."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.config import PROJECT_ROOT

router = APIRouter(prefix="/api/evaluation", tags=["Model Evaluation"])

EVAL_DIR = PROJECT_ROOT / "outputs" / "evaluation"


def _read_json_safe(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/summary", summary="Return real Phase 5 validation/test metrics and inference benchmark")
def get_evaluation_summary() -> dict:
    """Serve existing offline evaluation JSONs without rerunning held-out evaluation."""
    val_summary = _read_json_safe(EVAL_DIR / "validation_summary.json")
    benchmark = _read_json_safe(EVAL_DIR / "inference_benchmark.json")
    comp_dir = EVAL_DIR / "comparisons"
    comparisons = (
        [
            {"name": p.name, "url": f"/api/evaluation/images/{p.name}"}
            for p in sorted(comp_dir.glob("*.png"))
        ]
        if comp_dir.is_dir()
        else []
    )
    return {
        "available": val_summary is not None,
        "validation_summary": val_summary,
        "benchmark": benchmark,
        "comparison_images": comparisons,
    }


@router.get("/images/{filename}", summary="Serve a verified evaluation comparison contact sheet PNG")
def get_evaluation_comparison_image(filename: str) -> FileResponse:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+\.png", filename):
        raise HTTPException(status_code=400, detail="Invalid comparison image filename.")
    target = (EVAL_DIR / "comparisons" / filename).resolve()
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Evaluation image not found.")
    return FileResponse(path=str(target), media_type="image/png")
