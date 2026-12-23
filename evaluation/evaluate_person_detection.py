"""Isolated Phase B & C evaluation for YOLOv8n person detection on original vs SmokeNet-Lite enhanced frames."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import get_settings
from backend.services.frame_processor import FrameProcessor
from backend.services.model_service import ModelService
from backend.services.person_detection_service import PersonDetectionService

REPORTS_DIR = PROJECT_ROOT / "reports"
PAIRED_MANIFEST = PROJECT_ROOT / "dataset" / "metadata" / "processed_paired_manifest.csv"
UNPAIRED_MANIFEST = PROJECT_ROOT / "dataset" / "metadata" / "unpaired_manifest.csv"


def _load_sample_paths(limit_fohaze: int = 20, limit_real_smoke: int = 20) -> Dict[str, List[Dict[str, str]]]:
    fohaze: List[Dict[str, str]] = []
    if PAIRED_MANIFEST.is_file():
        with PAIRED_MANIFEST.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if "fo_haze" in (row.get("dataset_name") or "").lower():
                    fohaze.append(row)
                    if len(fohaze) >= limit_fohaze:
                        break

    real_smoke: List[Dict[str, str]] = []
    if UNPAIRED_MANIFEST.is_file():
        with UNPAIRED_MANIFEST.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if "smoke" in (row.get("image_type") or "").lower():
                    real_smoke.append(row)
                    if len(real_smoke) >= limit_real_smoke:
                        break
    return {"fo_haze": fohaze, "real_smoke": real_smoke}


def run_evaluation() -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    settings = get_settings()

    model_svc = ModelService(settings=settings)
    model_svc.load_model()
    processor = FrameProcessor(model_service=model_svc, settings=settings)

    t_load0 = time.perf_counter()
    detector = PersonDetectionService(confidence_threshold=0.35, iou_threshold=0.45)
    loaded = detector.ensure_loaded()
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    if not loaded:
        raise RuntimeError(f"YOLOv8n failed to load: {detector.get_status().get('last_error')}")

    # Warmup pass on blank frame + measure false positives on blank frames
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    blank_dets, blank_ms = detector.detect(blank)

    samples = _load_sample_paths(limit_fohaze=20, limit_real_smoke=20)
    orig_dets_total = 0
    enh_dets_total = 0
    clear_dets_total = 0
    latencies_ms: List[float] = []
    evaluated_fohaze = 0

    for row in samples["fo_haze"]:
        hazy_rel = row.get("processed_input_path") or ""
        clear_rel = row.get("processed_target_path") or ""
        hazy_path = PROJECT_ROOT / hazy_rel if hazy_rel else None
        clear_path = PROJECT_ROOT / clear_rel if clear_rel else None
        if not hazy_path or not hazy_path.is_file():
            continue
        hazy_bgr = cv2.imread(str(hazy_path))
        if hazy_bgr is None:
            continue

        d_orig, ms_o = detector.detect(hazy_bgr)
        pkg = processor.process_bgr(hazy_bgr, frame_seq=evaluated_fohaze + 1)
        d_enh, ms_e = detector.detect(pkg.enhanced_bgr if pkg.enhanced_bgr is not None else hazy_bgr)

        orig_dets_total += len(d_orig)
        enh_dets_total += len(d_enh)
        latencies_ms.extend([ms_o, ms_e])
        evaluated_fohaze += 1

        if clear_path and clear_path.is_file():
            clear_bgr = cv2.imread(str(clear_path))
            if clear_bgr is not None:
                d_clr, _ = detector.detect(clear_bgr)
                clear_dets_total += len(d_clr)

    real_smoke_eval = 0
    real_orig_dets = 0
    real_enh_dets = 0
    for row in samples["real_smoke"]:
        img_rel = row.get("image_path") or row.get("file_path") or ""
        p = PROJECT_ROOT / img_rel if img_rel else None
        if not p or not p.is_file():
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        d_o, ms_o = detector.detect(bgr)
        pkg = processor.process_bgr(bgr, frame_seq=real_smoke_eval + 1)
        d_e, ms_e = detector.detect(pkg.enhanced_bgr if pkg.enhanced_bgr is not None else bgr)
        real_orig_dets += len(d_o)
        real_enh_dets += len(d_e)
        latencies_ms.extend([ms_o, ms_e])
        real_smoke_eval += 1

    vram_alloc_mb = (
        round(torch.cuda.memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
    )
    avg_infer_ms = round(float(np.mean(latencies_ms)), 2) if latencies_ms else round(blank_ms, 2)

    report = {
        "model": detector.get_status(),
        "load_ms": round(load_ms, 2),
        "blank_frame_detections": len(blank_dets),
        "blank_frame_infer_ms": round(blank_ms, 2),
        "avg_infer_ms": avg_infer_ms,
        "approx_fps": round(1000.0 / avg_infer_ms, 2) if avg_infer_ms > 0 else 0.0,
        "cuda_allocated_mb": vram_alloc_mb,
        "fo_haze_evaluated": evaluated_fohaze,
        "fo_haze_original_detections": orig_dets_total,
        "fo_haze_enhanced_detections": enh_dets_total,
        "fo_haze_clear_reference_detections": clear_dets_total,
        "real_smoke_evaluated": real_smoke_eval,
        "real_smoke_original_detections": real_orig_dets,
        "real_smoke_enhanced_detections": real_enh_dets,
        "ground_truth_annotations_present": False,
    }

    md = f"""# Person Detection Evaluation Report (Phase B & C)

**Model:** `YOLOv8n` (`{detector.weights_path.name}`, `class=0` person only)  
**Size:** `{detector.get_status().get('model_size_mb')}` MB  
**Device:** `{detector.get_status().get('device')}` | **Confidence:** `0.35` | **IoU:** `0.45`  
**CUDA Allocated (SmokeNet-Lite + YOLOv8n):** `{vram_alloc_mb} MB`

## 1. Latency & Sanity Checks (Measured)
- **YOLOv8n Load Time:** `{report['load_ms']} ms`
- **Blank Frame False Positives:** `{report['blank_frame_detections']}` detections (`{report['blank_frame_infer_ms']} ms`)
- **Average Person Detection Inference:** `{avg_infer_ms} ms` (~`{report['approx_fps']} FPS`)

## 2. Original vs SmokeNet-Lite Enhanced Comparison (Unannotated Restoration Subsets)
- **Fo-Haze Sample ({evaluated_fohaze} pairs):**
  - Detections on Original Hazy: `{orig_dets_total}`
  - Detections on SmokeNet-Lite Enhanced: `{enh_dets_total}`
  - Detections on Clear Reference: `{clear_dets_total}`
- **Unpaired Real Smoke Sample ({real_smoke_eval} images):**
  - Detections on Original Smoke: `{real_orig_dets}`
  - Detections on SmokeNet-Lite Enhanced: `{real_enh_dets}`

## 3. Ground-Truth Annotation Limitation (Honest Reporting)
- **Precision / Recall / F1 / mAP@50 / mAP@50:95:** **Incomplete — Not Available on existing datasets.**
- Existing project datasets (`RESIDE ITS`, `HCGAN`, `Fo-Haze`, `SMOKE_unpaired_training`) contain **0** person bounding-box annotations.
- In accordance with strict evaluation rules, unannotated images are **not** treated as ground truth and accuracy percentages are **not** fabricated.
"""
    (REPORTS_DIR / "person_detection_evaluation.md").write_text(md, encoding="utf-8")
    (REPORTS_DIR / "person_detection_evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run_evaluation(), indent=2))
