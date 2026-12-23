"""Controlled robustness perturbations and failure-mode analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from evaluation.image_quality import inspect_prediction_quality
from evaluation.metrics import compute_pair_metrics, summarize_paired_records
from evaluation.visual_analysis import _load_rgb_tensor
from models.cnn_model import SmokeNetLite


def run_robustness_suite(
    model: SmokeNetLite,
    sample_records: List[Dict[str, Any]],
    workspace_root: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Run controlled synthetic perturbations on a validation subset (kept separate from real metrics)."""
    model.eval()
    scenarios = [
        ("baseline_clean_val", lambda x: x, None),
        ("brightness_low_0.7x", lambda x: torch.clamp(x * 0.7, 0.0, 1.0), None),
        ("brightness_high_1.3x", lambda x: torch.clamp(x * 1.3, 0.0, 1.0), None),
        ("contrast_low_0.6x", lambda x: torch.clamp((x - 0.5) * 0.6 + 0.5, 0.0, 1.0), None),
        ("contrast_high_1.4x", lambda x: torch.clamp((x - 0.5) * 1.4 + 0.5, 0.0, 1.0), None),
        ("gaussian_noise_0.02", lambda x: torch.clamp(x + torch.randn_like(x) * 0.02, 0.0, 1.0), None),
        ("gaussian_noise_0.05", lambda x: torch.clamp(x + torch.randn_like(x) * 0.05, 0.0, 1.0), None),
        ("resolution_128x128", None, (128, 128)),
        ("resolution_384x384", None, (384, 384)),
    ]

    torch.manual_seed(42)
    results: Dict[str, Any] = {}

    with torch.inference_mode():
        for name, fn, resize_hw in scenarios:
            scenario_rows: List[Dict[str, Any]] = []
            failure_flags: List[str] = []

            for rec in sample_records:
                inp = _load_rgb_tensor(workspace_root / rec["processed_input_path"])
                tgt = _load_rgb_tensor(workspace_root / rec["processed_target_path"])

                if resize_hw is not None:
                    inp_mod = F.interpolate(inp, size=resize_hw, mode="bilinear", align_corners=False)
                    tgt_mod = F.interpolate(tgt, size=resize_hw, mode="bilinear", align_corners=False)
                else:
                    inp_mod = fn(inp)
                    tgt_mod = tgt

                pred_dev = model(inp_mod.to(device))
                if device.type == "cuda":
                    torch.cuda.synchronize()
                pred = pred_dev.detach().cpu()
                del pred_dev
                m = compute_pair_metrics(inp_mod, pred, tgt_mod)
                q = inspect_prediction_quality(
                    inp_mod,
                    pred,
                    expected_shape=tuple(tgt_mod.shape),
                    psnr_improvement=m["psnr_improvement"],
                )
                failure_flags.extend(q["flags"])
                scenario_rows.append(
                    {
                        "pair_id": rec["pair_id"],
                        **m,
                    }
                )

            agg = summarize_paired_records(scenario_rows)
            results[name] = {
                "pairs_tested": agg["total_pairs"],
                "mean_psnr_improvement_db": agg["metrics"]["psnr_improvement"]["mean"],
                "mean_enhanced_psnr_db": agg["metrics"]["enhanced_psnr"]["mean"],
                "mean_enhanced_ssim": agg["metrics"]["enhanced_ssim"]["mean"],
                "negative_psnr_count": agg["negative_psnr_improvement_count"],
                "flag_count": len(failure_flags),
                "sample_flags": sorted(set(failure_flags))[:10],
            }

    return results


def write_failure_analysis_report(
    reside_records: List[Dict[str, Any]],
    hcgan_records: List[Dict[str, Any]],
    fo_haze_records: List[Dict[str, Any]],
    robustness_results: Dict[str, Any],
    quality_flags_summary: Dict[str, int],
    out_path: Path,
) -> Path:
    """Compile genuine failure modes, haze-density stratification, and perturbation results."""
    # Stratify RESIDE validation by haze difficulty (input PSNR terciles)
    sorted_reside = sorted(reside_records, key=lambda r: float(r["input_psnr"]))
    n = len(sorted_reside)
    t1 = n // 3
    t2 = (2 * n) // 3
    density_buckets = {
        "Heavy Haze (Lowest 1/3 Input PSNR)": summarize_paired_records(sorted_reside[:t1]),
        "Medium Haze (Middle 1/3 Input PSNR)": summarize_paired_records(sorted_reside[t1:t2]),
        "Light Haze (Highest 1/3 Input PSNR)": summarize_paired_records(sorted_reside[t2:]),
    }

    lines = [
        "# Failure Analysis & Robustness Evaluation Report",
        "",
        "## 1. Real Dataset Quality Failure & Negative-Improvement Summary",
        "",
        f"- **RESIDE Validation (1,400 pairs):** Negative PSNR improvements = {sum(1 for r in reside_records if float(r['psnr_improvement']) < 0)} | "
        f"Negative SSIM improvements = {sum(1 for r in reside_records if float(r['ssim_improvement']) < 0)}",
        f"- **HCGAN Validation (44 pairs):** Negative PSNR improvements = {sum(1 for r in hcgan_records if float(r['psnr_improvement']) < 0)} | "
        f"Negative SSIM improvements = {sum(1 for r in hcgan_records if float(r['ssim_improvement']) < 0)}",
        f"- **Fo-Haze Test (200 pairs):** Negative PSNR improvements = {sum(1 for r in fo_haze_records if float(r['psnr_improvement']) < 0)} | "
        f"Negative SSIM improvements = {sum(1 for r in fo_haze_records if float(r['ssim_improvement']) < 0)}",
        f"- **Automated Quality Flag Counts Across All Evaluated Pairs:** `{quality_flags_summary}`",
        "",
        "## 2. Haze Density Stratification (RESIDE Validation)",
        "",
        "| Density Bucket | Pairs | Input PSNR -> Enhanced PSNR (dB) | Avg Gain (dB) | Input SSIM -> Enhanced SSIM |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for bname, bsum in density_buckets.items():
        bm = bsum["metrics"]
        lines.append(
            f"| {bname} | {bsum['total_pairs']} | "
            f"{bm['input_psnr']['mean']:.2f} -> {bm['enhanced_psnr']['mean']:.2f} | "
            f"{bm['psnr_improvement']['mean']:+.2f} | "
            f"{bm['input_ssim']['mean']:.4f} -> {bm['enhanced_ssim']['mean']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Controlled Synthetic Perturbation Results (Separate from Real Dataset Metrics)",
            "",
            "| Perturbation Scenario | Pairs | Enhanced PSNR (dB) | Avg PSNR Gain (dB) | Enhanced SSIM | Negative Gains | Flags |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for sname, sdata in robustness_results.items():
        lines.append(
            f"| `{sname}` | {sdata['pairs_tested']} | {sdata['mean_enhanced_psnr_db']:.2f} | "
            f"{sdata['mean_psnr_improvement_db']:+.2f} | {sdata['mean_enhanced_ssim']:.4f} | "
            f"{sdata['negative_psnr_count']} | `{sdata['sample_flags']}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Honest Limitations & Failure Observations",
            "",
            "- Dense/opaque smoke regions where background texture is completely occluded cannot be physically recovered from single frames.",
            "- Unseen lighting/smoke distributions (e.g., held-out Fo-Haze test sequences) can yield lower or negative PSNR gains when smoke color/density differs from training.",
            "- Extreme synthetic brightness/contrast shifts or additive Gaussian noise (`sigma=0.05`) reduce restoration PSNR when the input deviates from normal camera exposure.",
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
