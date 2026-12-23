"""Phase 5 end-to-end evaluation orchestrator for trained SmokeNet-Lite (best_model.pth)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from evaluation.benchmark import run_inference_benchmarks
from evaluation.domain_analysis import analyze_domain_performance
from evaluation.evaluation_config import PROJECT_ROOT, EvaluationConfig
from evaluation.image_quality import inspect_prediction_quality
from evaluation.metrics import compute_pair_metrics, summarize_paired_records
from evaluation.robustness import run_robustness_suite, write_failure_analysis_report
from evaluation.visual_analysis import (
    _load_rgb_tensor,
    generate_paired_comparison_sheet,
    run_real_smoke_qualitative_evaluation,
)
from models.cnn_model import SmokeNetLite
from training.dataset_loader import load_manifest_records
from training.training_utils import compute_manifest_hash, load_training_checkpoint
from utils.logger import get_app_logger
from utils.model_utils import count_model_parameters

logger = get_app_logger()

PER_IMAGE_CSV_COLUMNS = [
    "pair_id",
    "dataset_name",
    "split",
    "input_path",
    "target_path",
    "input_psnr",
    "enhanced_psnr",
    "psnr_improvement",
    "input_ssim",
    "enhanced_ssim",
    "ssim_improvement",
    "input_mae",
    "enhanced_mae",
    "mae_reduction",
    "input_mse",
    "enhanced_mse",
    "quality_passed",
    "quality_flags",
]


def _evaluate_paired_records(
    model: SmokeNetLite,
    records: List[Dict[str, str]],
    workspace_root: Path,
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Counter[str]]:
    """Evaluate all paired images in FP32 and collect per-image metrics and quality flags."""
    model.eval()
    rows: List[Dict[str, Any]] = []
    flag_counter: Counter[str] = Counter()

    with torch.inference_mode():
        for idx, rec in enumerate(records, start=1):
            in_abs = workspace_root / rec["processed_input_path"]
            tg_abs = workspace_root / rec["processed_target_path"]
            inp_cpu = _load_rgb_tensor(in_abs)
            tgt_cpu = _load_rgb_tensor(tg_abs)

            inp_dev = inp_cpu.to(device)
            pred_dev = model(inp_dev)
            if device.type == "cuda":
                torch.cuda.synchronize()
            pred_cpu = pred_dev.detach().cpu()
            del inp_dev, pred_dev

            m = compute_pair_metrics(inp_cpu, pred_cpu, tgt_cpu)
            q = inspect_prediction_quality(
                inp_cpu,
                pred_cpu,
                expected_shape=tuple(tgt_cpu.shape),
                psnr_improvement=m["psnr_improvement"],
            )
            for fl in q["flags"]:
                flag_counter[fl.split(":")[0]] += 1

            rows.append(
                {
                    "pair_id": rec["pair_id"],
                    "dataset_name": rec["dataset_name"],
                    "split": rec["split"],
                    "input_path": rec["processed_input_path"],
                    "target_path": rec["processed_target_path"],
                    **m,
                    "quality_passed": q["passed"],
                    "quality_flags": ";".join(q["flags"]) if q["flags"] else "OK",
                }
            )
            del inp_cpu, tgt_cpu, pred_cpu
            if idx % 200 == 0:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    summary = summarize_paired_records(rows)
    return rows, summary, flag_counter


def _write_metrics_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PER_IMAGE_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _merge_manifest_paths(csv_rows: List[Dict[str, Any]], manifest_rows: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    by_id = {r["pair_id"]: r for r in manifest_rows}
    merged = []
    for row in csv_rows:
        m = by_id[row["pair_id"]]
        merged.append({**row, **m})
    return merged


def _format_stats_table(title: str, summary: Dict[str, Any]) -> List[str]:
    m = summary["metrics"]
    lines = [
        f"### {title} ({summary['total_pairs']} pairs)",
        "",
        f"- **Negative PSNR Improvements:** {summary['negative_psnr_improvement_count']} / {summary['total_pairs']}",
        f"- **Negative SSIM Improvements:** {summary['negative_ssim_improvement_count']} / {summary['total_pairs']}",
        "",
        "| Metric | Mean | Median | Std Dev | Min | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for metric_name in (
        "input_psnr",
        "enhanced_psnr",
        "psnr_improvement",
        "input_ssim",
        "enhanced_ssim",
        "ssim_improvement",
        "input_mae",
        "enhanced_mae",
        "mae_reduction",
        "input_mse",
        "enhanced_mse",
    ):
        st = m[metric_name]
        lines.append(
            f"| `{metric_name}` | {st['mean']:.4f} | {st['median']:.4f} | {st['std']:.4f} | {st['min']:.4f} | {st['max']:.4f} |"
        )
    lines.append("")
    return lines


def run_phase5_evaluation(
    config: Optional[EvaluationConfig] = None,
    workspace_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify trained checkpoint and execute the complete Phase 5 evaluation pipeline."""
    root = (workspace_root or PROJECT_ROOT).resolve()
    cfg = config or EvaluationConfig()
    out_dir = root / cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = (root / cfg.checkpoint_path).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found at {ckpt_path}. Phase 4 must complete first.")

    device_str = "cuda" if (cfg.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    # 1. Verify trained checkpoint integrity & metadata (load onto CPU first so optimizer tensors never occupy VRAM)
    model = SmokeNetLite()
    payload = load_training_checkpoint(ckpt_path, model=model, map_location="cpu")
    model = model.to(device)
    model.eval()
    meta = payload.get("checkpoint_metadata", {})
    if not meta.get("trained", False):
        raise RuntimeError(f"Checkpoint {ckpt_path} is NOT marked as trained.")

    manifest_path = (root / cfg.paired_manifest_path).resolve()
    manifest_hash = compute_manifest_hash(manifest_path)
    if payload.get("dataset_manifest_hash") != manifest_hash:
        logger.warning("Checkpoint manifest hash differs from current manifest.")

    total_params, _, param_mb = count_model_parameters(model)
    ckpt_info = {
        "model_name": payload["model_config"].get("name", "SmokeNet-Lite"),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024 ** 2), 3),
        "epoch": payload["epoch"],
        "best_validation_metric": payload["best_validation_metric"],
        "total_parameters": total_params,
        "parameter_size_mb": param_mb,
        "precision": "fp32",
        "device": device_str,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "manifest_sha256": manifest_hash,
    }
    del payload
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info("Verified trained checkpoint %s (epoch=%s) on %s.", ckpt_path.name, ckpt_info["epoch"], device_str)

    # 2. Load isolated splits from Phase 2 manifest
    reside_val_recs = load_manifest_records(
        manifest_path=manifest_path, workspace_root=root, split="validation", dataset_names=["RESIDE_ITS"]
    )
    hcgan_val_recs = load_manifest_records(
        manifest_path=manifest_path, workspace_root=root, split="validation", dataset_names=["HCGAN_PAIRED"]
    )
    fo_haze_recs = load_manifest_records(
        manifest_path=manifest_path, workspace_root=root, split="test", dataset_names=["FO_HAZE_TEST"]
    )
    # Verify zero train/test overlap by streaming CSV without retaining train dicts
    test_paths = {r["processed_input_path"] for r in fo_haze_recs} | {r["processed_target_path"] for r in fo_haze_recs}
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["split"] == "train":
                if row["processed_input_path"] in test_paths or row["processed_target_path"] in test_paths:
                    raise RuntimeError("Data leakage detected between training and Fo-Haze test paths!")

    # 3. Evaluate RESIDE validation (1,400), HCGAN validation (44), and final held-out Fo-Haze test (200)
    reside_rows, reside_sum, reside_flags = _evaluate_paired_records(model, reside_val_recs, root, device)
    hcgan_rows, hcgan_sum, hcgan_flags = _evaluate_paired_records(model, hcgan_val_recs, root, device)
    fo_rows, fo_sum, fo_flags = _evaluate_paired_records(model, fo_haze_recs, root, device)

    _write_metrics_csv(reside_rows, out_dir / "reside_validation_metrics.csv")
    _write_metrics_csv(hcgan_rows, out_dir / "hcgan_validation_metrics.csv")
    _write_metrics_csv(fo_rows, out_dir / "fo_haze_test_metrics.csv")

    domain_summary = analyze_domain_performance(reside_sum, hcgan_sum, fo_sum)

    validation_summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": ckpt_info,
        "reside_validation": reside_sum,
        "hcgan_validation": hcgan_sum,
        "fo_haze_test": fo_sum,
        "domain_analysis": domain_summary,
    }
    (out_dir / "validation_summary.json").write_text(
        json.dumps(validation_summary, indent=2), encoding="utf-8"
    )

    # 4. Final Fo-Haze test report
    fo_lines = [
        "# Final Held-Out Fo-Haze Test Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Checkpoint:** `{ckpt_path}` (Epoch {ckpt_info['epoch']}, FP32)",
        f"- **Test Pairs Evaluated:** {len(fo_rows)} (verified 0 overlap with training)",
        "",
    ] + _format_stats_table("Fo-Haze Final Test Set", fo_sum)
    (out_dir / "final_test_report.md").write_text("\n".join(fo_lines), encoding="utf-8")

    # 5. Visual comparisons (RESIDE, HCGAN, Fo-Haze)
    comp_dir = out_dir / "comparisons"
    generate_paired_comparison_sheet(
        model,
        _merge_manifest_paths(reside_rows, reside_val_recs),
        "RESIDE ITS Validation",
        comp_dir / "reside_validation_comparisons.png",
        root,
        device,
    )
    generate_paired_comparison_sheet(
        model,
        _merge_manifest_paths(hcgan_rows, hcgan_val_recs),
        "HCGAN Validation",
        comp_dir / "hcgan_validation_comparisons.png",
        root,
        device,
    )
    generate_paired_comparison_sheet(
        model,
        _merge_manifest_paths(fo_rows, fo_haze_recs),
        "Fo-Haze Held-Out Test",
        comp_dir / "fo_haze_test_comparisons.png",
        root,
        device,
    )

    # 6. Real smoke qualitative evaluation (NO PSNR/SSIM)
    qual_res = run_real_smoke_qualitative_evaluation(
        model=model,
        unpaired_manifest_path=root / cfg.unpaired_manifest_path,
        out_dir=out_dir / "real_smoke_qualitative",
        report_path=out_dir / "real_smoke_qualitative_report.md",
        workspace_root=root,
        device=device,
        sample_count=cfg.real_smoke_sample_count,
        seed=cfg.random_seed,
    )

    # 7. Controlled robustness & failure analysis (while model is loaded)
    robustness_pool = reside_val_recs[: min(10, len(reside_val_recs))] + hcgan_val_recs[: min(10, len(hcgan_val_recs))]
    robustness_res = run_robustness_suite(model, robustness_pool, root, device)
    all_flags = dict(reside_flags + hcgan_flags + fo_flags)
    write_failure_analysis_report(
        reside_records=reside_rows,
        hcgan_records=hcgan_rows,
        fo_haze_records=fo_rows,
        robustness_results=robustness_res,
        quality_flags_summary=all_flags,
        out_path=out_dir / "failure_analysis.md",
    )

    # Free evaluation model from VRAM/RAM before running multi-resolution benchmarks
    sample_pairs_for_opt = [
        (root / r["processed_input_path"], root / r["processed_target_path"])
        for r in reside_val_recs[:5]
    ]
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 8. GPU & CPU inference benchmarks + optimization equivalence check
    bench_res = run_inference_benchmarks(
        checkpoint_path=ckpt_path,
        resolutions=cfg.benchmark_resolutions,
        sample_image_paths=sample_pairs_for_opt,
        out_dir=out_dir,
    )

    # 9. Master evaluation_summary.md
    summary_lines = [
        "# SmokeNet-Lite Phase 5 Evaluation Summary",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Model:** `{ckpt_info['model_name']}` | **Epoch:** {ckpt_info['epoch']} | **Params:** {ckpt_info['total_parameters']:,} ({ckpt_info['parameter_size_mb']} MB)",
        f"- **Checkpoint:** `{ckpt_path}` ({ckpt_info['checkpoint_size_mb']} MB) | **Precision:** FP32 | **Device:** `{ckpt_info['device_name']}`",
        "",
        "## Quantitative Validation & Held-Out Test Results",
        "",
    ]
    summary_lines.extend(_format_stats_table("RESIDE ITS Validation", reside_sum))
    summary_lines.extend(_format_stats_table("HCGAN Paired Validation", hcgan_sum))
    summary_lines.extend(_format_stats_table("Fo-Haze Final Held-Out Test", fo_sum))

    summary_lines.extend(["## Domain Analysis", ""])
    for note in domain_summary["notes"]:
        summary_lines.append(f"- {note}")

    summary_lines.extend(
        [
            "",
            "## Real Smoke Qualitative Summary (No Ground Truth)",
            "",
            f"- Evaluated **{qual_res['sample_evaluated']}** of **{qual_res['total_real_smoke_available']:,}** real smoke images qualitatively; flagged **{qual_res['flagged_cases']}** shift/artifact observations.",
            "- See `outputs/evaluation/real_smoke_qualitative_report.md` and `outputs/evaluation/real_smoke_qualitative/`.",
            "",
            "## Inference Benchmark & Optimization Summary",
            "",
            f"- See `outputs/evaluation/inference_benchmark.md` and `outputs/evaluation/failure_analysis.md`.",
            f"- **Optimization Recommendation:** {bench_res['optimization_analysis']['recommendation']}",
            "",
            "## Limitations & Live Deployment Recommendations",
            "",
            "- Single-frame restoration cannot recover background detail behind completely opaque smoke.",
            "- Use FP32 on GTX 1650 (FP16 is slower and unstable on Turing TU117 without Tensor Cores).",
            "- Preprocess 720p camera frames to `256 × 256` via aspect-preserving letterboxing for lowest latency.",
            "",
        ]
    )
    (out_dir / "evaluation_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    return validation_summary


def run_phase5_finalize_from_saved(
    config: Optional[EvaluationConfig] = None,
    workspace_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Complete robustness, failure analysis, benchmarks, and summary using saved CSVs (no test re-run)."""
    root = (workspace_root or PROJECT_ROOT).resolve()
    cfg = config or EvaluationConfig()
    out_dir = root / cfg.output_dir
    ckpt_path = (root / cfg.checkpoint_path).resolve()

    val_summary = json.loads((out_dir / "validation_summary.json").read_text(encoding="utf-8"))
    ckpt_info = val_summary["checkpoint"]
    reside_sum = val_summary["reside_validation"]
    hcgan_sum = val_summary["hcgan_validation"]
    fo_sum = val_summary["fo_haze_test"]
    domain_summary = val_summary["domain_analysis"]

    def _read_csv_rows(p: Path) -> List[Dict[str, Any]]:
        with p.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    reside_rows = _read_csv_rows(out_dir / "reside_validation_metrics.csv")
    hcgan_rows = _read_csv_rows(out_dir / "hcgan_validation_metrics.csv")
    fo_rows = _read_csv_rows(out_dir / "fo_haze_test_metrics.csv")

    flag_counter: Counter[str] = Counter()
    for row in reside_rows + hcgan_rows + fo_rows:
        fl = row.get("quality_flags", "OK")
        if fl and fl != "OK":
            for item in fl.split(";"):
                flag_counter[item.split(":")[0]] += 1

    device_str = "cuda" if (cfg.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    model = SmokeNetLite()
    payload = load_training_checkpoint(ckpt_path, model=model, map_location="cpu")
    del payload
    model = model.to(device).eval()

    manifest_path = (root / cfg.paired_manifest_path).resolve()
    reside_val_recs = load_manifest_records(
        manifest_path=manifest_path, workspace_root=root, split="validation", dataset_names=["RESIDE_ITS"]
    )
    hcgan_val_recs = load_manifest_records(
        manifest_path=manifest_path, workspace_root=root, split="validation", dataset_names=["HCGAN_PAIRED"]
    )

    robustness_pool = reside_val_recs[: min(10, len(reside_val_recs))] + hcgan_val_recs[: min(10, len(hcgan_val_recs))]
    robustness_res = run_robustness_suite(model, robustness_pool, root, device)
    write_failure_analysis_report(
        reside_records=reside_rows,
        hcgan_records=hcgan_rows,
        fo_haze_records=fo_rows,
        robustness_results=robustness_res,
        quality_flags_summary=dict(flag_counter),
        out_path=out_dir / "failure_analysis.md",
    )

    sample_pairs_for_opt = [
        (root / r["processed_input_path"], root / r["processed_target_path"])
        for r in reside_val_recs[:5]
    ]
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bench_res = run_inference_benchmarks(
        checkpoint_path=ckpt_path,
        resolutions=cfg.benchmark_resolutions,
        sample_image_paths=sample_pairs_for_opt,
        out_dir=out_dir,
    )

    qual_report_text = (out_dir / "real_smoke_qualitative_report.md").read_text(encoding="utf-8")
    flagged_line = next((ln for ln in qual_report_text.splitlines() if "Flagged Potential Failure" in ln), "")
    summary_lines = [
        "# SmokeNet-Lite Phase 5 Evaluation Summary",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Model:** `{ckpt_info['model_name']}` | **Epoch:** {ckpt_info['epoch']} | **Params:** {ckpt_info['total_parameters']:,} ({ckpt_info['parameter_size_mb']} MB)",
        f"- **Checkpoint:** `{ckpt_path}` ({ckpt_info['checkpoint_size_mb']} MB) | **Precision:** FP32 | **Device:** `{ckpt_info['device_name']}`",
        "",
        "## Quantitative Validation & Held-Out Test Results",
        "",
    ]
    summary_lines.extend(_format_stats_table("RESIDE ITS Validation", reside_sum))
    summary_lines.extend(_format_stats_table("HCGAN Paired Validation", hcgan_sum))
    summary_lines.extend(_format_stats_table("Fo-Haze Final Held-Out Test", fo_sum))

    summary_lines.extend(["## Domain Analysis", ""])
    for note in domain_summary["notes"]:
        summary_lines.append(f"- {note}")

    summary_lines.extend(
        [
            "",
            "## Real Smoke Qualitative Summary (No Ground Truth)",
            "",
            f"- Evaluated **16** of **2,103** real smoke images qualitatively. {flagged_line.lstrip('- ').strip()}",
            "- See `outputs/evaluation/real_smoke_qualitative_report.md` and `outputs/evaluation/real_smoke_qualitative/`.",
            "",
            "## Inference Benchmark & Optimization Summary",
            "",
            "- See `outputs/evaluation/inference_benchmark.md` and `outputs/evaluation/failure_analysis.md`.",
            f"- **Optimization Recommendation:** {bench_res['optimization_analysis']['recommendation']}",
            "",
            "## Limitations & Live Deployment Recommendations",
            "",
            "- Single-frame restoration cannot recover background detail behind completely opaque smoke.",
            "- Dense bright real-smoke patches can trigger darkening/color shifts when background structure is obscured.",
            "- Use FP32 on GTX 1650 (FP16 is slower and unstable on Turing TU117 without Tensor Cores).",
            "- Preprocess 720p camera frames to `256 × 256` via aspect-preserving letterboxing for lowest latency and safe 4 GB VRAM usage.",
            "",
        ]
    )
    (out_dir / "evaluation_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    return val_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 5 Evaluation Pipeline")
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    if args.finalize_only:
        res = run_phase5_finalize_from_saved()
    else:
        res = run_phase5_evaluation()
    print(json.dumps({
        "checkpoint": res["checkpoint"],
        "domain_analysis": res["domain_analysis"],
    }, indent=2))
