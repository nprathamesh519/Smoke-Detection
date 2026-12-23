"""Visual comparison sheets (Original vs Enhanced vs GT) and real-smoke qualitative analysis."""

from __future__ import annotations

import csv
import io
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

from evaluation.image_quality import inspect_prediction_quality
from evaluation.metrics import compute_pair_metrics
from models.cnn_model import SmokeNetLite
from utils.logger import get_app_logger

logger = get_app_logger()


def _load_rgb_tensor(path: Path) -> torch.Tensor:
    last_exc: Optional[Exception] = None
    for attempt in range(4):
        try:
            raw = path.read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0)
        except OSError as exc:
            last_exc = exc
            time.sleep(0.05 * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def _tensor_to_pil(tensor: torch.Tensor, size: tuple[int, int] = (256, 256)) -> Image.Image:
    arr = tensor.squeeze(0).detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    pil = Image.fromarray((arr * 255.0).round().astype(np.uint8), mode="RGB")
    if pil.size != size:
        pil = pil.resize(size, resample=Image.Resampling.BILINEAR)
    return pil


def select_representative_records(records: List[Dict[str, Any]]) -> List[tuple[str, Dict[str, Any]]]:
    """Select best, average, lowest, negative improvement, and difficult haze examples."""
    if not records:
        return []

    by_imp = sorted(records, key=lambda r: float(r["psnr_improvement"]))
    by_in_psnr = sorted(records, key=lambda r: float(r["input_psnr"]))

    selected: List[tuple[str, Dict[str, Any]]] = []
    used_ids: set[str] = set()

    def _add(category: str, row: Dict[str, Any]) -> None:
        if row["pair_id"] not in used_ids:
            used_ids.add(row["pair_id"])
            selected.append((category, row))

    _add("Best Improvement", by_imp[-1])
    _add("Average Improvement", by_imp[len(by_imp) // 2])
    _add("Lowest Improvement", by_imp[0])

    negatives = [r for r in by_imp if float(r["psnr_improvement"]) < 0.0]
    if negatives:
        _add("Negative Improvement", negatives[0])
    else:
        _add("2nd Lowest Improvement", by_imp[min(1, len(by_imp) - 1)])

    for cand in by_in_psnr:
        if cand["pair_id"] not in used_ids:
            _add("Difficult Haze (Lowest Input PSNR)", cand)
            break

    return selected


def generate_paired_comparison_sheet(
    model: SmokeNetLite,
    records: List[Dict[str, Any]],
    dataset_label: str,
    out_path: Path,
    workspace_root: Path,
    device: torch.device,
) -> Path:
    """Generate a visual contact sheet (Original Hazy | SmokeNet-Lite Enhanced | Clear GT)."""
    picked = select_representative_records(records)
    if not picked:
        raise ValueError(f"No records available to generate comparison sheet for {dataset_label}")

    w, h = 256, 256
    pad = 16
    header_h = 46
    cap_h = 42
    canvas_w = pad * 4 + w * 3
    canvas_h = header_h + len(picked) * (h + cap_h + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas_w, header_h], fill=(235, 245, 255))
    draw.text(
        (pad, 14),
        f"{dataset_label} - Original Hazy (Left) | SmokeNet-Lite Enhanced (Center) | Ground Truth Clear (Right)",
        fill=(12, 74, 110),
    )

    model.eval()
    y = header_h + pad
    with torch.inference_mode():
        for category, row in picked:
            inp_t = _load_rgb_tensor(workspace_root / row["processed_input_path"]).to(device)
            tgt_t = _load_rgb_tensor(workspace_root / row["processed_target_path"]).to(device)
            pred_t = model(inp_t)
            m = compute_pair_metrics(inp_t, pred_t, tgt_t)

            canvas.paste(_tensor_to_pil(inp_t, (w, h)), (pad, y))
            canvas.paste(_tensor_to_pil(pred_t, (w, h)), (pad * 2 + w, y))
            canvas.paste(_tensor_to_pil(tgt_t, (w, h)), (pad * 3 + w * 2, y))

            line1 = f"[{category}] {row['dataset_name']} | {row['pair_id']}"
            line2 = (
                f"PSNR: {m['input_psnr']:.2f} -> {m['enhanced_psnr']:.2f} dB ({m['psnr_improvement']:+.2f}) | "
                f"SSIM: {m['input_ssim']:.4f} -> {m['enhanced_ssim']:.4f} ({m['ssim_improvement']:+.4f})"
            )
            draw.text((pad, y + h + 4), line1, fill=(12, 74, 110))
            draw.text((pad, y + h + 20), line2, fill=(30, 41, 59))
            y += h + cap_h + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    logger.info("Saved evaluation comparison sheet: %s", out_path)
    return out_path


def _edge_gradient_energy(tensor: torch.Tensor) -> float:
    dx = torch.abs(tensor[:, :, :, 1:] - tensor[:, :, :, :-1]).mean()
    dy = torch.abs(tensor[:, :, 1:, :] - tensor[:, :, :-1, :]).mean()
    return float((dx + dy).item())


def run_real_smoke_qualitative_evaluation(
    model: SmokeNetLite,
    unpaired_manifest_path: Path,
    out_dir: Path,
    report_path: Path,
    workspace_root: Path,
    device: torch.device,
    sample_count: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Qualitatively evaluate unpaired real_smoke images WITHOUT computing PSNR/SSIM."""
    if not unpaired_manifest_path.is_file():
        raise FileNotFoundError(f"Unpaired manifest missing: {unpaired_manifest_path}")

    real_smoke_rows: List[Dict[str, str]] = []
    with unpaired_manifest_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["image_type"] == "real_smoke" and row["validation_status"].startswith("VALID"):
                real_smoke_rows.append(row)

    rng = random.Random(seed)
    pool = list(real_smoke_rows)
    rng.shuffle(pool)
    picked = pool[: min(sample_count, len(pool))]

    out_dir.mkdir(parents=True, exist_ok=True)
    observations: List[Dict[str, Any]] = []
    sheet_items: List[Dict[str, Any]] = []

    model.eval()
    with torch.inference_mode():
        for row in picked:
            raw_path = workspace_root / row["image_path"]
            inp_t = _load_rgb_tensor(raw_path).to(device)
            pred_t = model(inp_t)
            qual_check = inspect_prediction_quality(inp_t, pred_t, expected_shape=tuple(inp_t.shape))

            in_mean = float(inp_t.mean().item())
            out_mean = float(pred_t.mean().item())
            in_std = float(inp_t.std().item())
            out_std = float(pred_t.std().item())
            in_edge = _edge_gradient_energy(inp_t)
            out_edge = _edge_gradient_energy(pred_t)

            obs_notes = []
            if out_std > in_std * 1.15:
                obs_notes.append("Contrast increased")
            elif out_std < in_std * 0.90:
                obs_notes.append("Contrast reduced / washed")
            else:
                obs_notes.append("Contrast similar")

            if out_edge > in_edge * 1.10:
                obs_notes.append("Edges sharpened")
            elif out_edge < in_edge * 0.90:
                obs_notes.append("Edges softened")

            if qual_check["max_channel_shift"] and qual_check["max_channel_shift"] > 0.12:
                obs_notes.append(f"Noticeable color shift ({qual_check['max_channel_shift']:.3f})")
            if qual_check["flags"]:
                obs_notes.append(f"Flags: {', '.join(qual_check['flags'])}")

            obs_entry = {
                "image_id": row["image_id"],
                "image_path": row["image_path"],
                "brightness_in_to_out": f"{in_mean:.3f}->{out_mean:.3f}",
                "contrast_std_in_to_out": f"{in_std:.3f}->{out_std:.3f}",
                "edge_energy_ratio": round(out_edge / max(1e-6, in_edge), 3),
                "max_channel_shift": qual_check["max_channel_shift"],
                "flags": qual_check["flags"],
                "observation": "; ".join(obs_notes),
            }
            observations.append(obs_entry)
            sheet_items.append(
                {
                    "obs": obs_entry,
                    "in_pil": _tensor_to_pil(inp_t),
                    "out_pil": _tensor_to_pil(pred_t),
                }
            )

    # Render qualitative contact sheets (8 samples per sheet)
    sheets_saved: List[str] = []
    chunk_size = 8
    for sheet_idx in range(0, len(sheet_items), chunk_size):
        chunk = sheet_items[sheet_idx : sheet_idx + chunk_size]
        w, h = 256, 256
        pad = 16
        header_h = 46
        cap_h = 38
        cw = pad * 3 + w * 2
        ch = header_h + len(chunk) * (h + cap_h + pad) + pad
        canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, cw, header_h], fill=(235, 245, 255))
        draw.text(
            (pad, 14),
            f"QUALITATIVE EVALUATION ONLY (No GT) - Real Smoke Original (Left) vs SmokeNet-Lite Output (Right) [Set {sheet_idx // chunk_size + 1}]",
            fill=(12, 74, 110),
        )
        y = header_h + pad
        for item in chunk:
            obs = item["obs"]
            canvas.paste(item["in_pil"], (pad, y))
            canvas.paste(item["out_pil"], (pad * 2 + w, y))
            draw.text(
                (pad, y + h + 4),
                f"{obs['image_id']} | Bright {obs['brightness_in_to_out']} | Contrast {obs['contrast_std_in_to_out']} | EdgeRatio {obs['edge_energy_ratio']}",
                fill=(12, 74, 110),
            )
            draw.text((pad, y + h + 20), obs["observation"], fill=(30, 41, 59))
            y += h + cap_h + pad

        sp = out_dir / f"real_smoke_qualitative_sheet_{sheet_idx // chunk_size + 1}.png"
        canvas.save(sp, format="PNG")
        sheets_saved.append(str(sp))

    flagged_count = sum(1 for o in observations if o["flags"])
    lines = [
        "# Real Smoke Qualitative Evaluation Report",
        "",
        "> **QUALITATIVE EVALUATION ONLY:** The 2,103 `SMOKE_UNPAIRED` real smoke images lack verified clear ground truth. "
        "No PSNR or SSIM values are computed or claimed here. Visual appearance changes do **not** prove recovery of physically obscured scene details or transparency through opaque smoke.",
        "",
        f"- **Total Unpaired Real Smoke Images Available:** {len(real_smoke_rows):,}",
        f"- **Sample Evaluated Qualitatively:** {len(observations)}",
        f"- **Flagged Potential Failure/Shift Cases:** {flagged_count}",
        f"- **Generated Sheets:** `{sheets_saved}`",
        "",
        "## Per-Sample Visual Observations",
        "",
        "| Image ID | Brightness (In -> Out) | Contrast Std (In -> Out) | Edge Ratio | Color Shift | Observation |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for o in observations:
        lines.append(
            f"| `{o['image_id']}` | `{o['brightness_in_to_out']}` | `{o['contrast_std_in_to_out']}` | "
            f"{o['edge_energy_ratio']:.3f} | {o['max_channel_shift']} | {o['observation']} |"
        )
    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "total_real_smoke_available": len(real_smoke_rows),
        "sample_evaluated": len(observations),
        "flagged_cases": flagged_count,
        "sheets": sheets_saved,
        "observations": observations,
    }
