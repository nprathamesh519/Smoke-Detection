"""Validation and isolated Fo-Haze test evaluation for SmokeNet-Lite."""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from models.cnn_model import SmokeNetLite
from training.dataset_loader import build_eval_dataloader
from training.losses import CombinedRestorationLoss
from training.metrics import evaluate_batch_metrics
from training.train_config import PROJECT_ROOT, TrainingConfig
from training.training_utils import load_training_checkpoint, save_sample_comparison_grid
from utils.logger import get_app_logger

logger = get_app_logger()


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    arr = tensor.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    uint8 = (arr * 255.0).round().astype(np.uint8)
    return Image.fromarray(uint8, mode="RGB")


def evaluate_dataloader(
    model: SmokeNetLite,
    loader: DataLoader,
    criterion: CombinedRestorationLoss,
    device: torch.device,
    collect_samples: int = 0,
) -> Dict[str, Any]:
    """Run deterministic inference over an evaluation DataLoader without gradients."""
    model.eval()
    start = time.perf_counter()

    sums: Dict[str, float] = defaultdict(float)
    count = 0
    captured_samples: List[Dict[str, Any]] = []

    with torch.inference_mode():
        for batch in loader:
            inp = batch["input"].to(device, non_blocking=(device.type == "cuda"))
            tgt = batch["target"].to(device, non_blocking=(device.type == "cuda"))
            pred = model(inp)
            _, loss_parts = criterion(pred, tgt)
            metrics = evaluate_batch_metrics(inp, pred, tgt)

            bsz = int(inp.shape[0])
            count += bsz
            for k, v in loss_parts.items():
                sums[k] += v * bsz
            for k, v in metrics.items():
                sums[k] += v * bsz

            if collect_samples > 0 and len(captured_samples) < collect_samples:
                for i in range(bsz):
                    if len(captured_samples) >= collect_samples:
                        break
                    single_m = evaluate_batch_metrics(inp[i : i + 1], pred[i : i + 1], tgt[i : i + 1])
                    captured_samples.append(
                        {
                            "pair_id": batch["pair_id"][i],
                            "dataset_name": batch["dataset_name"][i],
                            "input_img": _tensor_to_pil(inp[i]),
                            "enhanced_img": _tensor_to_pil(pred[i]),
                            "target_img": _tensor_to_pil(tgt[i]),
                            **single_m,
                        }
                    )

    duration_s = round(time.perf_counter() - start, 3)
    if count == 0:
        return {"count": 0, "duration_s": duration_s, "samples": []}

    averaged = {k: round(v / count, 6) for k, v in sums.items()}
    return {
        "count": count,
        "duration_s": duration_s,
        **averaged,
        "samples": captured_samples,
    }


def run_epoch_validation(
    model: SmokeNetLite,
    config: TrainingConfig,
    criterion: CombinedRestorationLoss,
    device: torch.device,
    workspace_root: Optional[Path] = None,
    max_samples_per_domain: Optional[int] = None,
    collect_samples_per_domain: int = 0,
) -> Dict[str, Any]:
    """Evaluate RESIDE validation and HCGAN validation independently, plus combined score."""
    use_cuda = device.type == "cuda"

    reside_loader, _ = build_eval_dataloader(
        config=config,
        split="validation",
        dataset_name="RESIDE_ITS",
        workspace_root=workspace_root,
        use_cuda=use_cuda,
        max_samples=max_samples_per_domain,
    )
    hcgan_loader, _ = build_eval_dataloader(
        config=config,
        split="validation",
        dataset_name="HCGAN_PAIRED",
        workspace_root=workspace_root,
        use_cuda=use_cuda,
        max_samples=max_samples_per_domain,
    )

    reside_metrics = evaluate_dataloader(
        model, reside_loader, criterion, device, collect_samples=collect_samples_per_domain
    )
    hcgan_metrics = evaluate_dataloader(
        model, hcgan_loader, criterion, device, collect_samples=collect_samples_per_domain
    )

    r_n = reside_metrics["count"]
    h_n = hcgan_metrics["count"]
    tot_n = max(1, r_n + h_n)

    # Balanced selection criterion (50% RESIDE, 50% HCGAN when both present) prevents RESIDE dominance
    if r_n > 0 and h_n > 0:
        balanced_val_loss = round(
            0.5 * reside_metrics["total_loss"] + 0.5 * hcgan_metrics["total_loss"], 6
        )
        weighted_val_loss = round(
            (reside_metrics["total_loss"] * r_n + hcgan_metrics["total_loss"] * h_n) / tot_n, 6
        )
        combined_psnr = round(
            (reside_metrics["enhanced_psnr"] * r_n + hcgan_metrics["enhanced_psnr"] * h_n) / tot_n, 4
        )
        combined_ssim = round(
            (reside_metrics["enhanced_ssim"] * r_n + hcgan_metrics["enhanced_ssim"] * h_n) / tot_n, 4
        )
    elif r_n > 0:
        balanced_val_loss = reside_metrics["total_loss"]
        weighted_val_loss = reside_metrics["total_loss"]
        combined_psnr = reside_metrics["enhanced_psnr"]
        combined_ssim = reside_metrics["enhanced_ssim"]
    else:
        balanced_val_loss = hcgan_metrics.get("total_loss", 0.0)
        weighted_val_loss = balanced_val_loss
        combined_psnr = hcgan_metrics.get("enhanced_psnr", 0.0)
        combined_ssim = hcgan_metrics.get("enhanced_ssim", 0.0)

    total_duration_s = round(reside_metrics["duration_s"] + hcgan_metrics["duration_s"], 3)

    return {
        "selection_metric_name": "balanced_val_loss (0.5*RESIDE + 0.5*HCGAN)",
        "selection_val_loss": balanced_val_loss,
        "weighted_val_loss": weighted_val_loss,
        "combined_enhanced_psnr": combined_psnr,
        "combined_enhanced_ssim": combined_ssim,
        "duration_s": total_duration_s,
        "reside_val": reside_metrics,
        "hcgan_val": hcgan_metrics,
    }


def evaluate_fo_haze_test(
    checkpoint_path: Path,
    config: TrainingConfig,
    device: torch.device,
    workspace_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run isolated final evaluation on the 200 Fo-Haze test pairs (never for model selection)."""
    root = (workspace_root or PROJECT_ROOT).resolve()
    model = SmokeNetLite().to(device)
    ckpt = load_training_checkpoint(checkpoint_path, model=model, map_location=str(device))
    if not ckpt.get("checkpoint_metadata", {}).get("trained", False):
        raise RuntimeError("Refusing final test evaluation on an untrained checkpoint.")

    criterion = CombinedRestorationLoss(
        charbonnier_weight=config.loss.charbonnier_weight,
        ssim_weight=config.loss.ssim_weight,
        charbonnier_eps=config.loss.charbonnier_eps,
    )
    test_loader, _ = build_eval_dataloader(
        config=config,
        split="test",
        dataset_name="FO_HAZE_TEST",
        workspace_root=root,
        use_cuda=(device.type == "cuda"),
    )

    metrics = evaluate_dataloader(model, test_loader, criterion, device, collect_samples=6)
    samples = metrics.pop("samples", [])
    comp_dir = root / "outputs" / "training" / "comparisons"
    save_sample_comparison_grid(
        samples,
        comp_dir / "fo_haze_test_comparisons.png",
        title="Fo-Haze Final Test Evaluation",
    )

    report_lines = [
        "# Final Fo-Haze Test Benchmark Report",
        "",
        f"- **Checkpoint Evaluated:** `{checkpoint_path}` (Epoch {ckpt.get('epoch')})",
        f"- **Test Pairs Evaluated:** {metrics['count']}",
        f"- **Input PSNR (Hazy vs Clear):** {metrics['input_psnr']:.4f} dB",
        f"- **Enhanced PSNR (CNN vs Clear):** {metrics['enhanced_psnr']:.4f} dB",
        f"- **Input SSIM (Hazy vs Clear):** {metrics['input_ssim']:.4f}",
        f"- **Enhanced SSIM (CNN vs Clear):** {metrics['enhanced_ssim']:.4f}",
        f"- **MAE Before Enhancement:** {metrics['input_mae']:.6f}",
        f"- **MAE After Enhancement:** {metrics['enhanced_mae']:.6f}",
        f"- **Combined Test Loss:** {metrics['total_loss']:.6f}",
        "",
    ]
    report_path = root / "outputs" / "training" / "fo_haze_test_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "checkpoint_epoch": ckpt.get("epoch"),
        "metrics": metrics,
        "report_path": str(report_path),
    }
