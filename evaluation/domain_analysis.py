"""Independent domain analysis across RESIDE, HCGAN, and held-out Fo-Haze test."""

from __future__ import annotations

from typing import Any, Dict


def analyze_domain_performance(
    reside_summary: Dict[str, Any],
    hcgan_summary: Dict[str, Any],
    fo_haze_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare restoration gains and domain generalization gaps without hiding poor domains."""
    r_m = reside_summary["metrics"]
    h_m = hcgan_summary["metrics"]
    f_m = fo_haze_summary["metrics"]

    reside_psnr_gain = r_m["psnr_improvement"]["mean"]
    hcgan_psnr_gain = h_m["psnr_improvement"]["mean"]
    fo_psnr_gain = f_m["psnr_improvement"]["mean"]

    reside_ssim_gain = r_m["ssim_improvement"]["mean"]
    hcgan_ssim_gain = h_m["ssim_improvement"]["mean"]
    fo_ssim_gain = f_m["ssim_improvement"]["mean"]

    notes = [
        f"RESIDE ITS validation (1,400 pairs): +{reside_psnr_gain:.2f} dB PSNR, +{reside_ssim_gain:.4f} SSIM.",
        f"HCGAN paired validation (44 pairs): +{hcgan_psnr_gain:.2f} dB PSNR, +{hcgan_ssim_gain:.4f} SSIM.",
        f"Held-out Fo-Haze test (200 pairs): {fo_psnr_gain:+.2f} dB PSNR, {fo_ssim_gain:+.4f} SSIM.",
    ]

    if fo_psnr_gain < hcgan_psnr_gain - 2.0:
        notes.append(
            "Domain generalization gap observed: Fo-Haze test improvement is lower than HCGAN/RESIDE validation, "
            "indicating sensitivity to unseen smoke/video distribution."
        )
    if fo_haze_summary["negative_psnr_improvement_count"] > 0:
        notes.append(
            f"Negative PSNR cases on Fo-Haze test: {fo_haze_summary['negative_psnr_improvement_count']} / "
            f"{fo_haze_summary['total_pairs']} pairs."
        )

    return {
        "reside_psnr_gain_db": reside_psnr_gain,
        "hcgan_psnr_gain_db": hcgan_psnr_gain,
        "fo_haze_psnr_gain_db": fo_psnr_gain,
        "reside_ssim_gain": reside_ssim_gain,
        "hcgan_ssim_gain": hcgan_ssim_gain,
        "fo_haze_ssim_gain": fo_ssim_gain,
        "notes": notes,
    }
