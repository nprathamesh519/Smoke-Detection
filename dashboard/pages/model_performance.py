"""AI Model Performance page — beginner-friendly metrics with optional advanced details."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from dashboard.components.status_cards import render_friendly_card
from dashboard.helpers.status_mapper import map_model_status


def render_model_performance_page(state: Dict[str, Any]) -> None:
    """Display SmokeNet-Lite benchmark quality and measured speed in plain language."""
    st.markdown("## AI Model Performance")
    st.markdown(
        "Review how accurately the trained AI model clears haze in test datasets and how fast it runs on your laptop."
    )

    eval_data = state.get("evaluation") or {}
    val_summary = eval_data.get("validation_summary")
    benchmark = eval_data.get("benchmark")
    mdl_friendly = map_model_status(state.get("model") or {})
    gpu = state.get("gpu") or {}

    ckpt = (val_summary or {}).get("checkpoint", {})
    gpu_rows = (benchmark or {}).get("gpu_benchmarks") or []
    gpu_256 = next((r for r in gpu_rows if r.get("resolution") == "256x256"), None)

    st.markdown("#### AI System Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_friendly_card(
            "AI Model",
            str(ckpt.get("model_name", "SmokeNet-Lite")),
            mdl_friendly.badge,
            mdl_friendly.kind,
        )
    with c2:
        render_friendly_card(
            "Training Status",
            "Ready" if mdl_friendly.kind == "ok" else mdl_friendly.label,
            f"Stage {ckpt.get('epoch', '-')}" if ckpt.get("epoch") else mdl_friendly.badge,
            mdl_friendly.kind,
        )
    with c3:
        gpu_label = str(ckpt.get("device_name") or gpu.get("device_name") or "Laptop Processor")
        render_friendly_card("Graphics Processor", gpu_label, "Hardware", "info")
    with c4:
        render_friendly_card("Model Input Size", "256 × 256", "Color RGB", "info")
    with c5:
        avg_ms = f"{gpu_256['avg_inference_ms']} ms" if gpu_256 else "N/A"
        approx_fps = f"~{gpu_256['approx_single_frame_pipeline_fps']} FPS" if gpu_256 else "N/A"
        render_friendly_card("Measured Speed (256×256)", avg_ms, approx_fps, "info")

    if not val_summary:
        st.info("Previously measured evaluation results are not present on disk yet.")
        return

    st.divider()
    st.markdown("#### Previously Measured Benchmark Results")
    st.caption(
        "Important: These numbers were previously measured on saved evaluation datasets—they are not live camera measurements."
    )

    col_tip1, col_tip2 = st.columns(2)
    with col_tip1:
        st.markdown(
            "**Image Quality Score (PSNR)**",
            help="A score used to measure image reconstruction quality. Higher values are generally better.",
        )
        st.caption("Hover `?` for details: Higher decibel (dB) values mean clearer image reconstruction.")
    with col_tip2:
        st.markdown(
            "**Image Similarity Score (SSIM)**",
            help="A measure of structural similarity. Values closer to 1 indicate greater similarity.",
        )
        st.caption("Hover `?` for details: Scores closer to 1.00 mean scene details match the clear target closely.")

    datasets = [
        ("RESIDE Validation (1,400 pairs)", val_summary.get("reside_validation")),
        ("HCGAN Validation (44 pairs)", val_summary.get("hcgan_validation")),
        ("Fo-Haze Held-Out Test (200 pairs)", val_summary.get("fo_haze_test")),
    ]
    d1, d2, d3 = st.columns(3)
    for col, (title, ds) in zip((d1, d2, d3), datasets):
        with col:
            if not ds:
                render_friendly_card(title, "N/A", "Unavailable", "off")
                continue
            met = ds.get("metrics", {})
            in_p = met.get("input_psnr", {}).get("mean")
            en_p = met.get("enhanced_psnr", {}).get("mean")
            in_s = met.get("input_ssim", {}).get("mean")
            en_s = met.get("enhanced_ssim", {}).get("mean")
            score_line = f"{in_p:.2f} → {en_p:.2f} dB" if (in_p is not None and en_p is not None) else "N/A"
            gain_str = f"+{(en_p - in_p):.2f} dB gain" if (in_p is not None and en_p is not None) else "Benchmark"
            sim_sub = f"Similarity Score: {in_s:.2f} → {en_s:.2f}" if (in_s is not None and en_s is not None) else None
            render_friendly_card(title, score_line, gain_str, "ok", subtitle=sim_sub)

    with st.expander("Advanced Evaluation Details"):
        st.markdown(
            f"- **Parameters:** `{ckpt.get('total_parameters', 1135611):,}` (`{ckpt.get('parameter_size_mb', 4.332)} MB`)\n"
            f"- **Evaluation Precision:** `{str(ckpt.get('precision', 'fp32')).upper()}`"
        )
        if benchmark:
            st.markdown("**Measured Inference Latency Breakdown (Batch Size 1)**")
            for row in gpu_rows:
                st.write(
                    f"- **GPU {row.get('resolution')}:** Avg `{row.get('avg_inference_ms')} ms`, "
                    f"Pipeline `{row.get('avg_total_pipeline_ms')} ms`, Peak Memory `{row.get('gpu_peak_mb')} MB`"
                )
        comp_imgs = eval_data.get("comparison_images") or []
        if comp_imgs:
            st.markdown("**Sample Benchmark Visual Comparisons (Original | Enhanced | Ground Truth)**")
            for p in comp_imgs:
                st.image(p, caption=p.split("\\")[-1].split("/")[-1], width="stretch")
