"""Results & Comparison page — See the Difference across videos and images."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from dashboard.components.comparison_view import render_comparison_panel
from dashboard.components.status_cards import render_empty_state
from dashboard.helpers.session_manager import list_saved_results, navigate_to
from dashboard.helpers.ui_helpers import enhance_single_image


def render_results_page(state: Dict[str, Any]) -> None:
    """Compare Original vs AI Improved videos or photos, and manage saved downloads."""
    st.markdown("## See the Difference")
    st.markdown("Compare original and AI-improved images or videos side by side.")

    c_type, c_view = st.columns(2)
    with c_type:
        compare_kind = st.radio(
            "Compare type",
            options=["Video Comparison", "Image Comparison"],
            horizontal=True,
            key="results_compare_kind",
        )
    with c_view:
        view_options = ["Side-by-Side", "Original Only", "Improved Only"]
        default_view = st.session_state.get("default_compare_view", "Side-by-Side")
        idx = view_options.index(default_view) if default_view in view_options else 0
        view_style = st.radio(
            "Display view",
            options=view_options,
            index=idx,
            horizontal=True,
            key="results_view_style",
        )

    if compare_kind == "Image Comparison":
        uploaded_img = st.file_uploader(
            "Choose a smoke-affected photo to enhance (PNG or JPG)",
            type=["png", "jpg", "jpeg"],
            key="results_img_uploader",
        )
        if uploaded_img is not None:
            try:
                pil_img = Image.open(uploaded_img).convert("RGB")
                rgb = np.asarray(pil_img, dtype=np.uint8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if st.button("✨ Improve Photo", type="primary", key="results_improve_img_btn"):
                    with st.spinner("AI is improving visibility..."):
                        enh_bgr, delay_ms, proc_name = enhance_single_image(
                            bgr,
                            backend_connected=bool(state.get("backend_connected")),
                            base_url=str(state.get("backend_url", "http://127.0.0.1:8000")),
                        )
                        st.session_state["last_image_result"] = {
                            "filename": uploaded_img.name,
                            "original_rgb": rgb,
                            "improved_rgb": cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2RGB),
                            "delay_ms": delay_ms,
                            "processor": proc_name,
                        }
            except Exception as exc:
                st.error(f"Could not process this photo: {exc}")

        render_comparison_panel(
            mode="Image Comparison",
            view_style=view_style,
            video_record=None,
            image_record=st.session_state.get("last_image_result"),
            key_prefix="results_img",
        )
        return

    # Video Comparison mode
    saved_list = list_saved_results()
    active_video = st.session_state.get("last_video_result")
    choices = []
    if active_video:
        choices.append(active_video)
    for item in saved_list:
        if not active_video or item.get("id") != active_video.get("id"):
            choices.append(item)

    if not choices:
        render_empty_state(
            "Choose a video to begin.",
            "No processed videos found yet. Enhance a video in Improve a Video to compare it here.",
        )
        st.write("")
        st.button(
            "🎬 Improve a Video",
            type="primary",
            on_click=navigate_to,
            args=("🎬 Improve a Video",),
            key="results_goto_improve",
        )
        return

    selected_idx = st.selectbox(
        "Select processed video",
        options=list(range(len(choices))),
        format_func=lambda i: f"{choices[i].get('filename', 'Video')} ({choices[i].get('created_at', '')})",
        key="results_video_selector",
    )
    selected_rec = choices[selected_idx]
    render_comparison_panel(
        mode="Video Comparison",
        view_style=view_style,
        video_record=selected_rec,
        image_record=None,
        key_prefix=f"results_vid_{selected_idx}",
    )

    if saved_list:
        st.divider()
        st.markdown("#### Saved Results History")
        for idx_s, entry in enumerate(saved_list[:10]):
            imp_file = Path(str(entry.get("improved_path", "")))
            if not imp_file.is_file():
                continue
            r1, r2, r3, r4, r5 = st.columns([2.2, 1.3, 1.2, 1.1, 1.4], vertical_alignment="center")
            r1.write(f"**{entry.get('filename', 'Video')}**")
            r2.caption(str(entry.get("created_at", "-")))
            r3.caption(f"{entry.get('width', '-')} × {entry.get('height', '-')}")
            r4.caption(f"{entry.get('processing_seconds', '-')} s")
            with r5:
                st.download_button(
                    "Download",
                    data=imp_file.read_bytes(),
                    file_name=f"{Path(str(entry.get('filename', 'video'))).stem}_improved.mp4",
                    mime="video/mp4",
                    key=f"history_dl_{idx_s}",
                    width="stretch",
                )
