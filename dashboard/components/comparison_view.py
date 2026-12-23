"""Unified image and video Original vs AI Improved comparison widgets."""

from __future__ import annotations

from io import BytesIO
from typing import Any, Dict

import numpy as np
import streamlit as st
from PIL import Image

from dashboard.components.status_cards import render_empty_state
from dashboard.components.video_player import render_video_comparison_player


def render_image_comparison(
    image_result: Dict[str, Any] | None,
    view_mode: str = "Side-by-Side",
    key_prefix: str = "img",
) -> None:
    """Display Original vs AI Improved single image comparison with PNG download."""
    if not image_result:
        render_empty_state(
            "Choose an image to compare.",
            "Upload a smoke-affected photo above to compare Original and AI Improved results side by side.",
        )
        return

    orig_rgb: np.ndarray = image_result["original_rgb"]
    imp_rgb: np.ndarray = image_result["improved_rgb"]
    fname = str(image_result.get("filename", "image.png"))

    c1, c2, c3 = st.columns(3)
    c1.metric("Image Size", f"{orig_rgb.shape[1]} × {orig_rgb.shape[0]}")
    c2.metric("Processing Delay", f"{image_result.get('delay_ms', '-')} ms")
    c3.metric("Processor Used", str(image_result.get("processor", "Laptop")))

    if view_mode == "Original Only":
        st.image(orig_rgb, caption="Original Image", width="stretch")
    elif view_mode == "Improved Only":
        st.image(imp_rgb, caption="AI Improved Image", width="stretch")
    else:
        left, right = st.columns(2)
        with left:
            st.markdown("**Original**")
            st.image(orig_rgb, width="stretch")
        with right:
            st.markdown("**AI Improved**")
            st.image(imp_rgb, width="stretch")

    buf = BytesIO()
    Image.fromarray(imp_rgb).save(buf, format="PNG")
    st.download_button(
        label="⬇ Download Improved Image",
        data=buf.getvalue(),
        file_name=f"{fname.rsplit('.', 1)[0]}_improved.png",
        mime="image/png",
        type="primary",
        key=f"{key_prefix}_img_download",
    )


def render_comparison_panel(
    mode: str,
    view_style: str,
    video_record: Dict[str, Any] | None,
    image_record: Dict[str, Any] | None,
    key_prefix: str = "cmp",
) -> None:
    """Dispatch cleanly between Video Comparison and Image Comparison."""
    if mode == "Video Comparison":
        if video_record:
            render_video_comparison_player(video_record, view_mode=view_style, key_prefix=key_prefix)
        else:
            render_empty_state(
                "No video comparison yet.",
                "Choose a video in 'Improve a Video' first, then view or compare your results here.",
            )
    else:
        render_image_comparison(image_record, view_mode=view_style, key_prefix=key_prefix)
