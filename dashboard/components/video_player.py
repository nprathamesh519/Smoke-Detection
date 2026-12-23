"""Synchronized video comparison player and MP4 download controls."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import streamlit as st

from dashboard.components.status_cards import render_empty_state
from dashboard.helpers.ui_helpers import read_synced_video_frame


def render_video_comparison_player(
    record: Dict[str, Any],
    view_mode: str = "Side-by-Side",
    key_prefix: str = "vid",
) -> None:
    """Render synchronized Original vs AI Improved video frames, playback toggle, and MP4 download."""
    orig_path = Path(str(record.get("original_path", "")))
    imp_path = Path(str(record.get("improved_path", "")))

    if not orig_path.is_file() or not imp_path.is_file():
        render_empty_state("Choose a video to begin.", "Select and improve a video to view side-by-side playback here.")
        return

    frame_count = max(1, int(record.get("frame_count", 1)))
    idx_key = f"{key_prefix}_frame_idx"
    play_key = f"{key_prefix}_playing"
    if idx_key not in st.session_state:
        st.session_state[idx_key] = 0
    if play_key not in st.session_state:
        st.session_state[play_key] = False

    # Video summary row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Video Resolution", f"{record.get('width', '-')} × {record.get('height', '-')}")
    c2.metric("Video Length", f"{record.get('duration_sec', '-')} s")
    c3.metric("Frames Processed", str(frame_count))
    c4.metric("Avg Frame Delay", f"{record.get('avg_frame_delay_ms', '-')} ms")

    # Synchronized Play/Pause & Frame Slider controls
    p_col, s_col, dl_col = st.columns([1.2, 3.0, 1.8], vertical_alignment="center")
    with p_col:
        is_playing = bool(st.session_state[play_key])
        if st.button(
            "⏸ Pause" if is_playing else "▶ Play Synced",
            key=f"{key_prefix}_play_btn",
            width="stretch",
        ):
            st.session_state[play_key] = not is_playing
            st.rerun()

    with s_col:
        if frame_count > 1:
            selected_idx = st.slider(
                "Compare frame",
                min_value=0,
                max_value=frame_count - 1,
                value=min(int(st.session_state[idx_key]), frame_count - 1),
                key=f"{key_prefix}_slider",
            )
            st.session_state[idx_key] = selected_idx
        else:
            selected_idx = 0

    with dl_col:
        imp_bytes = imp_path.read_bytes()
        dl_name = f"{Path(str(record.get('filename', 'video'))).stem}_improved.mp4"
        st.download_button(
            label="⬇ Download Improved Video",
            data=imp_bytes,
            file_name=dl_name,
            mime="video/mp4",
            type="primary",
            width="stretch",
            key=f"{key_prefix}_download_btn",
        )

    pair = read_synced_video_frame(orig_path, imp_path, selected_idx)
    if pair is None:
        st.warning("Unable to display this frame. Try moving the slider or processing the video again.")
        return
    orig_rgb, imp_rgb = pair

    if view_mode == "Original Only":
        st.image(orig_rgb, caption="Original Video", width="stretch")
    elif view_mode == "Improved Only":
        st.image(imp_rgb, caption="AI Improved Video", width="stretch")
    else:
        left, right = st.columns(2)
        with left:
            st.markdown("**Original**")
            st.image(orig_rgb, width="stretch")
        with right:
            st.markdown("**AI Improved**")
            st.image(imp_rgb, width="stretch")

    with st.expander("Open downloadable MP4 file players"):
        v_left, v_right = st.columns(2)
        with v_left:
            st.caption("Original MP4")
            st.video(str(orig_path))
        with v_right:
            st.caption("AI Improved MP4")
            st.video(str(imp_path))

    # Gentle non-blocking playback stepping when Play Synced is active
    if st.session_state.get(play_key) and frame_count > 1:
        import time

        next_idx = selected_idx + 1
        if next_idx >= frame_count:
            st.session_state[play_key] = False
            st.session_state[idx_key] = 0
        else:
            st.session_state[idx_key] = next_idx
            time.sleep(0.18)
            st.rerun()
