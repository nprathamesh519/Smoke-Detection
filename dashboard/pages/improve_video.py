"""Improve a Video — main 4-step workflow for ordinary users."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

from backend.config import PROJECT_ROOT
from dashboard.components.progress_display import EnhancementProgressDisplay
from dashboard.components.status_cards import render_empty_state
from dashboard.components.video_player import render_video_comparison_player
from dashboard.helpers.session_manager import IMPROVED_VIDEOS_DIR, navigate_to
from dashboard.helpers.ui_helpers import process_video_streaming, safe_filename, validate_video_file


def _stage_uploaded_file(uploaded_file) -> Path:
    uploads_dir = IMPROVED_VIDEOS_DIR / "_uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(uploaded_file.name).suffix.lower() or ".mp4"
    target = uploads_dir / f"{safe_filename(uploaded_file.name)}{ext}"
    target.write_bytes(uploaded_file.getbuffer())
    return target


def render_improve_video_page(state: Dict[str, Any]) -> None:
    """Guide user through selecting a video, picking simple options, improving, and comparing."""
    st.markdown("## Improve a Video")
    st.markdown("Choose a smoke-affected video clip, run AI enhancement, and compare side by side.")

    # Step 1: Select video
    st.markdown("#### Step 1: Choose a video to improve")
    uploaded = st.file_uploader(
        "Upload an MP4, AVI, or MOV video file",
        type=["mp4", "avi", "mov"],
        accept_multiple_files=False,
        key="improve_video_uploader",
    )

    sample_video = PROJECT_ROOT / "outputs" / "phase6" / "sample_smoke_720p.mp4"
    use_sample = False
    if uploaded is None and sample_video.is_file():
        use_sample = st.checkbox(
            "Or try with the built-in sample smoke clip (`sample_smoke_720p.mp4`)",
            value=False,
            key="use_builtin_sample_clip",
        )

    source_path: Optional[Path] = None
    display_name: str = ""
    video_meta: Optional[Dict[str, Any]] = None

    if uploaded is not None:
        source_path = _stage_uploaded_file(uploaded)
        display_name = uploaded.name
    elif use_sample:
        source_path = sample_video
        display_name = sample_video.name

    if source_path is None:
        render_empty_state("Choose a video to begin.", "Select an MP4, AVI, or MOV video file above to preview and enhance it.")
        last_rec = st.session_state.get("last_video_result")
        if last_rec:
            st.divider()
            st.markdown("#### Your Last Improved Video")
            render_video_comparison_player(
                last_rec,
                view_mode=st.session_state.get("default_compare_view", "Side-by-Side"),
                key_prefix="last_improve",
            )
        return

    valid, info_or_err = validate_video_file(source_path, display_name)
    if not valid:
        st.error(str(info_or_err))
        return

    video_meta = dict(info_or_err)  # type: ignore[arg-type]
    p_left, p_right = st.columns([2, 1])
    with p_left:
        st.video(str(source_path))
    with p_right:
        st.markdown("**Selected Video**")
        st.write(f"Name: `{video_meta['filename']}`")
        st.write(f"Resolution: `{video_meta['width']} × {video_meta['height']}`")
        st.write(f"Frames: `{video_meta['frame_count']}` ({video_meta['duration_sec']} s)")
        st.write(f"Size: `{video_meta['size_mb']} MB`")

    # Step 2: Simple Processing Settings
    st.markdown("#### Step 2: Processing settings")
    s1, s2, s3 = st.columns(3)
    with s1:
        default_q = st.session_state.get("default_video_quality", "Standard")
        quality_mode = st.selectbox(
            "Video quality",
            options=["Standard", "High"],
            index=0 if default_q == "Standard" else 1,
            help="Standard keeps up to 720p for faster completion; High keeps the original dimensions.",
            key="improve_quality_select",
        )
    with s2:
        speed_mode = st.selectbox(
            "Processing speed",
            options=["Best available", "Normal"],
            index=0,
            help="Best available uses your laptop GPU server when connected.",
            key="improve_speed_select",
        )
    with s3:
        save_choice = st.selectbox(
            "Save improved video",
            options=["Yes", "No"],
            index=0 if st.session_state.get("default_save_outputs", True) else 1,
            help="Saves a copy so you can review it later in Results & Comparison.",
            key="improve_save_select",
        )

    # Step 3: Start AI Enhancement
    st.markdown("#### Step 3: Start AI enhancement")
    if st.button("✨ Improve My Video", type="primary", width="stretch", key="improve_start_btn"):
        progress_ui = EnhancementProgressDisplay()
        try:
            record = process_video_streaming(
                source_path=source_path,
                display_name=display_name,
                quality_mode=quality_mode,
                speed_mode=speed_mode,
                save_output=(save_choice == "Yes"),
                backend_connected=bool(state.get("backend_connected")),
                base_url=str(state.get("backend_url", "http://127.0.0.1:8000")),
                on_progress=progress_ui.update,
            )
            progress_ui.complete(record["frame_count"], record["processing_seconds"])
            st.session_state["last_video_result"] = record
            st.session_state["improve_done_frame_idx"] = 0
        except Exception as exc:
            st.error(f"Video improvement could not complete: {exc}")

    # Step 4: Results
    result_rec = st.session_state.get("last_video_result")
    if result_rec:
        st.divider()
        st.markdown("#### Step 4: Compare & Download")
        render_video_comparison_player(
            result_rec,
            view_mode=st.session_state.get("default_compare_view", "Side-by-Side"),
            key_prefix="improve_done",
        )
        c_left, c_right = st.columns(2)
        with c_left:
            if st.button("🔄 Process Another Video", width="stretch", key="improve_reset_btn"):
                st.session_state["last_video_result"] = None
                st.rerun()
        with c_right:
            st.button(
                "🔍 Open in Results & Comparison",
                width="stretch",
                on_click=navigate_to,
                args=("🔍 Results & Comparison",),
                key="improve_open_results_btn",
            )
