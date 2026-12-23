"""Use Laptop Camera — beginner-friendly live webcam AI enhancement page."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from dashboard.components.data_client import post_backend_json
from dashboard.components.status_cards import render_empty_state, render_friendly_card
from dashboard.helpers.session_manager import navigate_to
from dashboard.helpers.status_mapper import fmt_friendly_metric, map_camera_status, map_model_status
from dashboard.helpers.ui_helpers import probe_available_cameras


def render_laptop_camera_page(state: Dict[str, Any]) -> None:
    """Detect local laptop webcams, start/stop cleanly, and show Original vs Enhanced live feeds."""
    st.markdown("## Use Your Laptop Camera")
    st.markdown("Start your webcam and see the AI-enhanced result live.")

    backend_connected = bool(state.get("backend_connected"))
    base_url = str(state.get("backend_url", "http://127.0.0.1:8000")).rstrip("/")
    live = state.get("live_status") or {}
    camera = live.get("camera") or state.get("camera") or {}
    model = live.get("model") or state.get("model") or {}
    perf = live.get("performance") or {}

    cam_connected = bool(camera.get("connected"))
    available_cams = [] if cam_connected else probe_available_cameras(max_indices=2)

    cam_status = map_camera_status(camera)
    mdl_status = map_model_status(model)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_friendly_card("Camera Status", cam_status.label, cam_status.badge, cam_status.kind)
    with m2:
        render_friendly_card("AI Processing", mdl_status.label, mdl_status.badge, mdl_status.kind)
    with m3:
        fps_val = fmt_friendly_metric(perf.get("inference_fps") or perf.get("camera_fps"), " FPS")
        render_friendly_card("Live Speed", fps_val, "Live" if perf.get("inference_fps") else "Idle", "info")
    with m4:
        delay_val = fmt_friendly_metric(perf.get("total_latency_ms"), " ms")
        render_friendly_card("Processing Delay", delay_val, "Measured" if perf.get("total_latency_ms") else "Idle", "info")

    if not backend_connected:
        st.info(
            "The background AI Server is currently offline, so live webcam streaming is paused. "
            "You can still enhance saved clips in **Improve a Video**, or start the AI Server first."
        )
        st.button(
            "🎬 Go to Improve a Video",
            type="primary",
            on_click=navigate_to,
            args=("🎬 Improve a Video",),
            key="cam_offline_goto_video",
        )
        return

    if not available_cams and not cam_connected:
        render_empty_state(
            "No Webcam Detected",
            "No camera was detected. Connect a webcam or use the Improve a Video option.",
        )
        st.write("")
        st.button(
            "🎬 Improve a Video Instead",
            type="primary",
            on_click=navigate_to,
            args=("🎬 Improve a Video",),
            key="cam_none_goto_video",
        )
        return

    # Controls when at least one camera exists or session is active
    c_sel, c_start, c_stop = st.columns([2, 1, 1], vertical_alignment="bottom")
    with c_sel:
        cam_options = available_cams if available_cams else [0]
        selected_idx = st.selectbox(
            "Select laptop camera",
            options=cam_options,
            format_func=lambda i: f"Laptop Camera {i + 1}",
            key="webcam_select_box",
        )
    with c_start:
        if st.button(
            "▶ Start Camera",
            type="primary",
            disabled=cam_connected,
            width="stretch",
            key="webcam_start_btn",
        ):
            ok, res = post_backend_json(
                base_url,
                "/api/camera/start",
                payload={"source_type": "webcam", "source": str(selected_idx), "loop": False, "enhancement_enabled": True},
            )
            if ok:
                st.rerun()
            else:
                st.error("Unable to open your laptop camera. Please close other camera apps and try again.")
    with c_stop:
        if st.button(
            "⏹ Stop Camera",
            disabled=not cam_connected,
            width="stretch",
            key="webcam_stop_btn",
        ):
            ok, _ = post_backend_json(base_url, "/api/camera/stop", payload={})
            if ok:
                st.rerun()

    st.write("")
    if cam_connected:
        left, right = st.columns(2)
        with left:
            st.markdown("**Original Video**")
            st.markdown(
                f'<img src="{base_url}/api/stream/original" alt="Original Camera Feed" '
                'style="width:100%;border-radius:12px;border:1px solid #CFE7FF;" />',
                unsafe_allow_html=True,
            )
        with right:
            st.markdown("**AI Improved Video**")
            st.markdown(
                f'<img src="{base_url}/api/stream/enhanced" alt="AI Improved Camera Feed" '
                'style="width:100%;border-radius:12px;border:1px solid #CFE7FF;" />',
                unsafe_allow_html=True,
            )
    else:
        render_empty_state(
            "Ready for Live Camera",
            "Start your laptop camera to begin.",
        )
