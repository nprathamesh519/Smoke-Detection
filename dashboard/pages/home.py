"""Home Dashboard page for SmokeVision AI — beginner-friendly overview & actions."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from dashboard.components.status_cards import render_action_card, render_friendly_card
from dashboard.helpers.session_manager import navigate_to
from dashboard.helpers.status_mapper import (
    map_camera_status,
    map_gpu_status,
    map_local_storage_status,
    map_model_status,
    map_server_status,
    map_storage_status,
    map_training_datasets_status,
)


def render_home_page(state: Dict[str, Any]) -> None:
    """Render welcome summary, calm system readiness indicators, 3 main cards, and safety notice."""
    st.markdown("## Welcome to SmokeVision AI")
    st.markdown(
        "Improve the visibility of smoke-affected images and videos using our trained AI model."
    )

    srv = map_server_status(bool(state.get("backend_connected")), str(state.get("backend_url", "")))
    gpu = map_gpu_status(state.get("gpu") or {})
    mdl = map_model_status(state.get("model") or {})
    stg_cloud = map_storage_status(state.get("storage") or {})
    stg_local = map_local_storage_status(state.get("storage") or {}, state.get("system") or {})
    ds_local = map_training_datasets_status(state.get("storage") or {})
    cam = map_camera_status(state.get("camera") or {})

    st.markdown("#### System Readiness")
    r1_a, r1_b, r1_c = st.columns(3)
    with r1_a:
        render_friendly_card("Trained AI Model", "Ready" if mdl.kind == "ok" else mdl.label, mdl.badge, mdl.kind, mdl.detail)
    with r1_b:
        render_friendly_card("Graphics Processor", gpu.label, gpu.badge, gpu.kind, gpu.detail)
    with r1_c:
        render_friendly_card("AI Server & Camera", srv.label, cam.label, srv.kind, cam.detail)

    r2_a, r2_b, r2_c = st.columns(3)
    with r2_a:
        render_friendly_card("Local Storage", stg_local.label, stg_local.badge, stg_local.kind, stg_local.detail)
    with r2_b:
        render_friendly_card("Training Datasets", ds_local.label, ds_local.badge, ds_local.kind, ds_local.detail)
    with r2_c:
        render_friendly_card("Cloud Backup", stg_cloud.label, stg_cloud.badge, stg_cloud.kind, stg_cloud.detail)

    st.markdown("#### What would you like to do?")
    a1, a2, a3 = st.columns(3)
    with a1:
        render_action_card(
            "Improve a Video",
            "Select a saved video and let AI improve its visibility.",
            icon="🎬",
        )
        st.button(
            "Choose a Video",
            type="primary",
            width="stretch",
            on_click=navigate_to,
            args=("🎬 Improve a Video",),
            key="home_choose_video_btn",
        )
    with a2:
        render_action_card(
            "Use Laptop Camera",
            "Use your laptop webcam to process live video.",
            icon="📷",
        )
        st.button(
            "Open Camera",
            width="stretch",
            on_click=navigate_to,
            args=("📷 Use Laptop Camera",),
            key="home_open_camera_btn",
        )
    with a3:
        render_action_card(
            "View Previous Results",
            "Compare original and improved images or videos.",
            icon="🔍",
        )
        st.button(
            "View Results",
            width="stretch",
            on_click=navigate_to,
            args=("🔍 Results & Comparison",),
            key="home_view_results_btn",
        )

    st.markdown("#### How It Works")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            '<div class="sv-step-box"><div class="sv-step-num">1</div>'
            "<div><strong>Select a video or camera.</strong></div>"
            '<div class="sv-card-sub">Upload a saved clip or open your laptop webcam.</div></div>',
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            '<div class="sv-step-box"><div class="sv-step-num">2</div>'
            "<div><strong>AI processes the frames.</strong></div>"
            '<div class="sv-card-sub">SmokeVision AI works frame-by-frame on your laptop.</div></div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            '<div class="sv-step-box"><div class="sv-step-num">3</div>'
            "<div><strong>Compare the original and improved result.</strong></div>"
            '<div class="sv-card-sub">View side-by-side and download your improved video.</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="sv-safety-note">'
        "<strong>Safety Notice:</strong> AI enhancement may improve visibility, but it cannot guarantee recovery of hidden details. "
        "Do not use this system as a replacement for fire-safety equipment or emergency procedures."
        "</div>",
        unsafe_allow_html=True,
    )
