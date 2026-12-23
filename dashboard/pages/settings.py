"""Settings page — simple preferences plus collapsible Advanced Information."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from dashboard.components.status_cards import render_friendly_card
from dashboard.helpers.status_mapper import (
    map_gpu_status,
    map_local_storage_status,
    map_model_status,
    map_storage_status,
    map_training_datasets_status,
)
from dashboard.helpers.ui_helpers import read_recent_log_lines


def render_settings_page(state: Dict[str, Any]) -> None:
    """Render beginner-friendly general, AI, and storage settings with optional technical details."""
    st.markdown("## Settings")
    st.markdown("Customize how SmokeVision AI displays comparisons and saves your enhanced videos.")

    settings = state["settings"]
    mdl_stat = state.get("model") or {}
    stg_stat = state.get("storage") or {}
    gpu_stat = state.get("gpu") or {}

    # 1. General Settings
    st.markdown("#### General Settings")
    g1, g2 = st.columns(2)
    with g1:
        theme_choice = st.selectbox(
            "App appearance",
            options=["Light Clean", "Ice-Blue Soft"],
            index=0 if st.session_state.get("ui_theme", "Light Clean") == "Light Clean" else 1,
            key="settings_theme_select",
        )
        default_view = st.selectbox(
            "Default comparison view",
            options=["Side-by-Side", "Original Only", "Improved Only"],
            index=["Side-by-Side", "Original Only", "Improved Only"].index(
                st.session_state.get("default_compare_view", "Side-by-Side")
            ),
            key="settings_view_select",
        )
    with g2:
        default_quality = st.selectbox(
            "Default video quality",
            options=["Standard", "High"],
            index=0 if st.session_state.get("default_video_quality", "Standard") == "Standard" else 1,
            key="settings_quality_select",
        )
        save_outputs = st.toggle(
            "Save processed videos automatically",
            value=bool(st.session_state.get("default_save_outputs", True)),
            key="settings_save_toggle",
        )

    st.session_state["ui_theme"] = theme_choice
    st.session_state["default_compare_view"] = default_view
    st.session_state["default_video_quality"] = default_quality
    st.session_state["default_save_outputs"] = save_outputs

    # 2. AI Settings (read-only protection for trained model)
    st.divider()
    st.markdown("#### AI Settings")
    mdl_friendly = map_model_status(mdl_stat)
    gpu_friendly = map_gpu_status(gpu_stat)
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        render_friendly_card("AI Model Status", mdl_friendly.label, mdl_friendly.badge, mdl_friendly.kind)
    with a2:
        render_friendly_card("Processing Hardware", gpu_friendly.label, gpu_friendly.badge, gpu_friendly.kind)
    with a3:
        in_res = mdl_stat.get("input_resolution") or {}
        res_txt = f"{in_res.get('width', 256)} × {in_res.get('height', 256)}"
        render_friendly_card("Model Input Size", res_txt, "Automatic", "info")
    with a4:
        render_friendly_card("Active Trained Model", "SmokeNet-Lite", "Locked for Safety", "ok")

    # 3. Storage Settings
    st.divider()
    st.markdown("#### Storage Settings — Where are my files stored?")
    stg_friendly = map_storage_status(stg_stat)
    local_friendly = map_local_storage_status(stg_stat, state.get("system") or {})
    ds_friendly = map_training_datasets_status(stg_stat)

    s1, s2, s3 = st.columns(3)
    with s1:
        render_friendly_card(
            "Local Storage",
            local_friendly.label,
            local_friendly.badge,
            local_friendly.kind,
            subtitle="Enhanced videos & checkpoints are saved on your laptop SSD.",
        )
    with s2:
        render_friendly_card(
            "Training Datasets",
            ds_friendly.label,
            ds_friendly.badge,
            ds_friendly.kind,
            subtitle=ds_friendly.detail,
        )
    with s3:
        render_friendly_card(
            "Cloud Backup",
            stg_friendly.label,
            stg_friendly.badge,
            stg_friendly.kind,
            subtitle="Optional remote backup for selected files only.",
        )

    if not stg_stat.get("supabase_connected") or stg_stat.get("storage_status") != "READY":
        st.info("Cloud backup is not configured. Your AI system can still work normally using local storage.")
        with st.expander("Optional: Cloud Backup Setup & Manual Check (Advanced)"):
            st.markdown(
                "1. Create a `.env` file in the project root from `.env.example`.\n"
                "2. Add your private Supabase service key (`SUPABASE_SECRET_KEY`) without sharing or committing `.env`.\n"
                "3. Keep bucket `smoke-datasets` set to **Private**."
            )
            if st.button("Check Cloud Backup Status", key="settings_check_cloud_btn"):
                from backend.services.storage_service import SupabaseStorageService
                from dashboard.components.data_client import _fetch_json

                if state.get("backend_connected"):
                    cloud_res = _fetch_json(str(state.get("backend_url")), "/storage/status?verify_cloud=true") or {}
                else:
                    cloud_res = SupabaseStorageService().get_status_summary(check_remote=True)
                st.session_state["explicit_cloud_check"] = cloud_res

            explicit_res = st.session_state.get("explicit_cloud_check")
            if explicit_res:
                st.caption(f"Cloud check result: {explicit_res.get('message', 'Checked.')}")

    # 4. Expandable Advanced Technical Information (only place raw diagnostics/JSON appear)
    st.divider()
    with st.expander("Advanced Information (Technical Diagnostics & Logs)"):
        st.markdown(
            f"- **Backend URL:** `{state.get('backend_url', 'http://127.0.0.1:8000')}`\n"
            f"- **Backend Connected:** `{state.get('backend_connected', False)}`\n"
            f"- **GPU Device:** `{gpu_stat.get('device_name', 'CPU Fallback')}` | "
            f"**CUDA Runtime:** `{gpu_stat.get('cuda_runtime_version', 'N/A')}`\n"
            f"- **Trained Weights Path:** `{mdl_stat.get('checkpoint_path', 'checkpoints/best_model.pth')}`"
        )
        st.markdown("**System & Configuration Snapshot**")
        st.json(
            {
                "health": state.get("health"),
                "model": {k: v for k, v in mdl_stat.items() if k != "message"},
                "gpu": gpu_stat,
                "settings": settings.model_dump(),
            }
        )
        st.markdown("**Recent Logs**")
        st.code(read_recent_log_lines(max_lines=25), language="text")
