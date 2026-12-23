"""Branded SmokeVision AI header with status pill and Help shortcut."""

from __future__ import annotations

import html
from typing import Any, Dict

import streamlit as st

from dashboard.helpers.session_manager import navigate_to
from dashboard.helpers.status_mapper import map_server_status

_LOGO_SVG = (
    '<svg width="42" height="42" viewBox="0 0 42 42" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="42" height="42" rx="11" fill="#0284C7"/>'
    '<path d="M10 21C13 15.5 29 15.5 32 21C29 26.5 13 26.5 10 21Z" stroke="white" stroke-width="2.4" stroke-linejoin="round"/>'
    '<circle cx="21" cy="21" r="4.2" fill="white"/>'
    '<path d="M9 12.5C13 10.8 18 10.8 22 12.5" stroke="#BAE6FD" stroke-width="2" stroke-linecap="round"/>'
    "</svg>"
)


def render_app_header(state: Dict[str, Any]) -> None:
    """Render the clean SaaS-style SmokeVision AI header banner."""
    srv = map_server_status(bool(state.get("backend_connected")), str(state.get("backend_url", "")))
    pill_cls = {
        "ok": "pill-ok",
        "info": "pill-info",
        "warn": "pill-warn",
        "off": "pill-off",
    }.get(srv.kind, "pill-info")

    left, right = st.columns([5, 1.4], vertical_alignment="center")
    with left:
        st.markdown(
            f"""
            <div class="sv-header-card">
                <div style="display:flex;align-items:center;gap:0.9rem;flex-wrap:wrap;">
                    <div>{_LOGO_SVG}</div>
                    <div>
                        <div style="display:flex;align-items:center;gap:0.75rem;flex-wrap:wrap;">
                            <h1 class="sv-brand-title">SmokeVision AI</h1>
                            <span class="sv-pill {pill_cls}" style="margin-top:0;">{html.escape(srv.label)}</span>
                        </div>
                        <p class="sv-tagline">See More Clearly. Understand Smoke-Affected Scenes.</p>
                        <p class="sv-subtitle">AI-powered image and video enhancement system.</p>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.button(
            "❓ Help",
            width="stretch",
            on_click=navigate_to,
            args=("❓ Help & Guide",),
            key="header_help_btn",
        )
        if st.button("🔄 Refresh", width="stretch", key="header_refresh_btn"):
            st.rerun()
