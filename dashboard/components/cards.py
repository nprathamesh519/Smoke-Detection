"""Reusable card and placeholder rendering helpers for Streamlit."""

from __future__ import annotations

import html
from typing import Optional

import streamlit as st


def render_status_card(
    title: str,
    value: str,
    badge_text: str,
    badge_kind: str = "info",
    subtitle: Optional[str] = None,
) -> None:
    """Render a styled status card with an ice-blue/neutral badge."""
    pill_class = {
        "ok": "pill-ok",
        "info": "pill-info",
        "warn": "pill-warn",
        "off": "pill-off",
    }.get(badge_kind, "pill-info")

    sub_html = f'<div class="smoke-card-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="smoke-card">
            <div class="smoke-card-label">{html.escape(title)}</div>
            <div class="smoke-card-value">{html.escape(value)}</div>
            <div style="margin-top:0.35rem;">
                <span class="status-pill {pill_class}">{html.escape(badge_text)}</span>
            </div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_video_placeholder(title: str, description: str) -> None:
    """Render a clean video feed placeholder without fabricating video frames."""
    st.markdown(
        f"""
        <div class="video-placeholder">
            <div style="font-size:1.05rem;font-weight:700;color:#0369A1;margin-bottom:0.4rem;">
                {html.escape(title)}
            </div>
            <div style="font-size:0.9rem;max-width:340px;">
                {html.escape(description)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
