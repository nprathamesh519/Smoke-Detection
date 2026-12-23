"""Reusable user-friendly rounded status, readiness, and action cards."""

from __future__ import annotations

import html
from typing import Optional

import streamlit as st


def render_friendly_card(
    title: str,
    value: str,
    badge_text: str,
    badge_kind: str = "info",
    subtitle: Optional[str] = None,
) -> None:
    """Render a soft-shadow rounded card with friendly status pill."""
    pill_class = {
        "ok": "pill-ok",
        "info": "pill-info",
        "warn": "pill-warn",
        "off": "pill-off",
    }.get(badge_kind, "pill-info")

    sub_html = f'<div class="sv-card-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="sv-card">
            <div class="sv-card-label">{html.escape(title)}</div>
            <div class="sv-card-value">{html.escape(value)}</div>
            <div><span class="sv-pill {pill_class}">{html.escape(badge_text)}</span></div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_action_card(title: str, description: str, icon: str = "✨") -> None:
    """Render one of the main Home page workflow cards."""
    st.markdown(
        f"""
        <div class="sv-feature-card">
            <div style="font-size:1.35rem;margin-bottom:0.35rem;">{html.escape(icon)}</div>
            <div style="font-size:1.08rem;font-weight:700;color:#0C2D48;margin-bottom:0.3rem;">
                {html.escape(title)}
            </div>
            <div style="font-size:0.9rem;color:#475569;line-height:1.45;">
                {html.escape(description)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    """Render a calm, helpful ice-blue empty state instead of a black box."""
    st.markdown(
        f"""
        <div class="sv-empty-box">
            <div style="font-size:1.05rem;font-weight:700;color:#0369A1;margin-bottom:0.35rem;">
                {html.escape(title)}
            </div>
            <div style="font-size:0.9rem;max-width:380px;line-height:1.45;">
                {html.escape(message)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
