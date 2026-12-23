"""Beginner-friendly sidebar navigation for SmokeVision AI."""

from __future__ import annotations

import streamlit as st

from dashboard.helpers.session_manager import NAV_PAGES


def render_sidebar() -> str:
    """Render clean 7-item user navigation and return selected page key."""
    with st.sidebar:
        st.markdown("### SmokeVision AI")
        st.caption("Choose what you would like to do")
        selection = st.radio(
            "Navigation",
            options=NAV_PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("All AI processing runs locally on your laptop. Original files are never overwritten.")
    return str(selection)
