"""SmokeVision AI — User-friendly Streamlit dashboard entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is ALWAYS sys.path[0] before Streamlit's script directory
DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
if str(DASHBOARD_DIR) in sys.path:
    sys.path.remove(str(DASHBOARD_DIR))
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.components.data_client import collect_dashboard_state
from dashboard.components.header import render_app_header
from dashboard.components.sidebar import render_sidebar
from dashboard.components.styles import inject_theme_css
from dashboard.pages.help import render_help_page
from dashboard.pages.home import render_home_page
from dashboard.pages.improve_video import render_improve_video_page
from dashboard.pages.laptop_camera import render_laptop_camera_page
from dashboard.pages.model_performance import render_model_performance_page
from dashboard.pages.results import render_results_page
from dashboard.pages.settings import render_settings_page
from dashboard.helpers.session_manager import NAV_PAGES, init_session_state

SIDEBAR_ITEMS = NAV_PAGES


def main() -> None:
    st.set_page_config(
        page_title="SmokeVision AI — Enhance Smoke-Affected Video",
        page_icon="🌫️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    inject_theme_css(str(st.session_state.get("ui_theme", "Light Clean")))

    state = collect_dashboard_state()
    render_app_header(state)
    selection = render_sidebar()

    page_map = {
        "🏠 Home": render_home_page,
        "🎬 Improve a Video": render_improve_video_page,
        "📷 Use Laptop Camera": render_laptop_camera_page,
        "🔍 Results & Comparison": render_results_page,
        "📊 Model Performance": render_model_performance_page,
        "⚙️ Settings": render_settings_page,
        "❓ Help & Guide": render_help_page,
    }
    renderer = page_map.get(selection, render_home_page)
    renderer(state)


if __name__ == "__main__":
    main()
