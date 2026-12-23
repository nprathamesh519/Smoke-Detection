"""Compatibility exports mapping legacy/page imports to redesigned SmokeVision AI pages."""

from __future__ import annotations

from dashboard.pages.help import render_help_page
from dashboard.pages.home import render_home_page
from dashboard.pages.improve_video import render_improve_video_page
from dashboard.pages.laptop_camera import render_laptop_camera_page
from dashboard.pages.model_performance import render_model_performance_page
from dashboard.pages.results import render_results_page
from dashboard.pages.settings import render_settings_page

# Friendly aliases preserved for external imports
render_dashboard_overview = render_home_page
render_live_smoke_enhancement = render_laptop_camera_page
render_model_evaluation = render_model_performance_page
render_settings_view = render_settings_page

__all__ = [
    "render_home_page",
    "render_improve_video_page",
    "render_laptop_camera_page",
    "render_results_page",
    "render_model_performance_page",
    "render_settings_page",
    "render_help_page",
    "render_dashboard_overview",
    "render_live_smoke_enhancement",
    "render_model_evaluation",
    "render_settings_view",
]
