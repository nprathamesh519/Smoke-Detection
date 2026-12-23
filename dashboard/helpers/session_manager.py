"""Streamlit session state initialization, navigation callbacks, and saved outputs index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from backend.config import PROJECT_ROOT

NAV_PAGES = [
    "🏠 Home",
    "🎬 Improve a Video",
    "📷 Use Laptop Camera",
    "🔍 Results & Comparison",
    "📊 Model Performance",
    "⚙️ Settings",
    "❓ Help & Guide",
]

PAGE_ALIASES = {
    "Home": "🏠 Home",
    "Improve a Video": "🎬 Improve a Video",
    "Use Laptop Camera": "📷 Use Laptop Camera",
    "Results & Comparison": "🔍 Results & Comparison",
    "Model Performance": "📊 Model Performance",
    "Settings": "⚙️ Settings",
    "Help & Guide": "❓ Help & Guide",
}

IMPROVED_VIDEOS_DIR = PROJECT_ROOT / "outputs" / "improved_videos"


def navigate_to(page: str) -> None:
    """Callback-safe navigation helper updating sidebar selection before rerun."""
    canonical = PAGE_ALIASES.get(page, page)
    if canonical in NAV_PAGES:
        st.session_state["nav_page"] = canonical


def init_session_state() -> None:
    """Initialize predictable UI defaults across all SmokeVision AI pages."""
    defaults: Dict[str, Any] = {
        "nav_page": NAV_PAGES[0],
        "ui_theme": "Light Clean",
        "default_compare_view": "Side-by-Side",
        "default_save_outputs": True,
        "default_video_quality": "Standard",
        "last_video_result": None,
        "last_image_result": None,
        "webcam_active": False,
        "webcam_selected_index": 0,
        "video_preview_frame_idx": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def list_saved_results() -> List[Dict[str, Any]]:
    """Return user-friendly metadata for saved enhanced videos and images."""
    if not IMPROVED_VIDEOS_DIR.is_dir():
        return []
    entries: List[Dict[str, Any]] = []
    for meta_path in sorted(IMPROVED_VIDEOS_DIR.glob("*.meta.json"), reverse=True):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            orig = Path(data.get("original_path", ""))
            enh = Path(data.get("improved_path", ""))
            if orig.is_file() and enh.is_file():
                entries.append(data)
        except Exception:
            continue
    return entries
