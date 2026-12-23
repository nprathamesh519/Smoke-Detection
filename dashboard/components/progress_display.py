"""Plain-English progress display helper for streaming AI video enhancement."""

from __future__ import annotations

import streamlit as st


class EnhancementProgressDisplay:
    """Updates progress bar and user-friendly stage messages without technical jargon."""

    def __init__(self) -> None:
        self._status_box = st.empty()
        self._bar = st.progress(0)
        self._detail = st.empty()

    def update(self, current_frame: int, total_frames: int, stage_message: str) -> None:
        total = max(1, int(total_frames))
        cur = max(0, min(int(current_frame), total))
        frac = cur / total
        self._status_box.info(stage_message)
        self._bar.progress(frac)
        self._detail.caption(f"Processed {cur} of {total} frames")

    def complete(self, total_frames: int, duration_sec: float) -> None:
        self._bar.progress(1.0)
        self._status_box.success("Completed! Your improved video is ready to compare and download.")
        self._detail.caption(f"Finished {total_frames} frames in {duration_sec:.1f} seconds.")
