"""Help & Guide page — plain-English instructions and common troubleshooting."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st


def render_help_page(_state: Dict[str, Any]) -> None:
    """Render beginner-friendly tutorials and troubleshooting answers."""
    st.markdown("## How to Use SmokeVision AI")
    st.markdown(
        "Follow these quick steps to enhance a saved video or preview your laptop webcam—no technical background needed."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### How to Improve a Video")
        st.markdown(
            "1. Open **Improve a Video** from the sidebar.\n"
            "2. Select your smoke-affected video (`.mp4`, `.avi`, or `.mov`).\n"
            "3. Choose **Standard** or **High** quality and click **Improve My Video**.\n"
            "4. Wait for the progress bar to reach **Completed!**.\n"
            "5. Compare the **Original** and **AI Improved** video side by side.\n"
            "6. Click **Download Improved Video** to save your copy."
        )
    with col2:
        st.markdown("### How to Use Your Webcam")
        st.markdown(
            "1. Open **Use Laptop Camera** from the sidebar.\n"
            "2. Allow camera access if Windows prompts for permission.\n"
            "3. Click **Start Camera**.\n"
            "4. Watch the original and AI-improved video side by side.\n"
            "5. Click **Stop Camera** when you are finished."
        )

    st.divider()
    st.markdown("### Common Problems & Simple Fixes")

    issues = [
        (
            "AI Server Disconnected / Offline",
            "Make sure the background AI server terminal is running (`main.py --mode backend`). "
            "You can still use **Improve a Video** in Standalone Mode even if the server isn't started.",
        ),
        (
            "Trained AI Model Not Loaded",
            "Confirm the saved model file exists at `checkpoints/best_model.pth`, then click **Refresh** in the top-right header.",
        ),
        (
            "Webcam Not Found",
            "Check that a webcam is plugged in or built into your laptop, and close Zoom, Teams, or Windows Camera before clicking **Start Camera**.",
        ),
        (
            "Unsupported or Unreadable Video",
            "Convert the clip to a standard `.mp4`, `.avi`, or `.mov` file and make sure the file is smaller than 250 MB.",
        ),
        (
            "Not Enough Memory / Windows Paging Error",
            "Close unused browser tabs or heavy apps so at least 1.5–2 GB of laptop memory is free, or increase Windows Virtual Memory if running on an 8 GB RAM laptop.",
        ),
        (
            "Video Processing Failed Mid-Way",
            "Switch **Video quality** to **Standard** in Step 2 of **Improve a Video** and try again.",
        ),
        (
            "Cloud Backup Not Set Up",
            "Cloud backup is completely optional. All local AI enhancement, video saving, and downloading work normally without it.",
        ),
    ]
    for title, solution in issues:
        with st.expander(title):
            st.write(solution)
