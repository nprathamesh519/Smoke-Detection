"""Memory-safe video validation, frame-by-frame AI enhancement, and camera discovery helpers."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
import streamlit as st

from backend.config import PROJECT_ROOT, get_settings
from dashboard.helpers.session_manager import IMPROVED_VIDEOS_DIR

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
MAX_UPLOAD_MB = 250


def safe_filename(name: str) -> str:
    stem = Path(name).stem
    clean = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_")
    return clean or "video"


def validate_video_file(video_path: Path, display_name: str) -> Tuple[bool, Dict[str, Any] | str]:
    """Validate extension, file size, OpenCV readability, resolution, and frame count."""
    ext = Path(display_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return False, "Unsupported video format. Please choose an MP4, AVI, or MOV file."

    if not video_path.is_file() or video_path.stat().st_size == 0:
        return False, "Sorry, this video file appears to be empty. Please select another video."

    size_mb = video_path.stat().st_size / (1024 ** 2)
    if size_mb > MAX_UPLOAD_MB:
        return False, f"This video is {size_mb:.0f} MB, which exceeds the {MAX_UPLOAD_MB} MB safe upload limit."

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return False, "Sorry, this video could not be opened. Please select another video."

    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, first_frame = cap.read()
        if not ok or first_frame is None or width < 16 or height < 16:
            return False, "Sorry, this video could not be opened. Please select another video."
        if frame_count <= 0:
            # Count cautiously up to reasonable scan if container header lacks frame count
            frame_count = 1
        eff_fps = fps if 1.0 <= fps <= 120.0 else 24.0
        duration_sec = round(frame_count / eff_fps, 1)
        return True, {
            "filename": display_name,
            "width": width,
            "height": height,
            "fps": round(eff_fps, 2),
            "frame_count": frame_count,
            "duration_sec": duration_sec,
            "size_mb": round(size_mb, 2),
        }
    finally:
        cap.release()


@st.cache_resource(show_spinner=False)
def _get_standalone_processor():
    """Load SmokeNet-Lite ONCE when FastAPI server is offline for standalone laptop processing."""
    from backend.services.frame_processor import FrameProcessor
    from backend.services.model_service import ModelService

    settings = get_settings()
    svc = ModelService(settings=settings)
    svc.load_model()
    return FrameProcessor(model_service=svc, settings=settings)


def _enhance_bgr_via_backend(
    session: requests.Session,
    base_url: str,
    frame_bgr: np.ndarray,
    jpeg_quality: int = 85,
) -> Optional[np.ndarray]:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise ValueError("Unable to prepare video frame for AI processing.")
    up = session.post(
        f"{base_url.rstrip('/')}/api/frames?sync=true",
        data=buf.tobytes(),
        headers={"Content-Type": "image/jpeg"},
        timeout=15.0,
    )
    if up.status_code != 200:
        raise RuntimeError(f"AI Server returned HTTP {up.status_code}")
    up_json = up.json()
    if not up_json.get("enhancement_applied"):
        return None
    snap = session.get(f"{base_url.rstrip('/')}/api/snapshot/enhanced", timeout=10.0)
    if snap.status_code != 200:
        return None
    arr = np.frombuffer(snap.content, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def enhance_single_image(
    image_bgr: np.ndarray,
    backend_connected: bool,
    base_url: str,
) -> Tuple[np.ndarray, float, str]:
    """Enhance one BGR image via FastAPI (preferred) or standalone local model fallback."""
    t0 = time.perf_counter()
    if backend_connected:
        try:
            with requests.Session() as sess:
                enhanced = _enhance_bgr_via_backend(sess, base_url, image_bgr)
                if enhanced is not None:
                    return enhanced, round((time.perf_counter() - t0) * 1000.0, 1), "AI Server GPU"
        except Exception:
            pass

    proc = _get_standalone_processor()
    pkg = proc.process_bgr(image_bgr, frame_seq=1)
    if pkg.enhanced_bgr is None:
        raise RuntimeError(pkg.warning or "The AI model is not ready yet.")
    device_label = "GPU" if proc.model_service.device == "cuda" else "Laptop Processor"
    return pkg.enhanced_bgr, round((time.perf_counter() - t0) * 1000.0, 1), device_label


def process_video_streaming(
    source_path: Path,
    display_name: str,
    quality_mode: str,
    speed_mode: str,
    save_output: bool,
    backend_connected: bool,
    base_url: str,
    on_progress: Callable[[int, int, str], None],
) -> Dict[str, Any]:
    """Stream video frame-by-frame through SmokeNet-Lite without loading full video into RAM."""
    ok_val, info_or_err = validate_video_file(source_path, display_name)
    if not ok_val:
        raise ValueError(str(info_or_err))
    meta = dict(info_or_err)  # type: ignore[arg-type]

    on_progress(0, meta["frame_count"], "Preparing your video...")

    IMPROVED_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = safe_filename(display_name)

    if save_output:
        orig_copy_path = IMPROVED_VIDEOS_DIR / f"{stem}_{stamp}_original.mp4"
        improved_path = IMPROVED_VIDEOS_DIR / f"{stem}_{stamp}_improved.mp4"
    else:
        preview_dir = IMPROVED_VIDEOS_DIR / "_session_preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        orig_copy_path = preview_dir / f"{stem}_original.mp4"
        improved_path = preview_dir / f"{stem}_improved.mp4"

    # Quality choice controls optional downscale only for ultra-high >720p videos in Standard mode
    src_w, src_h = meta["width"], meta["height"]
    out_w, out_h = src_w, src_h
    if quality_mode == "Standard" and max(src_w, src_h) > 1280:
        scale = 1280.0 / max(src_w, src_h)
        out_w = max(16, int(round(src_w * scale)) // 2 * 2)
        out_h = max(16, int(round(src_h * scale)) // 2 * 2)

    cap = cv2.VideoCapture(str(source_path))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    orig_writer = cv2.VideoWriter(str(orig_copy_path), fourcc, meta["fps"], (out_w, out_h))
    imp_writer = cv2.VideoWriter(str(improved_path), fourcc, meta["fps"], (out_w, out_h))

    if not cap.isOpened() or not orig_writer.isOpened() or not imp_writer.isOpened():
        cap.release()
        orig_writer.release()
        imp_writer.release()
        raise RuntimeError("Could not initialize video writer for output playback.")

    use_backend = backend_connected and speed_mode == "Best available"
    sess = requests.Session() if use_backend else None
    standalone_proc = None if use_backend else _get_standalone_processor()
    if not use_backend and not standalone_proc.model_service.get_status().get("loaded"):
        cap.release()
        orig_writer.release()
        imp_writer.release()
        raise RuntimeError("AI model weights are not loaded on this computer yet.")

    t_start = time.perf_counter()
    processed = 0
    total_frames = max(1, meta["frame_count"])

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                break

            if (frame_bgr.shape[1], frame_bgr.shape[0]) != (out_w, out_h):
                frame_bgr = cv2.resize(frame_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)

            orig_writer.write(frame_bgr)

            if processed == 0:
                on_progress(1, total_frames, "AI is improving visibility...")
            elif processed % 5 == 0:
                on_progress(min(processed, total_frames), total_frames, "Processing video frames...")

            enhanced_bgr = None
            if use_backend and sess is not None:
                try:
                    enhanced_bgr = _enhance_bgr_via_backend(sess, base_url, frame_bgr)
                except Exception:
                    use_backend = False
                    standalone_proc = _get_standalone_processor()

            if enhanced_bgr is None:
                if standalone_proc is None:
                    standalone_proc = _get_standalone_processor()
                pkg = standalone_proc.process_bgr(frame_bgr, frame_seq=processed + 1)
                if pkg.enhanced_bgr is None:
                    raise RuntimeError(pkg.warning or "AI enhancement could not process this video.")
                enhanced_bgr = pkg.enhanced_bgr

            if (enhanced_bgr.shape[1], enhanced_bgr.shape[0]) != (out_w, out_h):
                enhanced_bgr = cv2.resize(enhanced_bgr, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

            imp_writer.write(enhanced_bgr)
            processed += 1
    finally:
        cap.release()
        orig_writer.release()
        imp_writer.release()
        if sess is not None:
            sess.close()

    if processed == 0:
        raise ValueError("Sorry, this video could not be opened. Please select another video.")

    on_progress(total_frames, total_frames, "Saving your improved video...")
    duration_proc = round(time.perf_counter() - t_start, 2)
    avg_delay_ms = round((duration_proc * 1000.0) / processed, 1)

    record = {
        "id": f"{stem}_{stamp}",
        "filename": display_name,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "width": out_w,
        "height": out_h,
        "fps": meta["fps"],
        "frame_count": processed,
        "duration_sec": round(processed / meta["fps"], 1),
        "processing_seconds": duration_proc,
        "avg_frame_delay_ms": avg_delay_ms,
        "saved": bool(save_output),
        "original_path": str(orig_copy_path),
        "improved_path": str(improved_path),
    }

    if save_output:
        meta_path = IMPROVED_VIDEOS_DIR / f"{stem}_{stamp}.meta.json"
        meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    on_progress(total_frames, total_frames, "Completed!")
    return record


def read_synced_video_frame(
    original_path: str | Path,
    improved_path: str | Path,
    frame_index: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Read a single synchronized RGB frame pair from disk without buffering entire videos."""
    orig_p = Path(original_path)
    imp_p = Path(improved_path)
    if not orig_p.is_file() or not imp_p.is_file():
        return None

    cap_o = cv2.VideoCapture(str(orig_p))
    cap_e = cv2.VideoCapture(str(imp_p))
    try:
        idx = max(0, int(frame_index))
        cap_o.set(cv2.CAP_PROP_POS_FRAMES, idx)
        cap_e.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok1, bgr1 = cap_o.read()
        ok2, bgr2 = cap_e.read()
        if not ok1 or not ok2 or bgr1 is None or bgr2 is None:
            return None
        return cv2.cvtColor(bgr1, cv2.COLOR_BGR2RGB), cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB)
    finally:
        cap_o.release()
        cap_e.release()


def probe_available_cameras(max_indices: int = 2) -> List[int]:
    """Quickly detect locally attached webcams and release immediately."""
    found: List[int] = []
    for idx in range(max_indices):
        cap = cv2.VideoCapture(idx)
        try:
            if cap is not None and cap.isOpened():
                found.append(idx)
        finally:
            if cap is not None:
                cap.release()
    return found


def read_recent_log_lines(max_lines: int = 35) -> str:
    """Return recent backend/app log tail safely for Settings -> Advanced Information."""
    log_path = PROJECT_ROOT / "logs" / "backend.log"
    if not log_path.is_file():
        log_path = PROJECT_ROOT / "logs" / "app.log"
    if not log_path.is_file():
        return "No log entries recorded yet."
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except Exception:
        return "Logs could not be read."
