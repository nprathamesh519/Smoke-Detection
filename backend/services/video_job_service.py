"""Streaming video job processor and saved-results manager reusing the single-load FrameProcessor."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from backend.config import PROJECT_ROOT
from backend.services.frame_processor import FrameProcessor
from utils.image_utils import frame_to_jpeg_bytes
from utils.logger import get_backend_logger

logger = get_backend_logger()

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_VIDEO_UPLOAD_BYTES = 250 * 1024 * 1024
IMPROVED_VIDEOS_DIR = PROJECT_ROOT / "outputs" / "improved_videos"


def _safe_stem(name: str) -> str:
    stem = Path(name).stem
    clean = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_")
    return clean or "video"


def _safe_result_id(result_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", result_id):
        raise ValueError("Invalid result identifier.")
    return result_id


@dataclass
class VideoEnhancementJob:
    job_id: str
    result_id: str
    filename: str
    quality_mode: str
    save_output: bool
    status: str = "queued"  # queued | processing | completed | cancelled | failed
    stage_message: str = "Preparing your video..."
    processed_frames: int = 0
    total_frames: int = 0
    progress_pct: float = 0.0
    input_resolution: Optional[Dict[str, int]] = None
    output_resolution: Optional[Dict[str, int]] = None
    fps: Optional[float] = None
    processing_seconds: Optional[float] = None
    actual_processing_fps: Optional[float] = None
    output_size_bytes: Optional[int] = None
    audio_preserved: bool = False
    audio_note: str = ""
    original_path: Optional[str] = None
    improved_path: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))
    error: Optional[str] = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "result_id": self.result_id,
            "filename": self.filename,
            "quality_mode": self.quality_mode,
            "save_output": self.save_output,
            "status": self.status,
            "stage_message": self.stage_message,
            "processed_frames": self.processed_frames,
            "total_frames": self.total_frames,
            "progress_pct": self.progress_pct,
            "input_resolution": self.input_resolution,
            "output_resolution": self.output_resolution,
            "fps": self.fps,
            "processing_seconds": self.processing_seconds,
            "actual_processing_fps": self.actual_processing_fps,
            "output_size_bytes": self.output_size_bytes,
            "audio_preserved": self.audio_preserved,
            "audio_note": self.audio_note,
            "created_at": self.created_at,
            "error": self.error,
        }


class VideoJobService:
    """Executes bounded frame-by-frame video jobs using the single-load SmokeNet-Lite processor."""

    def __init__(self, processor: FrameProcessor, output_dir: Optional[Path] = None) -> None:
        self.processor = processor
        self.output_dir = output_dir or IMPROVED_VIDEOS_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: Dict[str, VideoEnhancementJob] = {}
        self._session_paths: Dict[str, Dict[str, Path]] = {}
        self._lock = threading.Lock()
        self._gpu_job_lock = threading.Lock()  # Serialize full-video jobs on 4 GB VRAM laptop
        self._shutdown_event = threading.Event()
        self._threads: List[threading.Thread] = []

    def shutdown(self) -> None:
        self._shutdown_event.set()
        with self._lock:
            for job in self._jobs.values():
                if job.status in ("queued", "processing"):
                    job.cancel_event.set()
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=2.0)

    def start_video_job(
        self,
        temp_upload_path: Path,
        original_filename: str,
        quality_mode: str = "Standard",
        save_output: bool = True,
    ) -> VideoEnhancementJob:
        """Validate uploaded video file, queue background enhancement job, and return job state."""
        ext = Path(original_filename).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            temp_upload_path.unlink(missing_ok=True)
            raise ValueError("Unsupported video format. Please upload an MP4, AVI, or MOV file.")

        if not temp_upload_path.is_file() or temp_upload_path.stat().st_size == 0:
            temp_upload_path.unlink(missing_ok=True)
            raise ValueError("Uploaded video file is empty.")

        if temp_upload_path.stat().st_size > MAX_VIDEO_UPLOAD_BYTES:
            temp_upload_path.unlink(missing_ok=True)
            raise ValueError("Uploaded video exceeds the 250 MB safety limit.")

        cap = cv2.VideoCapture(str(temp_upload_path))
        try:
            if not cap.isOpened():
                raise ValueError("Sorry, this video could not be opened. Please select another video.")
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            ok, first = cap.read()
            if not ok or first is None or src_w < 16 or src_h < 16:
                raise ValueError("Sorry, this video could not be opened. Please select another video.")
            eff_fps = round(raw_fps if 1.0 <= raw_fps <= 120.0 else 24.0, 2)
            total_frames = max(1, total_frames)
        except Exception:
            temp_upload_path.unlink(missing_ok=True)
            raise
        finally:
            cap.release()

        model_stat = self.processor.model_service.get_status()
        if not model_stat.get("loaded"):
            temp_upload_path.unlink(missing_ok=True)
            raise RuntimeError("Trained AI model is not loaded yet.")

        q_norm = "High" if str(quality_mode).strip().lower() == "high" else "Standard"
        out_w, out_h = src_w, src_h
        if q_norm == "Standard" and max(src_w, src_h) > 1280:
            scale = 1280.0 / max(src_w, src_h)
            out_w = max(16, int(round(src_w * scale)) // 2 * 2)
            out_h = max(16, int(round(src_h * scale)) // 2 * 2)

        job_id = uuid.uuid4().hex[:12]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_id = f"{_safe_stem(original_filename)}_{stamp}_{job_id[:6]}"

        job = VideoEnhancementJob(
            job_id=job_id,
            result_id=result_id,
            filename=original_filename,
            quality_mode=q_norm,
            save_output=bool(save_output),
            status="queued",
            stage_message="Preparing your video...",
            total_frames=total_frames,
            input_resolution={"width": src_w, "height": src_h},
            output_resolution={"width": out_w, "height": out_h},
            fps=eff_fps,
        )
        with self._lock:
            self._jobs[job_id] = job

        worker = threading.Thread(
            target=self._run_job,
            args=(job, temp_upload_path, out_w, out_h, eff_fps),
            name=f"video-job-{job_id}",
            daemon=True,
        )
        self._threads.append(worker)
        worker.start()
        return job

    def _run_job(
        self,
        job: VideoEnhancementJob,
        temp_upload_path: Path,
        out_w: int,
        out_h: int,
        eff_fps: float,
    ) -> None:
        target_dir = self.output_dir if job.save_output else (self.output_dir / "_session_preview")
        target_dir.mkdir(parents=True, exist_ok=True)
        orig_path = target_dir / f"{job.result_id}_original.mp4"
        imp_path = target_dir / f"{job.result_id}_improved.mp4"
        raw_imp_path = target_dir / f"{job.result_id}_improved_raw.mp4"

        cap = None
        orig_writer = None
        imp_writer = None
        t_start = time.perf_counter()

        try:
            with self._gpu_job_lock:
                if job.cancel_event.is_set() or self._shutdown_event.is_set():
                    job.status = "cancelled"
                    job.stage_message = "Video processing cancelled."
                    return

                job.status = "processing"
                job.stage_message = "AI is improving visibility..."

                cap = cv2.VideoCapture(str(temp_upload_path))
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                orig_writer = cv2.VideoWriter(str(orig_path), fourcc, eff_fps, (out_w, out_h))
                imp_writer = cv2.VideoWriter(str(raw_imp_path), fourcc, eff_fps, (out_w, out_h))

                if not cap.isOpened() or not orig_writer.isOpened() or not imp_writer.isOpened():
                    raise RuntimeError("Failed to initialize video decoder or encoder.")

                processed = 0
                while not job.cancel_event.is_set() and not self._shutdown_event.is_set():
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        break
                    if (frame_bgr.shape[1], frame_bgr.shape[0]) != (out_w, out_h):
                        frame_bgr = cv2.resize(frame_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)

                    orig_writer.write(frame_bgr)
                    pkg = self.processor.process_bgr(frame_bgr, frame_seq=processed + 1, encode_outputs=False)
                    if pkg.enhanced_bgr is None:
                        raise RuntimeError(pkg.warning or "AI enhancement failed while processing video frames.")

                    enhanced = pkg.enhanced_bgr
                    if (enhanced.shape[1], enhanced.shape[0]) != (out_w, out_h):
                        enhanced = cv2.resize(enhanced, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

                    imp_writer.write(enhanced)
                    processed += 1
                    job.processed_frames = processed
                    total_est = max(job.total_frames, processed)
                    job.total_frames = total_est
                    job.progress_pct = round(min(95.0, (processed / total_est) * 95.0), 1)
                    if processed >= 2:
                        job.stage_message = "Processing video frames..."

                cap.release()
                cap = None
                orig_writer.release()
                orig_writer = None
                imp_writer.release()
                imp_writer = None

                if job.cancel_event.is_set() or self._shutdown_event.is_set():
                    orig_path.unlink(missing_ok=True)
                    raw_imp_path.unlink(missing_ok=True)
                    imp_path.unlink(missing_ok=True)
                    job.status = "cancelled"
                    job.stage_message = "Video processing cancelled."
                    return

                if processed == 0 or not orig_path.is_file() or not raw_imp_path.is_file():
                    raise RuntimeError("No frames could be processed from this video.")

                job.stage_message = "Saving your improved video..."
                audio_preserved = False
                audio_note = "Original audio preservation requires ffmpeg; output contains enhanced video frames."

                ffmpeg_bin = shutil.which("ffmpeg")
                if ffmpeg_bin:
                    try:
                        cmd = [
                            ffmpeg_bin,
                            "-y",
                            "-i",
                            str(raw_imp_path),
                            "-i",
                            str(temp_upload_path),
                            "-c:v",
                            "copy",
                            "-c:a",
                            "aac",
                            "-map",
                            "0:v:0",
                            "-map",
                            "1:a:0?",
                            "-shortest",
                            str(imp_path),
                        ]
                        res = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
                        if res.returncode == 0 and imp_path.is_file() and imp_path.stat().st_size > 0:
                            raw_imp_path.unlink(missing_ok=True)
                            audio_preserved = True
                            audio_note = "Original audio preserved."
                        else:
                            shutil.move(str(raw_imp_path), str(imp_path))
                    except Exception:
                        shutil.move(str(raw_imp_path), str(imp_path))
                else:
                    shutil.move(str(raw_imp_path), str(imp_path))

                # Confirm outputs exist on disk before ever marking job completed
                if not imp_path.is_file() or imp_path.stat().st_size == 0:
                    raise RuntimeError("Processed output video file could not be verified on disk.")

                elapsed = round(time.perf_counter() - t_start, 2)
                actual_fps = round(processed / elapsed, 2) if elapsed > 0 else None
                out_size = imp_path.stat().st_size

                with self._lock:
                    self._session_paths[job.result_id] = {
                        "original": orig_path,
                        "improved": imp_path,
                    }

                if job.save_output:
                    meta_payload = {
                        "id": job.result_id,
                        "filename": job.filename,
                        "created_at": job.created_at,
                        "width": out_w,
                        "height": out_h,
                        "fps": eff_fps,
                        "frame_count": processed,
                        "duration_sec": round(processed / eff_fps, 1),
                        "processing_seconds": elapsed,
                        "actual_processing_fps": actual_fps,
                        "avg_frame_delay_ms": round((elapsed * 1000.0) / processed, 1),
                        "output_size_bytes": out_size,
                        "audio_preserved": audio_preserved,
                        "saved": True,
                        "original_path": str(orig_path),
                        "improved_path": str(imp_path),
                    }
                    (self.output_dir / f"{job.result_id}.meta.json").write_text(
                        json.dumps(meta_payload, indent=2),
                        encoding="utf-8",
                    )

                job.processing_seconds = elapsed
                job.actual_processing_fps = actual_fps
                job.output_size_bytes = out_size
                job.audio_preserved = audio_preserved
                job.audio_note = audio_note
                job.original_path = str(orig_path)
                job.improved_path = str(imp_path)
                job.progress_pct = 100.0
                job.status = "completed"
                job.stage_message = "Completed!"
                logger.info("Video job %s completed (%d frames in %.2fs).", job.job_id, processed, elapsed)
        except Exception as exc:
            logger.error("Video job %s failed cleanly: %s", job.job_id, exc)
            orig_path.unlink(missing_ok=True)
            raw_imp_path.unlink(missing_ok=True)
            imp_path.unlink(missing_ok=True)
            job.status = "failed"
            job.error = str(exc)
            job.stage_message = "Video processing failed."
        finally:
            if cap is not None:
                cap.release()
            if orig_writer is not None:
                orig_writer.release()
            if imp_writer is not None:
                imp_writer.release()
            temp_upload_path.unlink(missing_ok=True)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def cancel_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            if job.status in ("queued", "processing"):
                job.cancel_event.set()
            return job.to_dict()

    def list_saved_results(self) -> List[Dict[str, Any]]:
        """Return actual saved enhancement records on disk without exposing raw server paths."""
        if not self.output_dir.is_dir():
            return []
        out: List[Dict[str, Any]] = []
        for meta_file in sorted(self.output_dir.glob("*.meta.json"), reverse=True):
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                orig = Path(str(data.get("original_path", "")))
                imp = Path(str(data.get("improved_path", "")))
                if not orig.is_file() or not imp.is_file():
                    continue
                rid = str(data.get("id", ""))
                out.append(
                    {
                        "id": rid,
                        "filename": data.get("filename", "video.mp4"),
                        "created_at": data.get("created_at", ""),
                        "width": data.get("width"),
                        "height": data.get("height"),
                        "fps": data.get("fps"),
                        "frame_count": data.get("frame_count"),
                        "duration_sec": data.get("duration_sec"),
                        "processing_seconds": data.get("processing_seconds"),
                        "actual_processing_fps": data.get("actual_processing_fps"),
                        "avg_frame_delay_ms": data.get("avg_frame_delay_ms"),
                        "output_size_bytes": data.get("output_size_bytes", imp.stat().st_size),
                        "audio_preserved": bool(data.get("audio_preserved", False)),
                    }
                )
            except Exception:
                continue
        return out

    def resolve_media_path(self, result_id: str, kind: str) -> Tuple[Path, str]:
        """Resolve validated original or improved MP4 path safely for download or playback."""
        safe_id = _safe_result_id(result_id)
        norm_kind = "improved" if kind in ("improved", "download") else "original"

        with self._lock:
            session_entry = self._session_paths.get(safe_id)
            if session_entry and norm_kind in session_entry and session_entry[norm_kind].is_file():
                p = session_entry[norm_kind]
                return p, f"{safe_id}_{norm_kind}.mp4"

        meta_path = self.output_dir / f"{safe_id}.meta.json"
        if meta_path.is_file():
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            key = "improved_path" if norm_kind == "improved" else "original_path"
            p = Path(str(data.get(key, "")))
            if p.is_file():
                base_name = _safe_stem(str(data.get("filename", safe_id)))
                return p, f"{base_name}_{norm_kind}.mp4"

        raise FileNotFoundError(f"Video result '{safe_id}' ({norm_kind}) was not found.")

    def read_synced_frame_jpeg(self, result_id: str, frame_idx: int, kind: str = "improved") -> bytes:
        """Read a single JPEG frame from saved original or improved video for reliable browser preview."""
        media_path, _ = self.resolve_media_path(result_id, kind)
        cap = cv2.VideoCapture(str(media_path))
        try:
            if not cap.isOpened():
                raise RuntimeError("Unable to open video file for frame preview.")
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise IndexError("Requested frame index is out of range.")
            return frame_to_jpeg_bytes(bgr, quality=88)
        finally:
            cap.release()
