"""Bounded-queue capture, single-worker inference orchestration, and MJPEG stream manager."""

from __future__ import annotations

import asyncio
import ipaddress
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, Optional
from urllib.parse import urlparse, urlunparse

import cv2
import numpy as np

from backend.config import PROJECT_ROOT, AppSettings, get_settings
from backend.services.frame_processor import (
    FrameProcessor,
    ProcessedFramePackage,
    build_status_slate_jpeg,
)
from backend.services.model_service import ModelService
from backend.services.performance_monitor import PerformanceMonitor
from utils.image_utils import frame_to_jpeg_bytes
from utils.logger import get_backend_logger
from utils.performance import BoundedFrameQueue

logger = get_backend_logger()


@dataclass
class QueuedFrameItem:
    """Bounded-queue item carrying a frame, optional capture/decode timing, and completion signal."""

    seq: int
    frame_bgr: np.ndarray
    decode_ms: Optional[float]
    capture_ms: Optional[float] = None
    orig_jpeg: Optional[bytes] = None
    done_event: threading.Event = field(default_factory=threading.Event)
    result: Optional[ProcessedFramePackage] = None
    dropped: bool = False
    error: Optional[str] = None


class StreamManager:
    """Coordinates camera/video capture, max-size-2 bounded queue, single worker, and MJPEG streams."""

    def __init__(
        self,
        model_service: ModelService,
        monitor: Optional[PerformanceMonitor] = None,
        settings: Optional[AppSettings] = None,
        ai_pipeline: Optional[Any] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_service = model_service
        self.monitor = monitor or PerformanceMonitor(window_size=30)
        self.processor = FrameProcessor(
            model_service=model_service,
            monitor=self.monitor,
            settings=self.settings,
        )
        self.ai_pipeline = ai_pipeline
        self.frame_queue: BoundedFrameQueue[QueuedFrameItem] = BoundedFrameQueue(
            maxsize=self.settings.processing.max_frame_queue,
            drop_stale=self.settings.processing.drop_stale_frames,
        )

        self._state_lock = threading.Lock()
        self._stream_cond = threading.Condition()
        self._worker_wakeup = threading.Event()
        self._shutdown_event = threading.Event()

        self._worker_thread: Optional[threading.Thread] = None
        self._capture_thread: Optional[threading.Thread] = None
        self._capture_stop = threading.Event()

        # Session state
        self._active: bool = False
        self._connected: bool = False
        self._source_type: Optional[str] = None
        self._source: Optional[str] = None
        self._loop: bool = True
        self._target_fps: int = int(self.settings.camera.target_fps)
        self._last_error: Optional[str] = None
        self._seq_counter: int = 0
        self._last_frame_width: Optional[int] = None
        self._last_frame_height: Optional[int] = None

        # Latest encoded frame cache (only holds single newest frame per stream mode)
        self._latest_pkg: Optional[ProcessedFramePackage] = None
        self._latest_original_jpeg: Optional[bytes] = None
        self._latest_original_seq: int = 0
        self._latest_processed_seq: int = 0
        self._active_subscribers: int = 0

    def start_worker(self) -> None:
        """Start the single background inference worker thread once."""
        with self._state_lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._shutdown_event.clear()
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="smoke-inference-worker",
                daemon=True,
            )
            self._worker_thread.start()
            logger.info("Started single inference worker thread (max_frame_queue=%d).", self.frame_queue.maxsize)

    def shutdown(self) -> None:
        """Stop capture session and worker thread cleanly without leaving dangling GPU tensors."""
        self.stop_camera()
        self._shutdown_event.set()
        self._worker_wakeup.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        self.frame_queue.clear()
        with self._stream_cond:
            self._stream_cond.notify_all()
        logger.info("StreamManager shut down cleanly.")

    def _next_seq(self) -> int:
        with self._state_lock:
            self._seq_counter += 1
            return self._seq_counter

    def _enqueue_item(self, item: QueuedFrameItem) -> None:
        """Push into bounded queue (maxsize=2), waking any evicted older waiter cleanly."""
        with self.frame_queue._lock:  # synchronized drop+wakeup under same lock
            if len(self.frame_queue._queue) >= self.frame_queue.maxsize:
                if self.frame_queue.drop_stale:
                    stale = self.frame_queue._queue.popleft()
                    self.frame_queue._dropped_count += 1
                    self.monitor.record_dropped(1)
                    stale.dropped = True
                    stale.done_event.set()
                    del stale.frame_bgr
                else:
                    self.frame_queue._dropped_count += 1
                    self.monitor.record_dropped(1)
                    item.dropped = True
                    item.done_event.set()
                    return
            self.frame_queue._queue.append(item)
        self._worker_wakeup.set()

    def _pop_latest_item(self) -> Optional[QueuedFrameItem]:
        """Pop the freshest queued frame and mark any skipped older items dropped cleanly."""
        with self.frame_queue._lock:
            if not self.frame_queue._queue:
                return None
            latest = self.frame_queue._queue.pop()
            stale_count = len(self.frame_queue._queue)
            if stale_count > 0:
                self.frame_queue._dropped_count += stale_count
                self.monitor.record_dropped(stale_count)
                while self.frame_queue._queue:
                    stale = self.frame_queue._queue.popleft()
                    stale.dropped = True
                    stale.done_event.set()
                    del stale.frame_bgr
            return latest

    def _worker_loop(self) -> None:
        """Single inference worker processing freshest queued frame."""
        while not self._shutdown_event.is_set():
            item = self._pop_latest_item()
            if item is None:
                self._worker_wakeup.wait(timeout=0.1)
                self._worker_wakeup.clear()
                continue
            try:
                quality = int(self.settings.processing.jpeg_quality)
                pkg = self.processor.process_bgr(
                    item.frame_bgr,
                    decode_ms=item.decode_ms,
                    frame_seq=item.seq,
                    encode_outputs=False,
                )
                pkg.original_jpeg = (
                    item.orig_jpeg
                    if item.orig_jpeg is not None
                    else frame_to_jpeg_bytes(pkg.original_bgr, quality=quality)
                )
                if self.ai_pipeline is not None:
                    ai_res = self.ai_pipeline.analyze_frame(
                        original_bgr=pkg.original_bgr,
                        enhanced_bgr=pkg.enhanced_bgr,
                        frame_seq=pkg.frame_seq,
                        smoke_ms=pkg.inference_ms,
                    )
                    analysis = ai_res["analysis"]
                    if analysis.get("person_detections") or analysis.get("face_detections"):
                        pkg.enhanced_bgr = ai_res["annotated_bgr"]
                        pkg.compare_bgr = None
                        pkg.compare_jpeg = b""
                if pkg.enhanced_bgr is not None and pkg.status_indicator not in ("MODEL NOT READY", "ENHANCEMENT DISABLED", "GPU ERROR"):
                    pkg.enhanced_jpeg = frame_to_jpeg_bytes(pkg.enhanced_bgr, quality=quality)
                item.result = pkg
                with self._stream_cond:
                    self._latest_pkg = pkg
                    self._latest_original_jpeg = pkg.original_jpeg
                    self._latest_original_seq = pkg.frame_seq
                    self._latest_processed_seq = pkg.frame_seq
                    self._stream_cond.notify_all()
            except Exception as exc:
                self.monitor.record_error()
                item.error = str(exc)
                with self._state_lock:
                    self._last_error = str(exc)
                logger.error("Inference worker failed safely on seq=%d: %s", item.seq, exc)
            finally:
                del item.frame_bgr
                item.done_event.set()

    def submit_bgr_frame(
        self,
        frame_bgr: np.ndarray,
        decode_ms: Optional[float] = None,
        capture_ms: Optional[float] = None,
        wait_for_result: bool = False,
        timeout: float = 5.0,
    ) -> QueuedFrameItem:
        """Validate frame, update original stream immediately, and queue for CNN worker."""
        self.start_worker()
        validated = self.processor.validate_frame(frame_bgr)
        seq = self._next_seq()
        self.monitor.record_received(capture_ms=capture_ms)

        # Ensure original stream stays immediately responsive even if CNN lags or fails
        orig_jpeg = frame_to_jpeg_bytes(validated, quality=self.settings.processing.jpeg_quality)
        with self._stream_cond:
            self._latest_original_jpeg = orig_jpeg
            self._latest_original_seq = seq
            self._stream_cond.notify_all()

        item = QueuedFrameItem(
            seq=seq,
            frame_bgr=validated,
            decode_ms=decode_ms,
            capture_ms=capture_ms,
            orig_jpeg=orig_jpeg,
        )
        self._enqueue_item(item)
        if wait_for_result:
            item.done_event.wait(timeout=timeout)
        return item

    def ingest_frame_bytes(
        self,
        raw_bytes: bytes,
        wait_for_result: bool = True,
    ) -> QueuedFrameItem:
        """Decode compressed bytes (e.g. from POST /api/frames) and enqueue for processing."""
        with self._state_lock:
            if not self._active:
                self._active = True
                self._connected = True
                self._source_type = self._source_type or "push"
                self._source = self._source or "api/frames"
                self._last_error = None
        frame_bgr, decode_ms = self.processor.decode_frame_bytes(raw_bytes)
        return self.submit_bgr_frame(
            frame_bgr,
            decode_ms=decode_ms,
            wait_for_result=wait_for_result,
        )

    def _validate_ip_webcam_url(self, raw_url: Optional[str]) -> tuple[str, str]:
        """Validate local/private Wi-Fi stream URL (blocks public/link-local SSRF) and mask credentials."""
        url = (raw_url or "").strip()
        if not url:
            raise ValueError("Please enter your phone's IP Webcam stream URL (e.g. http://192.168.1.5:8080/video).")
        parsed = urlparse(url)
        if parsed.scheme.lower() not in ("http", "https", "rtsp"):
            raise ValueError("Stream URL must start with http://, https://, or rtsp://.")
        host = (parsed.hostname or "").strip().lower()
        if not host:
            raise ValueError("Stream URL is missing a valid IP address or hostname.")

        is_local_allowed = host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local")
        if not is_local_allowed:
            try:
                ip_obj = ipaddress.ip_address(host)
                # Allow RFC1918 private LAN & loopback; reject link-local cloud metadata (169.254.x.x) & public IPs
                is_local_allowed = (ip_obj.is_private or ip_obj.is_loopback) and not ip_obj.is_link_local
            except ValueError:
                is_local_allowed = False

        if not is_local_allowed:
            raise ValueError(
                "For security, only private Wi-Fi / local network camera URLs (e.g. 192.168.x.x or 10.x.x.x) are allowed."
            )

        # Mask any embedded username:password before storing/displaying
        if parsed.username or parsed.password:
            netloc = f"***:***@{parsed.hostname}"
            if parsed.port:
                netloc += f":{parsed.port}"
            masked = urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, ""))
        else:
            masked = url
        return url, masked

    def validate_ip_webcam_stream(self, raw_url: str) -> Dict[str, Any]:
        """Probe an Android IP Webcam URL and verify at least one decodable frame arrives."""
        url, masked = self._validate_ip_webcam_url(raw_url)
        cap = cv2.VideoCapture(url)
        try:
            if cap is None or not cap.isOpened():
                return {
                    "valid": False,
                    "source_url_masked": masked,
                    "width": None,
                    "height": None,
                    "message": "Could not connect to the phone camera URL. Check that IP Webcam is running and both devices are on the same Wi-Fi.",
                }
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                return {
                    "valid": False,
                    "source_url_masked": masked,
                    "width": None,
                    "height": None,
                    "message": "Connected to URL, but no valid video frame was received. Try appending /video or /videofeed.",
                }
            h, w = frame.shape[:2]
            return {
                "valid": True,
                "source_url_masked": masked,
                "width": int(w),
                "height": int(h),
                "message": f"Phone camera stream verified ({w}x{h}). Ready to start AI processing.",
            }
        finally:
            if cap is not None:
                cap.release()

    def _resolve_video_path(self, source: str) -> Path:
        raw = Path(source)
        resolved = raw.resolve() if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Video file does not exist: {source}")
        return resolved

    def start_camera(
        self,
        source_type: str = "video_file",
        source: Optional[str] = None,
        loop: bool = True,
        target_fps: Optional[int] = None,
        mock_generator: Optional[Callable[[], Optional[np.ndarray]]] = None,
    ) -> Dict[str, Any]:
        """Start capture session for webcam, local video file, push API, or mocked test source."""
        self.stop_camera()
        if self.ai_pipeline is not None:
            self.ai_pipeline.reset_session()
        self.start_worker()
        fps_cap = int(target_fps or self.settings.camera.target_fps)

        if source_type == "push":
            with self._state_lock:
                self._active = True
                self._connected = True
                self._source_type = "push"
                self._source = source or "api/frames"
                self._loop = False
                self._target_fps = fps_cap
                self._last_error = None
            return self.get_camera_status()

        if source_type == "mock":
            if mock_generator is None:
                mock_generator = lambda: np.full((360, 640, 3), 120, dtype=np.uint8)  # noqa: E731
            with self._state_lock:
                self._active = True
                self._connected = True
                self._source_type = "mock"
                self._source = source or "mock_camera"
                self._loop = loop
                self._target_fps = fps_cap
                self._last_error = None
                self._capture_stop.clear()
            self._capture_thread = threading.Thread(
                target=self._mock_capture_loop,
                args=(mock_generator, fps_cap),
                name="smoke-mock-capture",
                daemon=True,
            )
            self._capture_thread.start()
            return self.get_camera_status()

        if source_type == "ip_webcam":
            raw_url, masked_url = self._validate_ip_webcam_url(source)
            cap = cv2.VideoCapture(raw_url)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                err = f"Could not open Android IP Webcam stream at {masked_url}."
                with self._state_lock:
                    self._active = False
                    self._connected = False
                    self._source_type = "ip_webcam"
                    self._source = masked_url
                    self._last_error = err
                raise RuntimeError(err)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, first_frame = cap.read()
            if not ok or first_frame is None or first_frame.size == 0:
                cap.release()
                err = f"Connected to {masked_url}, but failed to decode an initial video frame."
                with self._state_lock:
                    self._active = False
                    self._connected = False
                    self._source_type = "ip_webcam"
                    self._source = masked_url
                    self._last_error = err
                raise RuntimeError(err)

            fh, fw = first_frame.shape[:2]
            with self._state_lock:
                self._active = True
                self._connected = True
                self._source_type = "ip_webcam"
                self._source = masked_url
                self._loop = False
                self._target_fps = fps_cap
                self._last_error = None
                self._last_frame_width = int(fw)
                self._last_frame_height = int(fh)
                self._capture_stop.clear()

            try:
                self.submit_bgr_frame(first_frame, capture_ms=0.0, wait_for_result=False)
            except Exception as exc:
                logger.warning("Initial IP Webcam frame dropped: %s", exc)

            self._capture_thread = threading.Thread(
                target=self._ip_webcam_capture_loop,
                args=(cap, raw_url, masked_url, fps_cap),
                name="smoke-ip-webcam",
                daemon=True,
            )
            self._capture_thread.start()
            return self.get_camera_status()

        cap = None
        resolved_label = source
        if source_type == "webcam":
            cam_idx = 0 if source is None else int(source)
            resolved_label = f"webcam:{cam_idx}"
            cap = cv2.VideoCapture(cam_idx)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.camera.capture_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.camera.capture_height)
        elif source_type == "video_file":
            if not source:
                raise ValueError("source path is required when source_type='video_file'.")
            video_path = self._resolve_video_path(source)
            resolved_label = str(video_path)
            cap = cv2.VideoCapture(str(video_path))
        else:
            raise ValueError(f"Unsupported source_type '{source_type}'.")

        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            err = f"Unable to open {source_type} source ({resolved_label})."
            with self._state_lock:
                self._active = False
                self._connected = False
                self._source_type = source_type
                self._source = resolved_label
                self._last_error = err
            raise RuntimeError(err)

        with self._state_lock:
            self._active = True
            self._connected = True
            self._source_type = source_type
            self._source = resolved_label
            self._loop = bool(loop)
            self._target_fps = fps_cap
            self._last_error = None
            self._capture_stop.clear()

        self._capture_thread = threading.Thread(
            target=self._cv_capture_loop,
            args=(cap, source_type, bool(loop), fps_cap),
            name="smoke-cv-capture",
            daemon=True,
        )
        self._capture_thread.start()
        return self.get_camera_status()

    def _mock_capture_loop(self, gen: Callable[[], Optional[np.ndarray]], fps_cap: int) -> None:
        interval = 1.0 / max(1, fps_cap)
        while not self._capture_stop.is_set() and not self._shutdown_event.is_set():
            t0 = time.perf_counter()
            frame = gen()
            if frame is None:
                break
            try:
                self.submit_bgr_frame(frame, capture_ms=0.0, wait_for_result=False)
            except Exception as exc:
                logger.warning("Mock capture dropped frame: %s", exc)
            elapsed = time.perf_counter() - t0
            sleep_s = interval - elapsed
            if sleep_s > 0:
                self._capture_stop.wait(timeout=sleep_s)
        with self._state_lock:
            self._connected = False
            self._active = False

    def _ip_webcam_capture_loop(
        self,
        cap: cv2.VideoCapture,
        raw_url: str,
        masked_url: str,
        fps_cap: int,
    ) -> None:
        """Capture frames from Android IP Webcam with graceful Wi-Fi disconnect recovery."""
        interval = 1.0 / max(1.0, float(fps_cap))
        max_reconnects = 5
        reconnect_attempts = 0
        current_cap: Optional[cv2.VideoCapture] = cap

        try:
            while not self._capture_stop.is_set() and not self._shutdown_event.is_set():
                if current_cap is None or not current_cap.isOpened():
                    if reconnect_attempts >= max_reconnects:
                        with self._state_lock:
                            self._last_error = f"Lost connection to {masked_url} after {max_reconnects} reconnect attempts."
                        break
                    reconnect_attempts += 1
                    with self._state_lock:
                        self._connected = False
                        self._last_error = f"Phone stream disconnected. Reconnecting ({reconnect_attempts}/{max_reconnects})..."
                    self._capture_stop.wait(timeout=2.0)
                    if self._capture_stop.is_set() or self._shutdown_event.is_set():
                        break
                    new_cap = cv2.VideoCapture(raw_url)
                    if new_cap is not None and new_cap.isOpened():
                        new_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        current_cap = new_cap
                        reconnect_attempts = 0
                        with self._state_lock:
                            self._connected = True
                            self._last_error = None
                    else:
                        if new_cap is not None:
                            new_cap.release()
                    continue

                t0 = time.perf_counter()
                ok, frame = current_cap.read()
                cap_ms = (time.perf_counter() - t0) * 1000.0
                if not ok or frame is None or frame.size == 0:
                    current_cap.release()
                    current_cap = None
                    continue

                reconnect_attempts = 0
                fh, fw = frame.shape[:2]
                with self._state_lock:
                    self._connected = True
                    self._last_error = None
                    self._last_frame_width = int(fw)
                    self._last_frame_height = int(fh)

                try:
                    self.submit_bgr_frame(frame, capture_ms=cap_ms, wait_for_result=False)
                except Exception as exc:
                    with self._state_lock:
                        self._last_error = str(exc)
                    logger.warning("IP Webcam frame rejected: %s", exc)

                elapsed = time.perf_counter() - t0
                sleep_s = interval - elapsed
                if sleep_s > 0:
                    self._capture_stop.wait(timeout=sleep_s)
        finally:
            if current_cap is not None:
                current_cap.release()
            with self._state_lock:
                self._connected = False
                self._active = False
            with self._stream_cond:
                self._stream_cond.notify_all()

    def _cv_capture_loop(
        self,
        cap: cv2.VideoCapture,
        source_type: str,
        loop: bool,
        fps_cap: int,
    ) -> None:
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        effective_fps = min(fps_cap, src_fps) if src_fps and 1.0 <= src_fps <= 120.0 else float(fps_cap)
        interval = 1.0 / max(1.0, effective_fps)
        try:
            while not self._capture_stop.is_set() and not self._shutdown_event.is_set():
                t0 = time.perf_counter()
                ok, frame = cap.read()
                cap_ms = (time.perf_counter() - t0) * 1000.0
                if not ok or frame is None:
                    if source_type == "video_file" and loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok2, frame2 = cap.read()
                        if ok2 and frame2 is not None:
                            self.submit_bgr_frame(frame2, capture_ms=cap_ms, wait_for_result=False)
                            continue
                    logger.info("Capture source ended (%s).", source_type)
                    break
                try:
                    self.submit_bgr_frame(frame, capture_ms=cap_ms, wait_for_result=False)
                except Exception as exc:
                    with self._state_lock:
                        self._last_error = str(exc)
                    logger.warning("Capture frame rejected: %s", exc)
                elapsed = time.perf_counter() - t0
                sleep_s = interval - elapsed
                if sleep_s > 0:
                    self._capture_stop.wait(timeout=sleep_s)
        finally:
            cap.release()
            with self._state_lock:
                self._connected = False
                self._active = False
            with self._stream_cond:
                self._stream_cond.notify_all()

    def stop_camera(self) -> Dict[str, Any]:
        """Stop active camera/video capture loop cleanly."""
        self._capture_stop.set()
        th = self._capture_thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=3.0)
        self._capture_thread = None
        with self._state_lock:
            self._active = False
            self._connected = False
        self.frame_queue.clear()
        with self._stream_cond:
            self._stream_cond.notify_all()
        return self.get_camera_status()

    def compute_status_indicator(self) -> str:
        """Compute canonical Phase 6 UI indicator state."""
        model_stat = self.model_service.get_phase6_status()
        if model_stat["last_gpu_error"]:
            return "GPU ERROR"
        if not self._connected and self._latest_original_jpeg is None:
            return "CAMERA DISCONNECTED"
        if not model_stat["loaded"]:
            return "MODEL NOT READY"
        if not model_stat["enhancement_enabled"]:
            return "ENHANCEMENT DISABLED"
        if self._active or self._connected:
            return "PROCESSING"
        return "MODEL READY"

    def get_snapshot_jpeg(self, mode: str) -> tuple[bytes, int, str]:
        """Return newest available JPEG bytes for 'original', 'enhanced', or 'compare'."""
        norm = mode.strip().lower()
        model_stat = self.model_service.get_phase6_status()

        with self._stream_cond:
            orig_jpeg = self._latest_original_jpeg
            orig_seq = self._latest_original_seq
            pkg = self._latest_pkg

        if norm == "original":
            if orig_jpeg is not None:
                return orig_jpeg, orig_seq, self.compute_status_indicator()
            slate = build_status_slate_jpeg("CAMERA DISCONNECTED", "Waiting for local video, webcam, or frame ingestion.")
            return slate, 0, "CAMERA DISCONNECTED"

        if norm == "enhanced":
            if pkg is not None and pkg.enhanced_jpeg and model_stat["enhancement_enabled"]:
                return pkg.enhanced_jpeg, pkg.frame_seq, pkg.status_indicator
            if model_stat["last_gpu_error"]:
                return build_status_slate_jpeg("GPU ERROR", str(model_stat["last_gpu_error"])[:64]), orig_seq, "GPU ERROR"
            if not model_stat["loaded"]:
                return build_status_slate_jpeg("MODEL NOT READY", "Load trained SmokeNet-Lite checkpoint to enable enhancement."), orig_seq, "MODEL NOT READY"
            if not model_stat["enhancement_enabled"]:
                return build_status_slate_jpeg("ENHANCEMENT DISABLED", "Enhancement switch is OFF; original stream remains active."), orig_seq, "ENHANCEMENT DISABLED"
            return build_status_slate_jpeg("CAMERA DISCONNECTED", "Waiting for incoming camera/video frames."), 0, "CAMERA DISCONNECTED"

        if norm == "compare":
            if pkg is not None:
                if not pkg.compare_jpeg:
                    if pkg.compare_bgr is not None:
                        pkg.compare_jpeg = frame_to_jpeg_bytes(
                            pkg.compare_bgr,
                            quality=int(self.settings.processing.jpeg_quality),
                        )
                    elif pkg.enhanced_bgr is not None:
                        if pkg.original_bgr.shape[:2] == pkg.enhanced_bgr.shape[:2]:
                            pkg.compare_bgr = np.hstack([pkg.original_bgr, pkg.enhanced_bgr])
                        else:
                            resized_enh = cv2.resize(
                                pkg.enhanced_bgr,
                                (pkg.original_bgr.shape[1], pkg.original_bgr.shape[0]),
                            )
                            pkg.compare_bgr = np.hstack([pkg.original_bgr, resized_enh])
                        pkg.compare_jpeg = frame_to_jpeg_bytes(
                            pkg.compare_bgr,
                            quality=int(self.settings.processing.jpeg_quality),
                        )
                    else:
                        return pkg.original_jpeg, pkg.frame_seq, pkg.status_indicator
                return pkg.compare_jpeg, pkg.frame_seq, pkg.status_indicator
            if orig_jpeg is not None:
                return orig_jpeg, orig_seq, self.compute_status_indicator()
            return build_status_slate_jpeg("CAMERA DISCONNECTED", "Side-by-side comparison ready once video starts."), 0, "CAMERA DISCONNECTED"

        raise ValueError(f"Invalid stream mode '{mode}'. Choose original, enhanced, or compare.")

    def _wait_for_next_seq(self, last_seq: int, timeout: float = 0.5) -> None:
        with self._stream_cond:
            self._stream_cond.wait_for(
                lambda: self._latest_original_seq > last_seq or self._latest_processed_seq > last_seq or self._shutdown_event.is_set(),
                timeout=timeout,
            )

    async def iter_mjpeg(
        self,
        mode: str,
        request: Any = None,
        max_frames: Optional[int] = None,
    ) -> AsyncIterator[bytes]:
        """Yield valid multipart/x-mixed-replace MJPEG frames until disconnect or max_frames."""
        last_seq = -1
        sent = 0
        with self._state_lock:
            self._active_subscribers += 1
        try:
            while not self._shutdown_event.is_set():
                if request is not None and await request.is_disconnected():
                    break
                jpeg, seq, _ = self.get_snapshot_jpeg(mode)
                chunk = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    + jpeg
                    + b"\r\n"
                )
                yield chunk
                sent += 1
                last_seq = seq
                if max_frames is not None and sent >= max_frames:
                    break
                await asyncio.to_thread(self._wait_for_next_seq, last_seq, 0.35)
                if request is not None and await request.is_disconnected():
                    break
        except (asyncio.CancelledError, GeneratorExit, ConnectionResetError, BrokenPipeError):
            logger.debug("MJPEG stream client disconnected cleanly (%s).", mode)
        finally:
            with self._state_lock:
                self._active_subscribers = max(0, self._active_subscribers - 1)

    def get_camera_status(self) -> Dict[str, Any]:
        perf = self.monitor.snapshot(queue_dropped_override=self.frame_queue.dropped_count)
        with self._state_lock:
            active = self._active
            connected = self._connected
            src_type = self._source_type
            src = self._source
            loop = self._loop
            fps = self._target_fps
            err = self._last_error

        indicator = self.compute_status_indicator()
        return {
            "camera_status": "CONNECTED" if connected else "NOT_CONNECTED",
            "status_indicator": indicator,
            "connected": connected,
            "active": active,
            "source_type": src_type,
            "source": src,
            "loop": loop,
            "capture_resolution": {
                "width": self._last_frame_width or self.settings.camera.capture_width,
                "height": self._last_frame_height or self.settings.camera.capture_height,
            },
            "target_fps": fps,
            "queue_size": len(self.frame_queue),
            "max_frame_queue": self.frame_queue.maxsize,
            "dropped_frames": perf["frames_dropped"],
            "frames_received": perf["frames_received"],
            "frames_processed": perf["frames_processed"],
            "last_error": err,
            "message": (
                f"Active {src_type} stream from {src}"
                if connected and src
                else (err or "Camera disconnected. Start a local video, webcam, or push session.")
            ),
        }
