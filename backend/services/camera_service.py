"""Camera ingestion foundation for Android smartphone MJPEG streams over local Wi-Fi."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from backend.config import AppSettings, get_settings
from utils.logger import get_backend_logger
from utils.performance import BoundedFrameQueue

logger = get_backend_logger()


class CameraService:
    """Manages Android camera MJPEG source configuration and bounded frame buffering."""

    def __init__(self, settings: Optional[AppSettings] = None) -> None:
        self.settings = settings or get_settings()
        self.source_url: Optional[str] = None
        self.connected: bool = False
        self.frame_queue: BoundedFrameQueue[np.ndarray] = BoundedFrameQueue(
            maxsize=self.settings.processing.max_frame_queue,
            drop_stale=self.settings.processing.drop_stale_frames,
        )

    def push_frame(self, frame: np.ndarray) -> bool:
        """Push an incoming camera frame into the bounded queue."""
        return self.frame_queue.push(frame)

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Pop the freshest frame and drop stale queued frames."""
        return self.frame_queue.pop_latest()

    def get_status(self) -> Dict[str, Any]:
        return {
            "camera_status": "CONNECTED" if self.connected else "NOT_CONNECTED",
            "connected": self.connected,
            "source": self.source_url,
            "capture_resolution": {
                "width": self.settings.camera.capture_width,
                "height": self.settings.camera.capture_height,
            },
            "target_fps": self.settings.camera.target_fps,
            "queue_size": len(self.frame_queue),
            "max_frame_queue": self.frame_queue.maxsize,
            "dropped_frames": self.frame_queue.dropped_count,
            "message": (
                f"Streaming from {self.source_url}"
                if self.connected and self.source_url
                else "No Android camera connected. Configure local Wi-Fi MJPEG stream in a later phase."
            ),
        }
