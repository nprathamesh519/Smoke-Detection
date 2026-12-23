"""Bounded frame queue and genuine performance metric tracking."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Deque, Dict, Generic, Optional, TypeVar

T = TypeVar("T")


class BoundedFrameQueue(Generic[T]):
    """Thread-safe bounded frame queue that drops stale frames when full."""

    def __init__(self, maxsize: int = 2, drop_stale: bool = True) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self.drop_stale = drop_stale
        self._queue: Deque[T] = deque()
        self._lock = threading.Lock()
        self._dropped_count = 0

    def push(self, item: T) -> bool:
        """Push a new frame. Returns False if rejected, True if enqueued (dropping oldest if full)."""
        with self._lock:
            if len(self._queue) >= self.maxsize:
                if not self.drop_stale:
                    return False
                self._queue.popleft()
                self._dropped_count += 1
            self._queue.append(item)
            return True

    def pop_latest(self) -> Optional[T]:
        """Pop the newest frame and discard any older queued frames to minimize latency."""
        with self._lock:
            if not self._queue:
                return None
            latest = self._queue.pop()
            dropped = len(self._queue)
            if dropped:
                self._dropped_count += dropped
                self._queue.clear()
            return latest

    def pop_oldest(self) -> Optional[T]:
        """Pop the oldest queued frame in FIFO order."""
        with self._lock:
            if not self._queue:
                return None
            return self._queue.popleft()

    def clear(self) -> None:
        with self._lock:
            self._queue.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped_count


class PerformanceTracker:
    """Tracks real frame processing latency and FPS; returns None when idle."""

    def __init__(self, window_size: int = 30) -> None:
        self._latencies_ms: Deque[float] = deque(maxlen=window_size)
        self._timestamps: Deque[float] = deque(maxlen=window_size)
        self._lock = threading.Lock()
        self._total_frames = 0

    def record_frame(self, latency_ms: float) -> None:
        now = time.perf_counter()
        with self._lock:
            self._latencies_ms.append(float(latency_ms))
            self._timestamps.append(now)
            self._total_frames += 1

    def reset(self) -> None:
        with self._lock:
            self._latencies_ms.clear()
            self._timestamps.clear()
            self._total_frames = 0

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            if not self._latencies_ms:
                return {
                    "fps": None,
                    "avg_latency_ms": None,
                    "total_frames": self._total_frames,
                }
            avg_latency = round(sum(self._latencies_ms) / len(self._latencies_ms), 2)
            fps: Optional[float] = None
            if len(self._timestamps) >= 2:
                span = self._timestamps[-1] - self._timestamps[0]
                if span > 0:
                    fps = round((len(self._timestamps) - 1) / span, 2)
            return {
                "fps": fps,
                "avg_latency_ms": avg_latency,
                "total_frames": self._total_frames,
            }
