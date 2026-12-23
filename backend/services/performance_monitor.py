"""Rolling live video inference and system memory performance telemetry."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Deque, Dict, Optional

import psutil


class PerformanceMonitor:
    """Tracks genuine rolling stage latencies, separated FPS metrics, drops, and memory."""

    def __init__(self, window_size: int = 30) -> None:
        self.window_size = max(2, int(window_size))
        self._lock = threading.Lock()

        self._capture_ms: Deque[float] = deque(maxlen=self.window_size)
        self._decode_ms: Deque[float] = deque(maxlen=self.window_size)
        self._preprocess_ms: Deque[float] = deque(maxlen=self.window_size)
        self._inference_ms: Deque[float] = deque(maxlen=self.window_size)
        self._postprocess_ms: Deque[float] = deque(maxlen=self.window_size)
        self._total_ms: Deque[float] = deque(maxlen=self.window_size)

        self._camera_ts: Deque[float] = deque(maxlen=self.window_size)
        self._inference_ts: Deque[float] = deque(maxlen=self.window_size)
        self._stream_ts: Deque[float] = deque(maxlen=self.window_size)

        self._frames_received = 0
        self._frames_processed = 0
        self._frames_dropped = 0
        self._consecutive_errors = 0

    @staticmethod
    def _rolling_mean(values: Deque[float]) -> Optional[float]:
        if not values:
            return None
        return round(sum(values) / len(values), 3)

    @staticmethod
    def _rolling_fps(timestamps: Deque[float]) -> Optional[float]:
        if len(timestamps) < 2:
            return None
        span = timestamps[-1] - timestamps[0]
        if span <= 0:
            return None
        return round((len(timestamps) - 1) / span, 2)

    def record_received(self, capture_ms: Optional[float] = None) -> None:
        now = time.perf_counter()
        with self._lock:
            self._frames_received += 1
            self._camera_ts.append(now)
            if capture_ms is not None:
                self._capture_ms.append(float(capture_ms))

    def record_dropped(self, count: int = 1) -> None:
        if count <= 0:
            return
        with self._lock:
            self._frames_dropped += int(count)

    def record_processed(
        self,
        *,
        decode_ms: Optional[float] = None,
        preprocess_ms: Optional[float] = None,
        inference_ms: Optional[float] = None,
        postprocess_ms: Optional[float] = None,
        total_latency_ms: Optional[float] = None,
        enhancement_applied: bool = False,
        stream_delivered: bool = True,
    ) -> None:
        now = time.perf_counter()
        with self._lock:
            self._frames_processed += 1
            self._consecutive_errors = 0
            if decode_ms is not None:
                self._decode_ms.append(float(decode_ms))
            if preprocess_ms is not None:
                self._preprocess_ms.append(float(preprocess_ms))
            if inference_ms is not None:
                self._inference_ms.append(float(inference_ms))
            if postprocess_ms is not None:
                self._postprocess_ms.append(float(postprocess_ms))
            if total_latency_ms is not None:
                self._total_ms.append(float(total_latency_ms))
            if enhancement_applied:
                self._inference_ts.append(now)
            if stream_delivered:
                self._stream_ts.append(now)

    def record_error(self) -> None:
        with self._lock:
            self._consecutive_errors += 1

    def reset(self) -> None:
        with self._lock:
            self._capture_ms.clear()
            self._decode_ms.clear()
            self._preprocess_ms.clear()
            self._inference_ms.clear()
            self._postprocess_ms.clear()
            self._total_ms.clear()
            self._camera_ts.clear()
            self._inference_ts.clear()
            self._stream_ts.clear()
            self._frames_received = 0
            self._frames_processed = 0
            self._frames_dropped = 0
            self._consecutive_errors = 0

    @staticmethod
    def _memory_snapshot() -> Dict[str, Optional[float]]:
        mem = psutil.virtual_memory()
        rss_mb = round(psutil.Process().memory_info().rss / (1024 ** 2), 2)
        gpu_alloc: Optional[float] = None
        gpu_res: Optional[float] = None
        gpu_peak: Optional[float] = None
        gpu_free: Optional[float] = None
        try:
            import torch  # noqa: WPS433

            if torch.cuda.is_available():
                gpu_alloc = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2)
                gpu_res = round(torch.cuda.memory_reserved(0) / (1024 ** 2), 2)
                gpu_peak = round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2)
                free_bytes, _ = torch.cuda.mem_get_info(0)
                gpu_free = round(free_bytes / (1024 ** 2), 2)
        except Exception:
            pass
        return {
            "gpu_allocated_mb": gpu_alloc,
            "gpu_reserved_mb": gpu_res,
            "gpu_peak_mb": gpu_peak,
            "gpu_free_mb": gpu_free,
            "cpu_ram_rss_mb": rss_mb,
            "system_ram_used_pct": round(float(mem.percent), 1),
        }

    def snapshot(self, queue_dropped_override: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            dropped = self._frames_dropped
            if queue_dropped_override is not None:
                dropped = max(dropped, int(queue_dropped_override))
            data: Dict[str, Any] = {
                "window_size": self.window_size,
                "capture_ms": self._rolling_mean(self._capture_ms),
                "decode_ms": self._rolling_mean(self._decode_ms),
                "preprocess_ms": self._rolling_mean(self._preprocess_ms),
                "inference_ms": self._rolling_mean(self._inference_ms),
                "postprocess_ms": self._rolling_mean(self._postprocess_ms),
                "total_latency_ms": self._rolling_mean(self._total_ms),
                "camera_fps": self._rolling_fps(self._camera_ts),
                "inference_fps": self._rolling_fps(self._inference_ts),
                "output_stream_fps": self._rolling_fps(self._stream_ts),
                "frames_received": self._frames_received,
                "frames_processed": self._frames_processed,
                "frames_dropped": dropped,
                "consecutive_errors": self._consecutive_errors,
            }
        data.update(self._memory_snapshot())
        return data
