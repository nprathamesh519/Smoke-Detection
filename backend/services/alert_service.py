"""Genuine detection-driven alert service with per-track deduplication and WebSocket broadcast."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Set

from backend.services.person_detection_service import PersonDetection


@dataclass
class AlertEvent:
    alert_id: str
    timestamp: str
    message: str
    visible_people_count: int
    max_confidence: float
    track_ids: List[int]
    severity: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "timestamp": self.timestamp,
            "message": self.message,
            "visible_people_count": self.visible_people_count,
            "max_confidence": round(float(self.max_confidence), 4),
            "track_ids": list(self.track_ids),
            "severity": self.severity,
        }


class AlertService:
    """Generates real-time alerts from genuine person detections without spamming continuous tracks."""

    def __init__(self, cooldown_seconds: float = 10.0, max_history: int = 100) -> None:
        self.enabled: bool = True
        self.cooldown_seconds = float(cooldown_seconds)
        self._lock = threading.Lock()
        self._history: Deque[AlertEvent] = deque(maxlen=max_history)
        self._last_alerted_tracks: Dict[int, float] = {}
        self._last_untracked_alert_ts: float = 0.0
        self._subscribers: Set[asyncio.Queue] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.enabled = bool(enabled)

    def reset_session(self) -> None:
        with self._lock:
            self._last_alerted_tracks.clear()
            self._last_untracked_alert_ts = 0.0

    def register_subscriber(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=32)
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            pass
        with self._lock:
            self._subscribers.add(q)
        return q

    def unregister_subscriber(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def _notify_subscribers(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
            loop = self._loop
        if not subs or loop is None or loop.is_closed():
            return
        for q in subs:
            try:
                loop.call_soon_threadsafe(self._try_put, q, payload)
            except Exception:
                pass

    @staticmethod
    def _try_put(q: asyncio.Queue, payload: Dict[str, Any]) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    def evaluate(
        self,
        detections: List[PersonDetection],
        visible_people_count: int,
    ) -> Optional[AlertEvent]:
        """Emit an alert only when at least one real person detection is newly seen or past cooldown."""
        if not self.enabled or not detections or visible_people_count <= 0:
            return None

        now = time.monotonic()
        with self._lock:
            if not self.enabled:
                return None

            # Prune stale track timestamps
            for tid in [k for k, ts in self._last_alerted_tracks.items() if now - ts > 120.0]:
                del self._last_alerted_tracks[tid]

            trigger_tracks: List[int] = []
            untracked_trigger = False
            for det in detections:
                if det.track_id is not None:
                    last_ts = self._last_alerted_tracks.get(det.track_id)
                    if last_ts is None or (now - last_ts) >= self.cooldown_seconds:
                        trigger_tracks.append(det.track_id)
                else:
                    if (now - self._last_untracked_alert_ts) >= self.cooldown_seconds:
                        untracked_trigger = True

            if not trigger_tracks and not untracked_trigger:
                return None

            for tid in trigger_tracks:
                self._last_alerted_tracks[tid] = now
            if untracked_trigger:
                self._last_untracked_alert_ts = now

            max_conf = max(d.confidence for d in detections)
            all_ids = [d.track_id for d in detections if d.track_id is not None]
            severity = "high" if visible_people_count >= 2 or max_conf >= 0.75 else "info"
            msg = (
                f"{visible_people_count} {'person' if visible_people_count == 1 else 'people'} detected "
                f"(max confidence {max_conf:.0%})"
            )
            event = AlertEvent(
                alert_id=uuid.uuid4().hex[:10],
                timestamp=datetime.now(timezone.utc).isoformat(),
                message=msg,
                visible_people_count=visible_people_count,
                max_confidence=max_conf,
                track_ids=all_ids,
                severity=severity,
            )
            self._history.appendleft(event)

        self._notify_subscribers(event.to_dict())
        return event

    def get_recent_alerts(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock:
            return [a.to_dict() for a in list(self._history)[: max(1, limit)]]

    def clear_alerts(self) -> None:
        with self._lock:
            self._history.clear()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "cooldown_seconds": self.cooldown_seconds,
                "total_alerts_stored": len(self._history),
            }
