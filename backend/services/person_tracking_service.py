"""Lightweight two-stage ByteTrack-style multi-object tracker for person counting."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Set

import numpy as np

from backend.services.person_detection_service import PersonDetection


def _compute_iou(box_a: List[int], box_b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0
    area_a = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
    area_b = float(max(1, (bx2 - bx1) * (by2 - by1)))
    return inter / (area_a + area_b - inter)


@dataclass
class _TrackState:
    track_id: int
    bbox: List[int]
    confidence: float
    missed_frames: int = 0
    hits: int = 1


class PersonTrackingService:
    """Maintains consistent person IDs and separates visible, unique, and event counts."""

    def __init__(
        self,
        high_conf_thresh: float = 0.45,
        iou_threshold: float = 0.25,
        max_age_frames: int = 15,
    ) -> None:
        self.high_conf_thresh = float(high_conf_thresh)
        self.iou_threshold = float(iou_threshold)
        self.max_age_frames = int(max_age_frames)

        self._lock = threading.Lock()
        self._next_id: int = 1
        self._tracks: Dict[int, _TrackState] = {}
        self._unique_ids: Set[int] = set()
        self._total_detection_events: int = 0
        self._current_visible_people: int = 0

    def reset(self) -> None:
        """Reset all tracking state cleanly when a new camera session begins."""
        with self._lock:
            self._next_id = 1
            self._tracks.clear()
            self._unique_ids.clear()
            self._total_detection_events = 0
            self._current_visible_people = 0

    def _greedy_match(
        self,
        track_ids: List[int],
        det_indices: List[int],
        detections: List[PersonDetection],
    ) -> tuple[List[tuple[int, int]], Set[int], Set[int]]:
        if not track_ids or not det_indices:
            return [], set(track_ids), set(det_indices)

        pairs: List[tuple[float, int, int]] = []
        for tid in track_ids:
            t_box = self._tracks[tid].bbox
            for di in det_indices:
                iou = _compute_iou(t_box, detections[di].bbox)
                if iou >= self.iou_threshold:
                    pairs.append((iou, tid, di))

        pairs.sort(key=lambda x: x[0], reverse=True)
        matched_tids: Set[int] = set()
        matched_dets: Set[int] = set()
        matches: List[tuple[int, int]] = []

        for _, tid, di in pairs:
            if tid in matched_tids or di in matched_dets:
                continue
            matched_tids.add(tid)
            matched_dets.add(di)
            matches.append((tid, di))

        unmatched_tids = set(track_ids) - matched_tids
        unmatched_dets = set(det_indices) - matched_dets
        return matches, unmatched_tids, unmatched_dets

    def update(self, detections: List[PersonDetection]) -> tuple[List[PersonDetection], Dict[str, Any]]:
        """Update tracker with current frame detections; returns tracked detections & counts."""
        with self._lock:
            self._total_detection_events += len(detections)

            high_indices = [
                i for i, d in enumerate(detections) if d.confidence >= self.high_conf_thresh
            ]
            low_indices = [
                i for i, d in enumerate(detections) if d.confidence < self.high_conf_thresh
            ]

            active_tids = list(self._tracks.keys())
            matches_high, unmatched_tids, unmatched_high = self._greedy_match(
                active_tids, high_indices, detections
            )
            matches_low, still_unmatched_tids, _ = self._greedy_match(
                list(unmatched_tids), low_indices, detections
            )

            tracked_out: List[PersonDetection] = []

            for tid, di in matches_high + matches_low:
                det = detections[di]
                st = self._tracks[tid]
                # Smooth jitter slightly while keeping responsive box tracking
                st.bbox = [
                    int(round(0.3 * ob + 0.7 * nb))
                    for ob, nb in zip(st.bbox, det.bbox)
                ]
                st.confidence = det.confidence
                st.missed_frames = 0
                st.hits += 1
                self._unique_ids.add(tid)
                tracked_out.append(
                    PersonDetection(
                        bbox=list(det.bbox),
                        confidence=det.confidence,
                        class_id=det.class_id,
                        label=det.label,
                        track_id=tid,
                    )
                )

            # New tracks only from unmatched high-confidence detections (avoids noisy ghost IDs)
            for di in sorted(unmatched_high):
                det = detections[di]
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _TrackState(
                    track_id=tid,
                    bbox=list(det.bbox),
                    confidence=det.confidence,
                )
                self._unique_ids.add(tid)
                tracked_out.append(
                    PersonDetection(
                        bbox=list(det.bbox),
                        confidence=det.confidence,
                        class_id=det.class_id,
                        label=det.label,
                        track_id=tid,
                    )
                )

            # Age unmatched tracks and prune expired ones
            for tid in list(still_unmatched_tids):
                st = self._tracks[tid]
                st.missed_frames += 1
                if st.missed_frames > self.max_age_frames:
                    del self._tracks[tid]

            self._current_visible_people = len(tracked_out)
            summary = self._build_summary_locked(tracked_out)
            return tracked_out, summary

    def _build_summary_locked(self, tracked_out: Optional[List[PersonDetection]] = None) -> Dict[str, Any]:
        active_ids = (
            [d.track_id for d in tracked_out if d.track_id is not None]
            if tracked_out is not None
            else [tid for tid, st in self._tracks.items() if st.missed_frames == 0]
        )
        return {
            "current_visible_people": self._current_visible_people,
            "unique_tracked_people": len(self._unique_ids),
            "total_detection_events": self._total_detection_events,
            "active_track_ids": active_ids,
        }

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            return self._build_summary_locked()
