"""Phase 6 tests for bounded queue drops, prerecorded video streaming, and MJPEG lifecycle."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.config import AppSettings
from backend.services.model_service import ModelService
from backend.services.stream_manager import StreamManager


def _create_sample_mp4(path: Path, frames: int = 8, width: int = 320, height: int = 180) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (width, height))
    assert writer.isOpened(), "Failed to open OpenCV VideoWriter for sample mp4"
    for i in range(frames):
        img = np.full((height, width, 3), fill_value=(20 + i * 15, 80, 140), dtype=np.uint8)
        writer.write(img)
    writer.release()


def test_bounded_queue_drops_stale_frames_and_caps_size(monkeypatch, tmp_path: Path) -> None:
    s = AppSettings()
    s.model.device = "cpu"
    s.processing.enable_gpu = False
    s.processing.max_frame_queue = 2
    s.processing.drop_stale_frames = True
    monkeypatch.setattr(ModelService, "_resolve_checkpoint_path", lambda self, _: tmp_path / "missing.pth")

    svc = ModelService(settings=s)
    mgr = StreamManager(model_service=svc, settings=s)
    # Pause worker loop before starting so queue saturation is deterministically observed
    frame = np.full((120, 160, 3), 100, dtype=np.uint8)
    for i in range(5):
        mgr._enqueue_item_test_seq = i
        mgr.monitor.record_received()
        from backend.services.stream_manager import QueuedFrameItem

        item = QueuedFrameItem(seq=i + 1, frame_bgr=frame.copy(), decode_ms=1.0)
        mgr._enqueue_item(item)

    assert len(mgr.frame_queue) == 2
    assert mgr.frame_queue.dropped_count == 3
    assert mgr.monitor.snapshot()["frames_dropped"] == 3


def test_original_stream_remains_available_when_model_missing_and_mjpeg_disconnect(monkeypatch, tmp_path: Path) -> None:
    s = AppSettings()
    s.model.device = "cpu"
    s.processing.enable_gpu = False
    monkeypatch.setattr(ModelService, "_resolve_checkpoint_path", lambda self, _: tmp_path / "missing.pth")

    svc = ModelService(settings=s)
    svc.load_model()
    mgr = StreamManager(model_service=svc, settings=s)
    mgr.start_worker()
    try:
        frame = np.full((180, 320, 3), 140, dtype=np.uint8)
        item = mgr.submit_bgr_frame(frame, wait_for_result=True)
        assert item.result is not None
        assert item.result.status_indicator == "MODEL NOT READY"

        orig_jpeg, _, _ = mgr.get_snapshot_jpeg("original")
        decoded = cv2.imdecode(np.frombuffer(orig_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape == (180, 320, 3)

        class FakeDisconnectRequest:
            def __init__(self) -> None:
                self.calls = 0

            async def is_disconnected(self) -> bool:
                self.calls += 1
                return self.calls > 2

        async def _consume() -> list[bytes]:
            req = FakeDisconnectRequest()
            chunks = []
            async for chunk in mgr.iter_mjpeg("original", request=req):
                chunks.append(chunk)
            return chunks

        chunks = asyncio.run(_consume())
        assert len(chunks) >= 1
        assert chunks[0].startswith(b"--frame\r\nContent-Type: image/jpeg\r\n")
        assert mgr._active_subscribers == 0
    finally:
        mgr.shutdown()


def test_prerecorded_video_and_unavailable_webcam_handling(monkeypatch, tmp_path: Path) -> None:
    s = AppSettings()
    s.model.device = "cpu"
    s.processing.enable_gpu = False
    monkeypatch.setattr(ModelService, "_resolve_checkpoint_path", lambda self, _: tmp_path / "missing.pth")

    video_path = tmp_path / "smoke_sample.mp4"
    _create_sample_mp4(video_path)

    svc = ModelService(settings=s)
    svc.load_model()
    mgr = StreamManager(model_service=svc, settings=s)
    try:
        stat = mgr.start_camera(source_type="video_file", source=str(video_path), loop=False, target_fps=30)
        assert stat["connected"] is True

        # Wait briefly for capture + worker to process at least one frame
        deadline = time.time() + 3.0
        while time.time() < deadline and mgr.monitor.snapshot()["frames_processed"] < 1:
            time.sleep(0.05)
        assert mgr.monitor.snapshot()["frames_processed"] >= 1

        stopped = mgr.stop_camera()
        assert stopped["connected"] is False
        assert stopped["active"] is False

        # Unavailable webcam should fail cleanly with RuntimeError
        class BrokenCap:
            def isOpened(self) -> bool:
                return False

            def release(self) -> None:
                pass

        monkeypatch.setattr("backend.services.stream_manager.cv2.VideoCapture", lambda *a, **kw: BrokenCap())
        with pytest.raises(RuntimeError):
            mgr.start_camera(source_type="webcam", source="99")
    finally:
        mgr.shutdown()
