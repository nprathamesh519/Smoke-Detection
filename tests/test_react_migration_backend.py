"""Tests for additive React migration FastAPI endpoints (video jobs, results, evaluation, CORS)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.main import create_app


def _make_sample_mp4_bytes(tmp_path: Path, frames: int = 4) -> bytes:
    path = tmp_path / "sample_upload.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((180, 320, 3), fill_value=(110, 130 + i * 5, 160), dtype=np.uint8)
        cv2.rectangle(frame, (40, 30), (140, 130), (40, 90, 180), -1)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def test_cors_allows_vite_localhost_and_evaluation_summary(monkeypatch) -> None:
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SMOKE_LAN_MODE", raising=False)
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        pre = client.options(
            "/health",
            headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
        )
        assert pre.status_code == 200
        assert pre.headers.get("access-control-allow-origin") == "http://localhost:5173"

        eval_resp = client.get("/api/evaluation/summary")
        assert eval_resp.status_code == 200
        data = eval_resp.json()
        assert "validation_summary" in data


def test_video_enhancement_job_lifecycle_results_and_single_image(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("backend.config.load_environment", lambda *a, **kw: None)
    monkeypatch.delenv("SMOKE_LAN_MODE", raising=False)
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as client:
        # Redirect job output directory to tmp_path so tests never pollute outputs/improved_videos/
        app.state.video_job_service.output_dir = tmp_path

        # Reject invalid extension
        bad = client.post(
            "/api/videos/enhance",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data={"quality_mode": "Standard", "save_output": "false"},
        )
        assert bad.status_code == 400

        # Valid MP4 upload -> genuine processing -> completed
        mp4_bytes = _make_sample_mp4_bytes(tmp_path, frames=4)
        start = client.post(
            "/api/videos/enhance",
            files={"file": ("smoke_clip.mp4", mp4_bytes, "video/mp4")},
            data={"quality_mode": "Standard", "save_output": "true"},
        )
        assert start.status_code == 200
        job_id = start.json()["job_id"]
        result_id = start.json()["result_id"]

        deadline = time.time() + 15.0
        final_job = None
        while time.time() < deadline:
            poll = client.get(f"/api/videos/jobs/{job_id}")
            assert poll.status_code == 200
            final_job = poll.json()
            if final_job["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.15)

        assert final_job is not None
        assert final_job["status"] == "completed"
        assert final_job["processed_frames"] == 4
        assert final_job["output_size_bytes"] > 0

        # Temp upload dir cleaned up
        uploads = list((tmp_path / "_uploads").glob("*")) if (tmp_path / "_uploads").is_dir() else []
        assert len(uploads) == 0

        # Results endpoint lists genuine saved item
        res_list = client.get("/api/results").json()
        assert res_list["count"] == 1
        assert res_list["results"][0]["id"] == result_id

        # Frame preview & MP4 download work cleanly
        fr = client.get(f"/api/videos/{result_id}/frame/1?kind=improved")
        assert fr.status_code == 200 and fr.headers["content-type"].startswith("image/jpeg")

        dl = client.get(f"/api/videos/{result_id}/media/download")
        assert dl.status_code == 200 and len(dl.content) > 0

        # Single image enhancement
        ok_jpg, jpg_buf = cv2.imencode(".jpg", np.full((120, 160, 3), 120, dtype=np.uint8))
        assert ok_jpg
        img_resp = client.post("/api/images/enhance", files={"file": ("test.jpg", jpg_buf.tobytes(), "image/jpeg")})
        assert img_resp.status_code == 200
        assert img_resp.json()["enhanced_data_url"].startswith("data:image/jpeg;base64,")

        # Single model load invariant
        assert client.get("/api/model/status").json()["load_count"] == 1
