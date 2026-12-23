"""FastAPI application lifespan management (single model load & clean worker shutdown)."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.config import get_lan_security_config, get_settings
from backend.services.camera_service import CameraService
from backend.services.model_service import ModelService
from backend.services.performance_monitor import PerformanceMonitor
from backend.services.smoke_enhancement_service import SmokeEnhancementService
from backend.services.storage_service import SupabaseStorageService
from backend.services.stream_manager import StreamManager
from backend.services.unified_ai_pipeline import UnifiedAIPipeline
from backend.services.video_job_service import VideoJobService
from backend.services.video_service import VideoService
from utils.logger import get_backend_logger

logger = get_backend_logger()


def _install_client_disconnect_handler(loop: asyncio.AbstractEventLoop) -> None:
    """Downgrade expected Windows client socket disconnects (WinError 10054) without hiding real errors."""
    previous_handler = loop.get_exception_handler()

    def _handler(target_loop: asyncio.AbstractEventLoop, context: dict) -> None:
        exc = context.get("exception")
        msg = str(context.get("message", ""))
        if isinstance(exc, (ConnectionResetError, BrokenPipeError)) and (
            "10054" in str(exc) or "connection_lost" in msg.lower() or "ProactorBasePipeTransport" in repr(context)
        ):
            logger.debug("Client socket disconnected gracefully: %s", exc)
            return
        if previous_handler is not None:
            previous_handler(target_loop, context)
        else:
            target_loop.default_exception_handler(context)

    loop.set_exception_handler(_handler)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load SmokeNet-Lite weights once on startup and stop background workers cleanly on shutdown."""
    _install_client_disconnect_handler(asyncio.get_running_loop())
    settings = get_settings()
    lan_cfg = get_lan_security_config(settings)

    t0 = time.perf_counter()
    storage_service = SupabaseStorageService()
    model_service = ModelService(settings=settings)

    app.state.models_loading = False
    app.state.backend_error = None
    app.state.startup_duration_ms = None

    async_load = os.environ.get("SMOKE_ASYNC_MODEL_LOAD", "").strip().lower() in ("1", "true", "yes")
    if async_load:
        app.state.models_loading = True

        def _bg_load() -> None:
            try:
                model_service.load_model()
            except Exception as exc:
                app.state.backend_error = str(exc)
                logger.error("Background model startup failed: %s", exc, exc_info=True)
            finally:
                app.state.models_loading = False
                app.state.startup_duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        threading.Thread(target=_bg_load, name="smoke-startup-loader", daemon=True).start()
    else:
        model_service.load_model()  # Loads best_model.pth once; never loads training datasets or optimizer state
        app.state.startup_duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    monitor = PerformanceMonitor(window_size=30)
    stream_manager = StreamManager(model_service=model_service, monitor=monitor, settings=settings)
    smoke_service = SmokeEnhancementService(processor=stream_manager.processor)
    unified_pipeline = UnifiedAIPipeline(smoke_service=smoke_service)
    unified_pipeline.face_detector.ensure_loaded()
    stream_manager.ai_pipeline = unified_pipeline
    stream_manager.start_worker()

    camera_service = CameraService(settings=settings)
    video_service = VideoService(
        model_service=model_service,
        settings=settings,
        monitor=monitor,
        processor=stream_manager.processor,
    )
    video_job_service = VideoJobService(processor=stream_manager.processor)

    app.state.settings = settings
    app.state.storage_service = storage_service
    app.state.model_service = model_service
    app.state.monitor = monitor
    app.state.stream_manager = stream_manager
    app.state.camera_service = camera_service
    app.state.video_service = video_service
    app.state.video_job_service = video_job_service
    app.state.unified_pipeline = unified_pipeline

    lan_note = (
        f"lan_mode=True lan_ipv4={lan_cfg['lan_ipv4']} token_configured={lan_cfg['token_configured']}"
        if lan_cfg["lan_mode"]
        else "lan_mode=False (localhost)"
    )
    logger.info(
        "FastAPI backend started | device=%s | precision=%s | model_status=%s | %s",
        model_service.device,
        model_service.precision,
        model_service.get_status()["model_status"],
        lan_note,
    )
    try:
        yield
    finally:
        video_job_service.shutdown()
        stream_manager.shutdown()
        logger.info("FastAPI backend shut down cleanly.")
