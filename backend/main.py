"""FastAPI application entrypoint, lifespan management, CORS, and error handling."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.api import alerts as api_alerts
from backend.api import camera as api_camera
from backend.api import detection as api_detection
from backend.api import evaluation as api_evaluation
from backend.api import faces as api_faces
from backend.api import frames as api_frames
from backend.api import model as api_model
from backend.api import streams as api_streams
from backend.api import system as api_system
from backend.api import tracking as api_tracking
from backend.api import videos as api_videos
from backend.config import PROJECT_ROOT, get_settings
from backend.lifespan import lifespan
from backend.routes import camera, health, inference, system
from utils.logger import get_backend_logger, get_error_logger

logger = get_backend_logger()
error_logger = get_error_logger()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="AI-Based See Through Smoke System API",
        description=(
            "Live video inference, MJPEG streaming, system telemetry, and dataset/model readiness API "
            "for the AI-Based See Through Smoke System (Phases 1-6)."
        ),
        version="0.6.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.server.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "Authorization", "X-API-Token"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        logger.warning("Validation error on %s: %s", request.url.path, exc.errors())
        return JSONResponse(
            status_code=422,
            content={"detail": "Invalid request parameters.", "errors": exc.errors()},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        error_logger.error("Unhandled error on %s: %s", request.url.path, exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    # Phase 1-5 compatibility routers
    app.include_router(health.router)
    app.include_router(system.router)
    app.include_router(camera.router)
    app.include_router(inference.router)

    # Phase 6 & React migration additive routers
    app.include_router(api_system.router)
    app.include_router(api_model.router)
    app.include_router(api_camera.router)
    app.include_router(api_frames.router)
    app.include_router(api_streams.router)
    app.include_router(api_videos.router)
    app.include_router(api_evaluation.router)
    app.include_router(api_detection.router)
    app.include_router(api_tracking.router)
    app.include_router(api_faces.router)
    app.include_router(api_alerts.router)

    # Production Mode (Mode A): serve built React SPA from frontend/dist on the same origin
    dist_dir = (PROJECT_ROOT / "frontend" / "dist").resolve()
    index_html = dist_dir / "index.html"
    reserved_api_prefixes = {
        "api",
        "health",
        "system",
        "storage",
        "model",
        "camera",
        "inference",
        "assets",
        "docs",
        "redoc",
        "openapi.json",
    }

    if index_html.is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            clean = full_path.lstrip("/")
            first_segment = clean.split("/", 1)[0].lower() if clean else ""
            if first_segment in reserved_api_prefixes:
                return JSONResponse(status_code=404, content={"detail": "Not Found"})

            if clean:
                candidate = (dist_dir / clean).resolve()
                try:
                    candidate.relative_to(dist_dir)
                except ValueError:
                    return JSONResponse(status_code=404, content={"detail": "Not Found"})
                if candidate.is_file():
                    return FileResponse(str(candidate))

            return FileResponse(str(index_html))

    return app


app = create_app()
