"""Atomic runtime state, intelligent port selection, and lock management."""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from backend.config import PROJECT_ROOT

RUNTIME_DIR = PROJECT_ROOT / "runtime"
RUNTIME_FILE = RUNTIME_DIR / "smokevision_runtime.json"
LAUNCHER_LOCK_FILE = RUNTIME_DIR / "launcher.lock"
SERVICE_IDENTITY = "AI-Based See Through Smoke System"


def check_smokevision_health(host: str, port: int, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
    """Verify a port actually serves a healthy SmokeVision AI FastAPI instance."""
    try:
        resp = urllib.request.urlopen(f"http://{host}:{port}/health", timeout=timeout)
        if resp.status != 200:
            return None
        payload = json.loads(resp.read().decode("utf-8"))
        if payload.get("service") == SERVICE_IDENTITY:
            return payload
    except Exception:
        return None
    return None


def is_port_bindable(host: str, port: int) -> bool:
    """Return True if host:port can be bound cleanly right now."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def select_backend_port(
    preferred_start: int = 8000,
    preferred_end: int = 8020,
    host: str = "127.0.0.1",
) -> tuple[Optional[int], bool]:
    """Return (port, reuse_existing) preferring healthy existing SmokeVision, else first free port."""
    override = os.environ.get("SMOKE_BACKEND_PORT", "").strip()
    ports = [int(override)] if override.isdigit() else list(range(preferred_start, preferred_end + 1))

    # 1. Reuse existing healthy SmokeVision backend (never reuse unrelated apps)
    for p in ports:
        if check_smokevision_health(host, p, timeout=1.5) is not None:
            return p, True

    # 2. Pick first truly bindable free port
    for p in ports:
        if is_port_bindable(host, p):
            return p, False

    return None, False


def write_runtime_state(
    *,
    backend_host: str = "127.0.0.1",
    backend_port: int,
    frontend_port: int,
    mode: str,
    backend_ready: bool,
    backend_pid: Optional[int] = None,
    frontend_pid: Optional[int] = None,
) -> Path:
    """Atomically write runtime/smokevision_runtime.json."""
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "service": "SmokeVision AI",
        "backend_host": backend_host,
        "backend_port": int(backend_port),
        "frontend_port": int(frontend_port),
        "mode": mode,
        "backend_ready": bool(backend_ready),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if backend_pid is not None:
        payload["backend_pid"] = int(backend_pid)
    if frontend_pid is not None:
        payload["frontend_pid"] = int(frontend_pid)

    tmp_path = RUNTIME_DIR / f"smokevision_runtime.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(RUNTIME_FILE)
    return RUNTIME_FILE


def read_runtime_state() -> Optional[Dict[str, Any]]:
    if not RUNTIME_FILE.is_file():
        return None
    try:
        return json.loads(RUNTIME_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None
