"""LAN mode token authentication guard for camera-control and frame-ingestion routes."""

from __future__ import annotations

import hmac
from typing import Optional

from fastapi import Header, HTTPException, Request

from backend.config import get_lan_security_config


def require_lan_token(
    request: Request,
    x_api_token: Optional[str] = Header(default=None, alias="X-API-Token"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce SMOKE_API_TOKEN when LAN mode is enabled; allow localhost mode without token."""
    lan_cfg = get_lan_security_config(request.app.state.settings)
    if not lan_cfg["lan_mode"]:
        return

    expected = lan_cfg["api_token"]
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="LAN mode is enabled, but SMOKE_API_TOKEN is not configured in .env.",
        )

    provided = (x_api_token or "").strip()
    if not provided and authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            provided = parts[1].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid X-API-Token or Bearer token required in LAN mode.",
        )
