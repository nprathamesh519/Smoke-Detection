"""Real-time person detection alert REST and WebSocket endpoints."""

from __future__ import annotations

import asyncio
from typing import Any, Dict

from fastapi import APIRouter, Depends, Query, Request, WebSocket, WebSocketDisconnect

from backend.api.security import require_lan_token

router = APIRouter(prefix="/api/alerts", tags=["Real-Time Alerts"])


@router.get("", summary="List recent genuine person detection alerts")
def list_alerts(request: Request, limit: int = Query(default=25, ge=1, le=100)) -> Dict[str, Any]:
    alert_svc = request.app.state.unified_pipeline.alert_service
    alerts = alert_svc.get_recent_alerts(limit=limit)
    return {
        "enabled": alert_svc.enabled,
        "alerts": alerts,
        "count": len(alerts),
    }


@router.post(
    "/clear",
    dependencies=[Depends(require_lan_token)],
    summary="Clear stored alert history",
)
def clear_alerts(request: Request) -> Dict[str, Any]:
    request.app.state.unified_pipeline.alert_service.clear_alerts()
    return {"cleared": True}


@router.websocket("/ws")
async def alerts_websocket(websocket: WebSocket) -> None:
    """Push real-time detection alerts over WebSocket as they occur."""
    await websocket.accept()
    alert_svc = websocket.app.state.unified_pipeline.alert_service
    q = alert_svc.register_subscriber()
    try:
        await websocket.send_json(
            {
                "type": "status",
                "enabled": alert_svc.enabled,
                "recent": alert_svc.get_recent_alerts(limit=10),
            }
        )
        while True:
            try:
                event = await asyncio.wait_for(q.get(), timeout=20.0)
                await websocket.send_json({"type": "alert", "event": event})
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "heartbeat", "enabled": alert_svc.enabled})
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    finally:
        alert_svc.unregister_subscriber(q)
