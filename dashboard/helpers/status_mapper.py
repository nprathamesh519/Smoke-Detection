"""Maps internal technical status strings into calm, plain-English UI labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class FriendlyStatus:
    """User-facing status card descriptor."""

    label: str
    badge: str
    kind: str  # ok | info | warn | off
    detail: str


def map_server_status(backend_connected: bool, backend_url: str = "") -> FriendlyStatus:
    if backend_connected:
        return FriendlyStatus(
            label="AI Server Connected",
            badge="Connected",
            kind="ok",
            detail="Live AI services are online and ready.",
        )
    return FriendlyStatus(
        label="Standalone Mode",
        badge="Local Mode",
        kind="info",
        detail="Running directly on this laptop (start AI Server for live remote streaming).",
    )


def map_gpu_status(gpu: Dict[str, Any]) -> FriendlyStatus:
    cuda_ok = bool(gpu.get("cuda_available"))
    device_name = gpu.get("device_name")
    if cuda_ok:
        return FriendlyStatus(
            label="GPU Ready",
            badge="Fast Mode",
            kind="ok",
            detail=str(device_name or "Dedicated graphics processor ready"),
        )
    return FriendlyStatus(
        label="Standard Processor",
        badge="Standard",
        kind="info",
        detail="Using standard laptop processor (GPU unavailable).",
    )


def map_model_status(model: Dict[str, Any]) -> FriendlyStatus:
    raw = str(model.get("model_status", "NOT_TRAINED")).upper()
    loaded = bool(model.get("loaded"))
    exists = bool(model.get("checkpoint_exists"))
    enh_enabled = model.get("enhancement_enabled", True)

    if raw == "TRAINING":
        return FriendlyStatus(
            label="AI Model Updating",
            badge="Busy",
            kind="warn",
            detail="Model training is currently in progress.",
        )
    if loaded or (raw == "TRAINED" and exists):
        if enh_enabled is False:
            return FriendlyStatus(
                label="AI Enhancement Paused",
                badge="Paused",
                kind="info",
                detail="Original video is active; turn enhancement on anytime.",
            )
        return FriendlyStatus(
            label="AI Model Ready",
            badge="Ready",
            kind="ok",
            detail="SmokeNet-Lite trained weights loaded.",
        )
    if raw == "AVAILABLE_NOT_LOADED" or exists:
        return FriendlyStatus(
            label="AI Model Ready",
            badge="Standby",
            kind="ok",
            detail="Trained AI model is saved on this laptop.",
        )
    if raw == "MODEL_LOAD_ERROR":
        return FriendlyStatus(
            label="AI Model Needs Attention",
            badge="Check Model",
            kind="warn",
            detail="Saved AI model file could not be loaded.",
        )
    return FriendlyStatus(
        label="AI Model Not Set Up",
        badge="Setup Needed",
        kind="warn",
        detail="No trained AI model file was found on this laptop.",
    )


def map_storage_status(storage: Dict[str, Any]) -> FriendlyStatus:
    raw = str(storage.get("storage_status", "NOT_CONFIGURED")).upper()
    connected = bool(storage.get("supabase_connected"))
    if connected and raw == "READY":
        return FriendlyStatus(
            label="Optional (Connected)",
            badge="Optional Backup",
            kind="ok",
            detail="Optional cloud backup is enabled alongside local storage.",
        )
    return FriendlyStatus(
        label="Optional / Not configured",
        badge="Optional",
        kind="info",
        detail="Cloud backup is not configured. Your AI system can still work normally using local storage.",
    )


def map_local_storage_status(storage: Dict[str, Any], system: Dict[str, Any] | None = None) -> FriendlyStatus:
    local_store = storage.get("local_storage", {})
    disk = local_store.get("disk_usage") or (system or {}).get("ssd_storage") or {}
    free_gb = disk.get("free_gb")
    detail = f"{free_gb:.1f} GB free on laptop SSD" if free_gb is not None else "Laptop SSD primary storage active"
    return FriendlyStatus(
        label="Ready",
        badge="Local SSD",
        kind="ok",
        detail=detail,
    )


def map_training_datasets_status(storage: Dict[str, Any]) -> FriendlyStatus:
    local_store = storage.get("local_storage", {})
    file_count = int(local_store.get("dataset_file_count", 0) or 0)
    complete = bool(local_store.get("structure_complete"))
    if file_count > 0 or complete:
        return FriendlyStatus(
            label="Available",
            badge="Local SSD",
            kind="ok",
            detail="Stored locally on laptop SSD for fast access.",
        )
    return FriendlyStatus(
        label="Local Folder Ready",
        badge="Local SSD",
        kind="info",
        detail="Ready for local datasets on laptop SSD.",
    )


def map_camera_status(camera: Dict[str, Any]) -> FriendlyStatus:
    connected = bool(camera.get("connected"))
    if connected:
        return FriendlyStatus(
            label="Camera Streaming",
            badge="Live",
            kind="ok",
            detail="Receiving live video frames.",
        )
    return FriendlyStatus(
        label="No Camera Streaming",
        badge="Idle",
        kind="off",
        detail="Start your laptop camera when ready.",
    )


def fmt_friendly_metric(value: Any, suffix: str = "", idle_text: str = "Waiting for Video") -> str:
    if value is None or value == "":
        return idle_text
    return f"{value}{suffix}"
