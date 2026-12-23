"""Configuration loader for settings.yaml and environment variables."""

from __future__ import annotations

import os
import socket
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


class CameraConfig(BaseModel):
    capture_width: int = Field(default=1280, ge=64, le=3840)
    capture_height: int = Field(default=720, ge=64, le=2160)
    target_fps: int = Field(default=30, ge=1, le=120)


class ModelConfig(BaseModel):
    name: str = "SmokeNet-Lite"
    input_channels: int = Field(default=3, ge=1, le=16)
    output_channels: int = Field(default=3, ge=1, le=16)
    input_width: int = Field(default=256, ge=16, le=2048)
    input_height: int = Field(default=256, ge=16, le=2048)
    encoder_channels: List[int] = Field(default_factory=lambda: [32, 64, 128, 192])
    residual_blocks: int = Field(default=2, ge=1, le=16)
    attention_enabled: bool = True
    residual_output: bool = True
    use_depthwise_separable: bool = True
    device: str = "auto"
    precision: str = "fp32"
    checkpoint_path: str = "checkpoints/best_model.pth"
    min_free_vram_mb: float = Field(default=256.0, ge=0.0)


class ProcessingConfig(BaseModel):
    enable_gpu: bool = True
    enable_fp16: bool = False
    enhancement_enabled: bool = True
    max_frame_queue: int = Field(default=2, ge=1, le=30)
    drop_stale_frames: bool = True
    jpeg_quality: int = Field(default=85, ge=20, le=100)
    target_stream_fps: int = Field(default=30, ge=1, le=60)
    max_frame_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    max_input_width: int = Field(default=3840, ge=64, le=7680)
    max_input_height: int = Field(default=2160, ge=64, le=4320)


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    lan_mode: bool = False
    lan_host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:8501",
            "http://127.0.0.1:8501",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "https://localhost:5173",
            "https://127.0.0.1:5173",
        ]
    )


class DashboardConfig(BaseModel):
    port: int = Field(default=8501, ge=1, le=65535)
    backend_url: str = "http://127.0.0.1:8000"


class StorageConfig(BaseModel):
    provider: str = "local"
    supabase_backup_enabled: bool = True
    bucket: str = "smoke-datasets"
    local_dataset_dir: str = "dataset"


class PreprocessingConfig(BaseModel):
    target_width: int = Field(default=256, ge=32, le=2048)
    target_height: int = Field(default=256, ge=32, le=2048)
    output_format: str = "png"
    aspect_strategy: str = "letterbox"
    workers: int = Field(default=1, ge=1, le=8)
    random_seed: int = 42
    reside_train_ratio: float = Field(default=0.9, gt=0.0, lt=1.0)
    min_free_ssd_gb: float = Field(default=15.0, ge=1.0)
    exclude_trans_maps: bool = True


class AppSettings(BaseModel):
    camera: CameraConfig = Field(default_factory=CameraConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)


def load_environment(env_path: Optional[str | Path] = None) -> None:
    """Load .env if present; silently skip if missing so local mode always works."""
    target = Path(env_path) if env_path else DEFAULT_ENV_PATH
    if target.is_file():
        load_dotenv(dotenv_path=target, override=False)


def load_settings(config_path: Optional[str | Path] = None) -> AppSettings:
    """Load and validate YAML settings."""
    load_environment()
    path = Path(config_path) if config_path else DEFAULT_SETTINGS_PATH
    if not path.is_file():
        return AppSettings()

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML root type in {path}; expected mapping.")
    return AppSettings(**raw)


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings."""
    return load_settings()


def get_supabase_env() -> dict[str, str]:
    """Return non-empty Supabase environment settings without exposing secret values in logs."""
    load_environment()
    settings = get_settings()
    return {
        "url": os.environ.get("SUPABASE_URL", "").strip(),
        "secret_key": os.environ.get("SUPABASE_SECRET_KEY", "").strip(),
        "bucket": os.environ.get("SUPABASE_BUCKET", "").strip() or settings.storage.bucket,
    }


def detect_lan_ipv4() -> Optional[str]:
    """Detect local private IPv4 address without sending network traffic."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        sock.close()
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return None


def get_lan_security_config(settings: Optional[AppSettings] = None) -> Dict[str, Any]:
    """Resolve localhost vs LAN mode, bind host, LAN IPv4 (LAN only), and token state."""
    load_environment()
    cfg = settings or get_settings()
    env_lan = os.environ.get("SMOKE_LAN_MODE", "").strip().lower()
    if env_lan in ("1", "true", "yes", "on"):
        lan_mode = True
    elif env_lan in ("0", "false", "no", "off"):
        lan_mode = False
    else:
        lan_mode = bool(cfg.server.lan_mode)

    token = os.environ.get("SMOKE_API_TOKEN", "").strip()
    bind_host = cfg.server.lan_host if lan_mode else cfg.server.host
    lan_ipv4 = detect_lan_ipv4() if lan_mode else None
    env_port = os.environ.get("SMOKE_BACKEND_PORT", "").strip()
    port = int(env_port) if env_port.isdigit() and 1 <= int(env_port) <= 65535 else cfg.server.port

    return {
        "lan_mode": lan_mode,
        "bind_host": bind_host,
        "port": port,
        "lan_ipv4": lan_ipv4,
        "token_required": lan_mode,
        "token_configured": bool(token),
        "api_token": token,
    }
