"""Centralized, secret-safe timestamped logging utilities."""

from __future__ import annotations

import logging
import os
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_SECRET_PATTERNS = [
    re.compile(r"(sb_secret_[A-Za-z0-9_\-]+)"),
    re.compile(r"(sb_publishable_[A-Za-z0-9_\-]+)"),
    re.compile(r"(eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+)"),
    re.compile(r"((?:SUPABASE_SECRET_KEY|password|secret_key|api_key|token)\s*[=:]\s*)([^\s,;'\"]+)", re.IGNORECASE),
    re.compile(r"(Bearer\s+)([A-Za-z0-9_\-\.]+)", re.IGNORECASE),
]


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts credentials, tokens, and secret keys."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def redact_secrets(text: str) -> str:
    """Mask known secret patterns and runtime environment secrets in log text."""
    sanitized = text
    for env_key in ("SUPABASE_SECRET_KEY", "SMOKE_API_TOKEN"):
        env_secret = os.environ.get(env_key, "").strip()
        if env_secret and len(env_secret) >= 4:
            sanitized = sanitized.replace(env_secret, "[REDACTED]")

    for pattern in _SECRET_PATTERNS:
        if pattern.groups == 2:
            sanitized = pattern.sub(r"\1[REDACTED]", sanitized)
        else:
            sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


def get_logger(
    name: str,
    log_file: Optional[str | Path] = None,
    level: int = logging.INFO,
    log_dir: Optional[str | Path] = None,
) -> logging.Logger:
    """Create or retrieve a configured logger with console and file handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)
    redactor = SecretRedactingFilter()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(redactor)
    logger.addHandler(console_handler)

    target_dir = Path(log_dir) if log_dir else DEFAULT_LOG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    filename = Path(log_file) if log_file else target_dir / f"{name.replace('.', '_')}.log"
    if not filename.is_absolute():
        filename = target_dir / filename

    file_handler = RotatingFileHandler(
        filename,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redactor)
    logger.addHandler(file_handler)

    return logger


def get_app_logger() -> logging.Logger:
    return get_logger("smoke.app", log_file="app.log")


def get_backend_logger() -> logging.Logger:
    return get_logger("smoke.backend", log_file="backend.log")


def get_gpu_logger() -> logging.Logger:
    return get_logger("smoke.gpu", log_file="gpu.log")


def get_storage_logger() -> logging.Logger:
    return get_logger("smoke.storage", log_file="storage.log")


def get_error_logger() -> logging.Logger:
    return get_logger("smoke.error", log_file="error.log", level=logging.ERROR)
