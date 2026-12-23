"""CLI helper for start_smokevision.bat: lock, log rotation, port selection, and runtime JSON."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.runtime_manager import (
    LAUNCHER_LOCK_FILE,
    RUNTIME_DIR,
    check_smokevision_health,
    select_backend_port,
    write_runtime_state,
)


def rotate_log(log_path: Path, max_bytes: int = 2 * 1024 * 1024) -> None:
    if log_path.is_file() and log_path.stat().st_size > max_bytes:
        backup = log_path.with_suffix(log_path.suffix + ".1")
        backup.unlink(missing_ok=True)
        log_path.replace(backup)


def acquire_lock() -> bool:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    if LAUNCHER_LOCK_FILE.is_file():
        try:
            old_pid = int(LAUNCHER_LOCK_FILE.read_text(encoding="utf-8").strip())
            if psutil.pid_exists(old_pid):
                return False
        except Exception:
            pass
    LAUNCHER_LOCK_FILE.write_text(str(os.getpid()), encoding="utf-8")
    return True


def release_lock() -> None:
    LAUNCHER_LOCK_FILE.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("lock")
    sub.add_parser("unlock")
    sub.add_parser("rotate-logs")

    p_port = sub.add_parser("select-port")
    p_port.add_argument("--mode", default="production")

    p_write = sub.add_parser("write-runtime")
    p_write.add_argument("--backend-port", type=int, required=True)
    p_write.add_argument("--frontend-port", type=int, required=True)
    p_write.add_argument("--mode", required=True)
    p_write.add_argument("--ready", action="store_true")

    p_health = sub.add_parser("wait-health")
    p_health.add_argument("--port", type=int, required=True)

    args = parser.parse_args()

    if args.cmd == "lock":
        return 0 if acquire_lock() else 1
    if args.cmd == "unlock":
        release_lock()
        return 0
    if args.cmd == "rotate-logs":
        logs = PROJECT_ROOT / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        rotate_log(logs / "backend_startup.log")
        rotate_log(logs / "frontend_startup.log")
        rotate_log(logs / "launcher.log")
        return 0
    if args.cmd == "select-port":
        port, reuse = select_backend_port()
        if port is None:
            print("NONE:0")
            return 2
        fe_port = port if args.mode == "production" else 5173
        write_runtime_state(
            backend_port=port,
            frontend_port=fe_port,
            mode=args.mode,
            backend_ready=reuse,
        )
        print(f"{port}:{1 if reuse else 0}")
        return 0
    if args.cmd == "write-runtime":
        write_runtime_state(
            backend_port=args.backend_port,
            frontend_port=args.frontend_port,
            mode=args.mode,
            backend_ready=args.ready,
        )
        return 0
    if args.cmd == "wait-health":
        payload = check_smokevision_health("127.0.0.1", args.port, timeout=2.0)
        if payload is None:
            return 1
        print(payload.get("startup_state", ""))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
