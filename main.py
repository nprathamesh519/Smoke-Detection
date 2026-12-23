"""Root CLI launcher for the AI-Based See Through Smoke System."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from backend.config import PROJECT_ROOT, get_lan_security_config, get_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="AI-Based See Through Smoke System Launcher")
    parser.add_argument(
        "--mode",
        choices=["check", "backend", "dashboard"],
        default="check",
        help="Component to launch: environment check, FastAPI backend, or Streamlit dashboard.",
    )
    args = parser.parse_args()
    settings = get_settings()

    if args.mode == "check":
        from check_environment import main as run_check  # noqa: WPS433

        return run_check()

    if args.mode == "backend":
        import uvicorn  # noqa: WPS433

        lan_cfg = get_lan_security_config(settings)
        ssl_kwargs = {}
        if os.environ.get("SMOKE_USE_HTTPS", "").strip().lower() in ("1", "true", "yes"):
            cert_file = PROJECT_ROOT / "frontend" / "certs" / "cert.pem"
            key_file = PROJECT_ROOT / "frontend" / "certs" / "key.pem"
            if cert_file.is_file() and key_file.is_file():
                ssl_kwargs = {"ssl_certfile": str(cert_file), "ssl_keyfile": str(key_file)}
        uvicorn.run(
            "backend.main:app",
            host=lan_cfg["bind_host"],
            port=lan_cfg["port"],
            reload=False,
            **ssl_kwargs,
        )
        return 0

    if args.mode == "dashboard":
        app_path = Path(__file__).resolve().parent / "dashboard" / "app.py"
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            str(settings.dashboard.port),
            "--server.headless",
            "true",
        ]
        return subprocess.call(cmd)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
