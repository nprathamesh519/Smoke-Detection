"""Select an existing healthy SmokeVision backend port or the first free port in 8000..8020."""

from __future__ import annotations

import json
import os
import socket
import urllib.request


def main() -> None:
    override = os.environ.get("SMOKE_BACKEND_PORT", "").strip()
    ports = [int(override)] if override.isdigit() else list(range(8000, 8021))

    # First pass: reuse any already-healthy SmokeVision backend
    for p in ports:
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{p}/health", timeout=1.5)
            d = json.loads(r.read().decode("utf-8"))
            if r.status == 200 and d.get("service") == "AI-Based See Through Smoke System":
                print(f"{p}:1")
                return
        except Exception:
            pass

    # Second pass: find first truly bindable free port
    for p in ports:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", p))
            sock.close()
            print(f"{p}:0")
            return
        except OSError:
            sock.close()

    print("NONE:0")


if __name__ == "__main__":
    main()
