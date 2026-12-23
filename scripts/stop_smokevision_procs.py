"""Safely stop only SmokeVision-owned Python backend and Vite frontend processes."""

from __future__ import annotations

from pathlib import Path
import psutil

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent).lower()
RUNTIME_FILE = Path(__file__).resolve().parent.parent / "runtime" / "smokevision_runtime.json"


def main() -> None:
    stopped = 0

    for proc in psutil.process_iter(["pid", "name", "cmdline", "cwd"]):
        try:
            pid = proc.info["pid"]
            name = (proc.info.get("name") or "").lower()
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            cwd = (proc.info.get("cwd") or "").lower()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

        is_smoke_backend = (
            "python" in name
            and ("main.py" in cmd or "backend.main:app" in cmd)
            and (PROJECT_ROOT in cmd or PROJECT_ROOT in cwd)
        )
        is_smoke_frontend = (
            "node" in name
            and "vite" in cmd
            and (PROJECT_ROOT in cmd or PROJECT_ROOT in cwd)
        )

        if not (is_smoke_backend or is_smoke_frontend):
            continue

        role = "backend" if is_smoke_backend else "frontend"
        print(f"[STOP] Stopping SmokeVision {role} ({proc.info.get('name')}, PID {pid})...")
        try:
            for child in proc.children(recursive=True):
                child.terminate()
            proc.terminate()
            proc.wait(timeout=4)
            stopped += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        except psutil.TimeoutExpired:
            proc.kill()
            stopped += 1

    if stopped == 0:
        print("[INFO] No running SmokeVision AI processes were found.")
    else:
        print(f"[OK] Stopped {stopped} SmokeVision AI process(es).")

    if RUNTIME_FILE.is_file():
        try:
            import json

            data = json.loads(RUNTIME_FILE.read_text(encoding="utf-8"))
            data["backend_ready"] = False
            RUNTIME_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass


if __name__ == "__main__":
    main()
