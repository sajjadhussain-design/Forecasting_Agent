"""One-command backend launcher for the API server.

Usage:  .venv\\Scripts\\python.exe src\\api\\backend.py

Behavior:
- Starts the FastAPI server (uvicorn) on the requested host/port.
- The 6-hourly UPAg Dash ingestion schedule now runs IN-process via APScheduler
  inside the API (see src/api/main.py): it is active while the server runs and
  requires UPAG_DASH_ENABLED=1 in config/.env. No Windows Task Scheduler task
  or Linux cron entry is involved anymore - remove any legacy ones manually
  before relying on the in-process schedule (see docs/COMMANDS.md).
- Refuses to start (without side effects) when the port is already in use,
  so a second launch can never fight with a live instance.

Forecast note: torch/chronos are optional; graph endpoints degrade with a clear
error if the model is not installed, everything else works.
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent.parent
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "src" / "api"))
os.chdir(PROJECT)


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _stamp() -> str:
    return time.strftime("%H:%M:%S")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backend launcher: starts the API server.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)

    if port_in_use(args.host, args.port):
        print(f"[{_stamp()}] Backend already running on {args.host}:{args.port} - nothing to do.")
        return 0

    import uvicorn

    print(f"[{_stamp()}] Starting API on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    print(f"[{_stamp()}] Ingestion schedule is in-process (APScheduler): active while the "
          f"server runs when UPAG_DASH_ENABLED=1.")
    uvicorn.run("main:app", host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
