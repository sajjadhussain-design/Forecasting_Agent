"""Login helper for machine clients (cron jobs, scheduled tasks, scripts).

The API no longer accepts static bearer tokens: every /api/* call needs a JWT
access token issued by POST /api/auth/login. This helper performs that login and
returns the token so a cron run can attach it to its requests:

  .venv\\Scripts\\python.exe scripts\\api_login.py --print-token
  .venv\\Scripts\\python.exe scripts\\api_login.py --self-test

Credentials come from the environment (set them in the cron environment, never
in the repo): AUTH_USERNAME / AUTH_PASSWORD (or ONION_API_USERNAME /
ONION_API_PASSWORD as aliases), plus optional API_BASE_URL.

Python usage from other scripts:

    sys.path.insert(0, str(Path(__file__).parent))
    from api_login import bearer_token, login

    headers = {"Authorization": f"Bearer {bearer_token()}"}
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import requests

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT / "config" / ".env")
except Exception:  # cron environments may run without dotenv installed
    pass

DEFAULT_API_BASE = "http://127.0.0.1:8000"
LOGIN_TIMEOUT_SEC = 30


def _credentials(username: str | None, password: str | None) -> tuple[str, str]:
    username = (username or os.getenv("AUTH_USERNAME")
                or os.getenv("ONION_API_USERNAME") or "").strip()
    password = password or os.getenv("AUTH_PASSWORD") or os.getenv("ONION_API_PASSWORD") or ""
    if not username or not password:
        raise SystemExit(
            "Missing credentials. Set AUTH_USERNAME and AUTH_PASSWORD in the "
            "environment (or pass --username/--password). Create the account "
            "first with scripts/create_user.py.")
    return username, password


def api_base(base: str | None = None) -> str:
    return (base or os.getenv("API_BASE_URL") or DEFAULT_API_BASE).rstrip("/")


def login(api_base_url: str | None = None,
          username: str | None = None,
          password: str | None = None) -> dict[str, Any]:
    """POST /api/auth/login and return the full token response body."""
    base = api_base(api_base_url)
    user, secret = _credentials(username, password)
    response = requests.post(
        f"{base}/api/auth/login",
        json={"username": user, "password": secret},
        timeout=LOGIN_TIMEOUT_SEC,
    )
    try:
        body = response.json()
    except ValueError:
        body = {"detail": response.text[:400]}
    if response.status_code == 503:
        raise SystemExit(f"Login unavailable: {body.get('detail', response.status_code)}")
    if response.status_code == 401:
        raise SystemExit("Login rejected: invalid username or password "
                         "(or the account is disabled).")
    if not response.ok:
        raise SystemExit(f"Login failed (HTTP {response.status_code}): {body.get('detail')}")
    return body


def bearer_token(api_base_url: str | None = None,
                 username: str | None = None,
                 password: str | None = None) -> str:
    """Convenience: just the access token string for an Authorization header."""
    return login(api_base_url, username, password)["access_token"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Log in to the Onion Forecasting API and print a JWT access token.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Example (cron): "
                "TOKEN=$(python scripts/api_login.py --print-token) && "
                "curl -H \"Authorization: Bearer $TOKEN\" \"$API_BASE/api/ingestion/status\""))
    parser.add_argument("--api-base", help="API base URL (default: API_BASE_URL env or http://127.0.0.1:8000)")
    parser.add_argument("--username", help="overrides AUTH_USERNAME")
    parser.add_argument("--password", help="overrides AUTH_PASSWORD (prefer the env var)")
    parser.add_argument("--print-token", action="store_true",
                        help="print only the access token (for shell capture)")
    parser.add_argument("--self-test", action="store_true",
                        help="login, then call a protected endpoint to verify the token works")
    args = parser.parse_args()

    tokens = login(args.api_base, args.username, args.password)
    token = tokens["access_token"]
    if args.print_token:
        print(token)
        return 0

    if args.self_test:
        base = api_base(args.api_base)
        probe = requests.get(f"{base}/api/ingestion/status",
                             headers={"Authorization": f"Bearer {token}"},
                             timeout=60)
        print(f"login OK (user={tokens.get('username')}, "
              f"access token expires in {tokens.get('expires_in')}s)")
        print(f"GET /api/ingestion/status -> HTTP {probe.status_code}")
        return 0 if probe.ok else 1

    import json
    print(json.dumps(tokens, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
