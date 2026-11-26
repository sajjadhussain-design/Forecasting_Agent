"""JWT authentication core for the Onion Forecasting API.

Replaces the single static API_BEARER_TOKEN with username/password logins that
issue short-lived access tokens plus refresh tokens (HS256). User accounts live
in the MongoDB `users` collection (bcrypt-hashed passwords) and are managed with
scripts/create_user.py; machine clients (cron/scripts) log in per run via
scripts/api_login.py.

The /api/* middleware flow (see main.authenticate_api_requests):
1. check_token()        — pure JWT verification (signature, expiry, type). No I/O.
2. check_user_active()  — MongoDB lookup (runs in an executor so the event loop
                          stays responsive). Rejects deleted/disabled accounts so
                          disabling a user revokes all of its tokens instantly.

Endpoint exemption contract (unchanged from the static-token era):
- CORS preflight OPTIONS requests and everything outside /api/* are open.
- POST /api/ingestion/sync-csv keeps its own X-Ingestion-Key secret.
- POST /api/auth/login and POST /api/auth/refresh are the only public /api routes.
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import bcrypt
import jwt

# Import db_client (same layout as main.py: src/data_layer holds db_client).
_DATA_LAYER = Path(__file__).resolve().parent.parent.parent / "src" / "data_layer"
if str(_DATA_LAYER) not in sys.path:
    sys.path.insert(0, str(_DATA_LAYER))
from db_client import get_db  # noqa: E402

logger = logging.getLogger("onion-auth")

USERS_COLLECTION = "users"
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_TYPE = "access"
REFRESH_TOKEN_TYPE = "refresh"
DEFAULT_ACCESS_MINUTES = 30
DEFAULT_REFRESH_DAYS = 7

# Valid bcrypt digest of an unused throwaway password. Verifying unknown
# usernames against it keeps login timing uniform (no user enumeration via
# response latency).
_DUMMY_PASSWORD_HASH = (
    "$2b$12$OZNiLQjJNzV58cpfLoabaOKQZqFdE.YV49HxaKHQrRVW0KUnmzbHW"
)

# (status, json_body, extra_headers) tuples returned by the middleware helpers.
AuthOutcome = tuple[int, dict[str, Any], dict[str, str]]


class AuthConfigError(RuntimeError):
    """JWT_SECRET_KEY or related configuration is missing."""


class AuthCredentialsError(ValueError):
    """Wrong username or password."""


class AuthDisabledError(ValueError):
    """Credentials are correct but the account is disabled."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip().strip("'\"")


def jwt_secret() -> str:
    secret = _env("JWT_SECRET_KEY")
    if not secret:
        raise AuthConfigError(
            "JWT_SECRET_KEY is not configured. Set it in config/.env (a long "
            "random string) before enabling logins.")
    return secret


def access_token_minutes() -> int:
    return max(1, int(_env("ACCESS_TOKEN_EXPIRE_MINUTES",
                           str(DEFAULT_ACCESS_MINUTES))))


def refresh_token_days() -> int:
    return max(1, int(_env("REFRESH_TOKEN_EXPIRE_DAYS",
                           str(DEFAULT_REFRESH_DAYS))))


def _bcrypt_rounds() -> int:
    return max(4, min(15, int(_env("BCRYPT_ROUNDS", "12"))))


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------

def hash_password(password: str, rounds: int | None = None) -> str:
    return bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt(rounds=rounds if rounds is not None else _bcrypt_rounds()),
    ).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# User store (MongoDB `users` collection)
# ---------------------------------------------------------------------------

def users_collection(db: Any | None = None):
    return (db if db is not None else get_db())[USERS_COLLECTION]


def ensure_user_indexes(db: Any | None = None) -> None:
    users_collection(db).create_index([("username", 1)], unique=True)


def get_user(username: str, db: Any | None = None) -> dict[str, Any] | None:
    """Find one account by exact username (no secrets in the projection)."""
    name = (username or "").strip()
    if not name:
        return None
    return users_collection(db).find_one(
        {"username": name}, {"_id": 0, "password_hash": 0})


def authenticate_user(username: str, password: str) -> dict[str, Any]:
    """Verify credentials; returns the account document (sans hash).

    Raises AuthCredentialsError / AuthDisabledError. Unknown users still pay one
    bcrypt verification against the dummy digest so response timing cannot be
    used to probe for valid usernames.
    """
    name = (username or "").strip()
    stored = users_collection().find_one(
        {"username": name}, {"_id": 0}) if name else None
    if not stored or not isinstance(stored.get("password_hash"), str):
        verify_password(password or "", _DUMMY_PASSWORD_HASH)
        raise AuthCredentialsError("Invalid username or password.")
    if not verify_password(password or "", stored["password_hash"]):
        raise AuthCredentialsError("Invalid username or password.")
    if stored.get("disabled"):
        raise AuthDisabledError("This account is disabled.")
    return {key: value for key, value in stored.items() if key != "password_hash"}


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

def create_access_token(
    username: str, role: str | None = None,
    expires_delta: dt.timedelta | None = None,
) -> str:
    issued_at = dt.datetime.now(dt.timezone.utc)
    expires_at = issued_at + (expires_delta if expires_delta is not None
                              else dt.timedelta(minutes=access_token_minutes()))
    payload = {
        "sub": username,
        "iat": issued_at,
        "exp": expires_at,
        "typ": ACCESS_TOKEN_TYPE,
        "role": role or "user",
        "jti": uuid4().hex,
    }
    return jwt.encode(payload, jwt_secret(), algorithm=JWT_ALGORITHM)


def create_refresh_token(
    username: str, expires_delta: dt.timedelta | None = None,
) -> str:
    issued_at = dt.datetime.now(dt.timezone.utc)
    expires_at = issued_at + (expires_delta if expires_delta is not None
                              else dt.timedelta(days=refresh_token_days()))
    payload = {
        "sub": username,
        "iat": issued_at,
        "exp": expires_at,
        "typ": REFRESH_TOKEN_TYPE,
        "jti": uuid4().hex,
    }
    return jwt.encode(payload, jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_token(token: str, expected_type: str) -> dict[str, Any]:
    """Verify signature, expiry and required claims; enforce the token type.

    Raises jwt.PyJWTError subclasses on any failure (ExpiredSignatureError for
    elapsed exp, InvalidTokenError for everything else).
    """
    payload = jwt.decode(
        token, jwt_secret(), algorithms=[JWT_ALGORITHM],
        options={"require": ["exp", "iat", "sub", "typ"]},
    )
    if payload.get("typ") != expected_type:
        raise jwt.InvalidTokenError(
            f"Expected a {expected_type} token, got {payload.get('typ')!r}.")
    return payload


def token_pair(username: str, role: str | None = None) -> dict[str, Any]:
    """Login/refresh response body shape (single source for both endpoints)."""
    return {
        "access_token": create_access_token(username, role=role),
        "refresh_token": create_refresh_token(username),
        "token_type": "bearer",
        "expires_in": access_token_minutes() * 60,
        "username": username,
        "role": role or "user",
    }


# ---------------------------------------------------------------------------
# Middleware helpers (main.py)
# ---------------------------------------------------------------------------

def check_token(request: Any) -> tuple[str | None, AuthOutcome | None]:
    """Pure JWT check of the Authorization header — no I/O.

    Returns (username, None) when the bearer is a valid, unexpired access
    token, or (None, (status, body, headers)) describing the rejection.
    """
    try:
        jwt_secret()
    except AuthConfigError as exc:
        return None, (503, {"detail": str(exc)}, {})

    authorization = request.headers.get("authorization", "")
    scheme, separator, supplied = authorization.partition(" ")
    token = supplied.strip()
    if scheme.lower() != "bearer" or not separator or not token:
        return None, (
            401,
            {"detail": "Invalid or missing bearer token."},
            {"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = decode_token(token, ACCESS_TOKEN_TYPE)
    except jwt.ExpiredSignatureError:
        return None, (
            401,
            {"detail": "Bearer token has expired."},
            {"WWW-Authenticate": 'Bearer error="invalid_token", error_description="token expired"'},
        )
    except jwt.PyJWTError:
        return None, (
            401,
            {"detail": "Invalid or missing bearer token."},
            {"WWW-Authenticate": "Bearer"},
        )
    return str(payload.get("sub") or ""), None


def check_user_active(username: str) -> AuthOutcome | None:
    """MongoDB-backed account status check (blocking; run in an executor).

    Returns None when the account exists and is enabled, else the rejection
    tuple. A store failure fails closed (503) — every /api/* endpoint reads
    MongoDB anyway, so availability parity with the handlers is preserved.
    """
    try:
        user = get_user(username or "")
    except Exception:
        logger.exception("Auth user lookup failed for %r", username)
        return (503,
                {"detail": "Authentication store unavailable; try again shortly."},
                {})
    if user is None:
        return (401,
                {"detail": "User account no longer exists."},
                {"WWW-Authenticate": "Bearer"})
    if user.get("disabled"):
        return (401,
                {"detail": "User account is disabled."},
                {"WWW-Authenticate": "Bearer"})
    return None
