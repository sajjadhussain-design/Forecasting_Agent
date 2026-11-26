"""FastAPI router for JWT logins.

Endpoints:
- POST /api/auth/login    → username/password exchange for access + refresh tokens
- POST /api/auth/refresh  → refresh-token exchange for a fresh token pair
- GET  /api/auth/me       → claims of the presented access token (session check)

/login and /refresh are the only public /api/* routes (exempted in the /api/*
middleware); /me inherits the standard bearer-token protection like every other
/api endpoint. Passwords are verified against bcrypt hashes in MongoDB (see
auth.py); accounts are managed with scripts/create_user.py.
"""
from __future__ import annotations

import logging
from typing import Any

import jwt
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

import auth

logger = logging.getLogger("onion-auth-api")

router = APIRouter(prefix="/api/auth", tags=["authentication"])


class LoginRequest(BaseModel):
    username: str
    password: str


class RefreshRequest(BaseModel):
    refresh_token: str


def _bearer_token(request: Request) -> str:
    scheme, _separator, supplied = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not supplied.strip():
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return supplied.strip()


@router.post("/login")
def login(request: LoginRequest) -> dict[str, Any]:
    """Exchange username/password for a fresh access + refresh token pair."""
    try:
        user = auth.authenticate_user(request.username, request.password)
    except auth.AuthDisabledError as exc:
        # Credentials verified — revealing the disabled state is safe and helps ops.
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except auth.AuthCredentialsError as exc:
        raise HTTPException(
            status_code=401, detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"}) from exc
    except auth.AuthConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # pymongo/network failures of the user store
        logger.exception("Login failed: user store error")
        raise HTTPException(
            status_code=503,
            detail="Authentication store unavailable; try again shortly.",
        ) from exc
    return auth.token_pair(user["username"], role=user.get("role"))


@router.post("/refresh")
def refresh(request: RefreshRequest) -> dict[str, Any]:
    """Exchange a refresh token for a fresh token pair (refresh rotation).

    The presented refresh token stays valid until its own expiry — with single-
    role access and short access tokens that residual window is acceptable; a
    denylist can be layered on later if strict rotation becomes a requirement.
    """
    token = (request.refresh_token or "").strip()
    if not token:
        raise HTTPException(status_code=401, detail="Invalid or missing refresh token.")
    try:
        payload = auth.decode_token(token, auth.REFRESH_TOKEN_TYPE)
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=401, detail="Refresh token has expired; sign in again.") from exc
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Invalid refresh token.") from exc

    username = str(payload.get("sub") or "")
    try:
        user = auth.get_user(username)
    except Exception:
        logger.exception("Refresh failed: user store error")
        raise HTTPException(
            status_code=503,
            detail="Authentication store unavailable; try again shortly.")
    if user is None:
        raise HTTPException(status_code=401, detail="User account no longer exists.")
    if user.get("disabled"):
        raise HTTPException(status_code=403, detail="This account is disabled.")
    return auth.token_pair(username, role=user.get("role"))


@router.get("/me")
def me(request: Request) -> dict[str, Any]:
    """Return the claims of the presented access token (dashboard session check).

    Signature/expiry/type were already enforced by the /api/* middleware; this
    re-decode is only to extract the claims for the response.
    """
    try:
        payload = auth.decode_token(_bearer_token(request), auth.ACCESS_TOKEN_TYPE)
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=401, detail="Invalid or missing bearer token.",
            headers={"WWW-Authenticate": "Bearer"}) from exc
    return {
        "username": payload.get("sub"),
        "role": payload.get("role", "user"),
        "token_type": payload.get("typ"),
        "issued_at": payload.get("iat"),
        "expires_at": payload.get("exp"),
    }
