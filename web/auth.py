"""Signed session-cookie authentication and RBAC dependencies for FastAPI."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from fastapi import HTTPException, Request, status
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from web.db import WEB_DATA_DIR, get_user_by_id

SESSION_COOKIE_NAME = "ser_session"
SESSION_MAX_AGE_SECONDS = 60 * 60 * 24 * 7  # 7 days


def _get_secret_key() -> str:
    env_key = os.environ.get("SER_SECRET_KEY")
    if env_key:
        return env_key
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    key_file: Path = WEB_DATA_DIR / ".session_secret"
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()
    generated = secrets.token_urlsafe(48)
    key_file.write_text(generated, encoding="utf-8")
    return generated


def _serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(_get_secret_key(), salt="ser-auth-session")


def create_session_token(user: dict) -> str:
    payload = {"user_id": int(user["id"]), "username": user["username"], "role": user["role"]}
    return _serializer().dumps(payload)


def decode_session_token(token: str) -> dict | None:
    try:
        data = _serializer().loads(token, max_age=SESSION_MAX_AGE_SECONDS)
        if not isinstance(data, dict) or "user_id" not in data:
            return None
        return data
    except (BadSignature, SignatureExpired):
        return None


def get_optional_user(request: Request) -> dict | None:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return None
    payload = decode_session_token(token)
    if not payload:
        return None
    return get_user_by_id(int(payload["user_id"]))


def require_user(request: Request) -> dict:
    user = get_optional_user(request)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")
    return user


def require_admin(request: Request) -> dict:
    user = require_user(request)
    if user["role"] != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin privileges required.")
    return user
