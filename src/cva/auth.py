"""Authentication (scrypt password hashing + JWT) and server-side RBAC dependencies."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta
from typing import Literal

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from cva.config import get_settings

Role = Literal["viewer", "approver"]

_bearer = HTTPBearer(auto_error=False)


class CurrentUser(BaseModel):
    user_id: int
    email: str
    display_name: str
    role: Role


def hash_password(password: str) -> str:
    """Hash password using stdlib scrypt with a random per-user 16-byte salt."""
    salt = secrets.token_hex(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt.encode("utf-8"),
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    ).hex()
    return f"scrypt${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password using constant-time comparison."""
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "scrypt":
        return False
    _, salt, expected_hex = parts
    actual_hex = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt.encode("utf-8"),
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    ).hex()
    return hmac.compare_digest(actual_hex, expected_hex)


_DISALLOWED_JWT_MARKERS = ("change-me", "changeme", "secret", "password", "example", "default")


def validate_jwt_secret(secret: str) -> None:
    """Reject missing, short, or placeholder JWT secrets."""
    s = (secret or "").strip()
    if len(s) < 32:
        raise RuntimeError("JWT_SECRET must be at least 32 characters long.")
    lower = s.lower()
    if any(marker in lower for marker in _DISALLOWED_JWT_MARKERS):
        raise RuntimeError("JWT_SECRET contains a placeholder word; generate a random hex secret.")


class LoginRateLimiter:
    """Simple thread-safe sliding-window rate limiter for failed login attempts."""

    def __init__(self, *, max_attempts: int = 5, window_seconds: float = 60.0) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        q = self._failures[key]
        cutoff = now - self.window_seconds
        while q and q[0] < cutoff:
            q.popleft()
        return q

    def check_allowed(self, key: str) -> None:
        with self._lock:
            q = self._prune(key, time.monotonic())
            if len(q) >= self.max_attempts:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many failed login attempts. Please wait and try again.",
                )

    def record_failure(self, key: str) -> None:
        with self._lock:
            q = self._prune(key, time.monotonic())
            q.append(time.monotonic())

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


def create_access_token(user: CurrentUser, *, secret: str, expire_minutes: int = 480) -> str:
    validate_jwt_secret(secret)
    now = datetime.now(UTC)
    payload = {
        "sub": str(user.user_id),
        "email": user.email,
        "name": user.display_name,
        "role": user.role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, secret, algorithm="HS256")


def decode_access_token(token: str, *, secret: str) -> CurrentUser:
    try:
        payload = jwt.decode(token, secret, algorithms=["HS256"])
        role = payload.get("role")
        if role not in ("viewer", "approver"):
            raise ValueError("Invalid role in token")
        return CurrentUser(
            user_id=int(payload["sub"]),
            email=str(payload["email"]),
            display_name=str(payload["name"]),
            role=role,
        )
    except (jwt.PyJWTError, KeyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
        ) from exc


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> CurrentUser:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    settings = get_settings()
    if not settings.jwt_secret:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server JWT_SECRET is not configured.",
        )
    return decode_access_token(credentials.credentials, secret=settings.jwt_secret)


def require_approver(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """Server-side RBAC check: only human 'approver' role may approve/reject/create tickets."""
    if user.role != "approver":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Approver role is required for this action.",
        )
    return user
