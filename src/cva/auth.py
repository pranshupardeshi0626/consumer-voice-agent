"""Authentication (scrypt password hashing + JWT) and server-side RBAC dependencies."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta
from typing import Literal

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from cva.config import get_settings
from cva.models import User
from cva.sa_db import get_db_session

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


LOGIN_WINDOW_SECONDS = 300
MAX_FAILURES_PER_EMAIL = 5
# Higher, because everyone using the web UI shares its address
MAX_FAILURES_PER_IP = 50

# Checked for unknown emails, so response time does not reveal which accounts exist
_DUMMY_HASH = hash_password(secrets.token_hex(16))


def authenticate(db: Session, *, email: str, password: str, ip: str) -> User:
    """Verify a login. Limits are stored in PostgreSQL, so restarts and extra servers share them."""
    email = email.strip().lower()
    # One attempt at a time per email, so parallel guesses cannot slip past the limit
    db.execute(select(func.pg_advisory_xact_lock(func.hashtext(f"login:{email}"))))
    counts = db.execute(
        text(
            "SELECT count(*) FILTER (WHERE email = :email) AS by_email,"
            " count(*) FILTER (WHERE ip = :ip) AS by_ip FROM login_failures"
            " WHERE (email = :email OR ip = :ip)"
            " AND failed_at > NOW() - make_interval(secs => :window)"
        ),
        {"email": email, "ip": ip, "window": LOGIN_WINDOW_SECONDS},
    ).one()
    if counts.by_email >= MAX_FAILURES_PER_EMAIL or counts.by_ip >= MAX_FAILURES_PER_IP:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Please wait a few minutes and try again.",
        )

    user = db.scalar(select(User).where(func.lower(User.email) == email))
    valid = verify_password(password, user.password_hash if user else _DUMMY_HASH)
    if user is None or not valid or not user.is_active:
        db.execute(
            text("INSERT INTO login_failures (email, ip) VALUES (:email, :ip)"),
            {"email": email, "ip": ip},
        )
        db.execute(text("DELETE FROM login_failures WHERE failed_at < NOW() - INTERVAL '1 day'"))
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    db.execute(text("DELETE FROM login_failures WHERE email = :email"), {"email": email})
    db.commit()
    return user


def create_access_token(
    user_id: int, *, token_version: int, secret: str, expire_minutes: int = 480
) -> str:
    """Issue a token that proves identity only. Role and status are read from the database."""
    validate_jwt_secret(secret)
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "ver": token_version,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, secret, algorithm="HS256")


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db_session),
) -> CurrentUser:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    secret = get_settings().jwt_secret
    validate_jwt_secret(secret)
    invalid = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
    )
    try:
        payload = jwt.decode(
            credentials.credentials,
            secret,
            algorithms=["HS256"],
            options={"require": ["exp", "sub"]},
        )
        user_id, version = int(payload["sub"]), int(payload["ver"])
    except (jwt.PyJWTError, KeyError, TypeError, ValueError) as exc:
        raise invalid from exc
    # Read on every request, so disabling or demoting someone takes effect immediately
    user = db.get(User, user_id)
    if user is None or not user.is_active or user.token_version != version:
        raise invalid
    return CurrentUser(
        user_id=user.user_id, email=user.email, display_name=user.display_name, role=user.role
    )


def require_approver(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """Server-side RBAC check: only human 'approver' role may approve/reject/create tickets."""
    if user.role != "approver":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Approver role is required for this action.",
        )
    return user
