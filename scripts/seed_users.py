"""CLI: Idempotently seed local viewer and approver accounts from .env."""

from __future__ import annotations

from sqlalchemy import select

from cva.auth import hash_password
from cva.config import get_settings
from cva.db import apply_schema, get_conn
from cva.models import User
from cva.sa_db import get_session_factory


def main() -> None:
    settings = get_settings()
    if not settings.viewer_password or not settings.approver_password:
        raise RuntimeError("Set VIEWER_PASSWORD and APPROVER_PASSWORD in .env before seeding users.")

    with get_conn(settings) as conn:
        apply_schema(conn)

    accounts = [
        (settings.viewer_email, "Demo Viewer", settings.viewer_password, "viewer"),
        (settings.approver_email, "QA Approver", settings.approver_password, "approver"),
    ]
    with get_session_factory()() as session:
        for email, display_name, password, role in accounts:
            existing = session.scalar(select(User).where(User.email == email))
            pw_hash = hash_password(password)
            if existing is None:
                session.add(
                    User(
                        email=email,
                        display_name=display_name,
                        password_hash=pw_hash,
                        role=role,
                    )
                )
                print(f"Created user: {email} (role={role})")
            else:
                existing.password_hash = pw_hash
                existing.role = role
                existing.display_name = display_name
                print(f"Updated user: {email} (role={role})")
        session.commit()


if __name__ == "__main__":
    main()
