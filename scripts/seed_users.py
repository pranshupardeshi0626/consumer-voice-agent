"""CLI: Create or update the viewer and approver accounts from .env (uses the admin login)."""

from __future__ import annotations

from cva.auth import hash_password, verify_password
from cva.config import get_settings
from cva.db import get_conn


def main() -> None:
    settings = get_settings()
    if not settings.viewer_password or not settings.approver_password:
        raise RuntimeError("Set VIEWER_PASSWORD and APPROVER_PASSWORD in .env before seeding users.")

    accounts = [
        (settings.viewer_email, "Demo Viewer", settings.viewer_password, "viewer"),
        (settings.approver_email, "QA Approver", settings.approver_password, "approver"),
    ]
    with get_conn(settings) as conn:
        for raw_email, name, password, role in accounts:
            email = raw_email.strip().lower()
            existing = conn.execute(
                "SELECT user_id, password_hash FROM users WHERE lower(email) = %s", (email,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO users (email, display_name, password_hash, role)"
                    " VALUES (%s, %s, %s, %s)",
                    (email, name, hash_password(password), role),
                )
                print(f"Created user: {email} (role={role})")
                continue
            changed = not verify_password(password, existing["password_hash"])
            conn.execute(
                "UPDATE users SET display_name = %s, role = %s WHERE user_id = %s",
                (name, role, existing["user_id"]),
            )
            if changed:
                # A new password also signs out every existing session
                conn.execute(
                    "UPDATE users SET password_hash = %s, token_version = token_version + 1"
                    " WHERE user_id = %s",
                    (hash_password(password), existing["user_id"]),
                )
            print(f"Updated user: {email} (role={role}, password changed={changed})")
        conn.commit()


if __name__ == "__main__":
    main()
