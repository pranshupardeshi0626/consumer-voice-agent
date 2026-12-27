"""CLI: Add any missing database passwords to .env. Existing values are never changed."""

from __future__ import annotations

import secrets
from pathlib import Path

from dotenv import dotenv_values

NAMES = ("API_DB_PASSWORD", "WORKER_DB_PASSWORD", "MCP_DB_PASSWORD")


def main(path: Path = Path(".env")) -> None:
    if not path.exists():
        raise SystemExit("Create .env first: copy .env.example to .env")
    current = dotenv_values(path)
    missing = [name for name in NAMES if not current.get(name)]
    if missing:
        with path.open("a", encoding="utf-8") as f:
            f.write("\n# Limited database logins (added by scripts/setup_env.py)\n")
            f.writelines(f"{name}={secrets.token_hex(24)}\n" for name in missing)
    print(f"Added: {', '.join(missing) or 'nothing, all set'}")


if __name__ == "__main__":
    main()
