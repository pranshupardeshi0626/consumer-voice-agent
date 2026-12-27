"""CLI: Back up the Docker database, then prove the backup restores."""

from __future__ import annotations

import argparse
import subprocess
import uuid
from datetime import datetime
from pathlib import Path

from cva.config import get_settings

COUNTS_SQL = (
    "SELECT format('SELECT %L, count(*) FROM %I', tablename, tablename) FROM pg_tables"
    " WHERE schemaname = 'public' ORDER BY tablename \\gexec"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create and verify a database backup.")
    parser.add_argument("--container", default="cva-postgres")
    parser.add_argument("--output-dir", type=Path, default=Path("backups"))
    args = parser.parse_args()
    settings = get_settings()
    user, db = settings.postgres_user, settings.postgres_db

    def run(*cmd: str, **kwargs) -> bytes:
        full = ["docker", "exec", "-i", args.container, *cmd]
        return subprocess.run(full, check=True, stdout=subprocess.PIPE, **kwargs).stdout

    def counts(name: str) -> dict[str, int]:
        out = run("psql", "-U", user, "-d", name, "-At", input=COUNTS_SQL.encode()).decode()
        return {t: int(n) for t, n in (line.split("|") for line in out.split())}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"{db}_{datetime.now():%Y%m%d_%H%M%S}.dump"
    before = counts(db)
    path.write_bytes(run("pg_dump", "-U", user, "-d", db, "-Fc"))

    test_db = f"backup_check_{uuid.uuid4().hex}"
    run("createdb", "-U", user, test_db)
    try:
        run("pg_restore", "-U", user, "-d", test_db, "--exit-on-error", input=path.read_bytes())
        restored = counts(test_db)
    finally:
        run("dropdb", "-U", user, test_db)

    # Rows can be added while the dump runs, so fewer rows is the failure to look for
    short = [t for t, n in before.items() if restored.get(t, -1) < n]
    if short:
        raise SystemExit(f"Backup is incomplete for: {', '.join(short)}. Kept at {path}")
    print(f"Backup verified: {path} ({len(restored)} tables, {sum(restored.values()):,} rows)")


if __name__ == "__main__":
    main()
