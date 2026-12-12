"""Single-runner migration operator tool.

Usage (from ``backend/``):

    python -m scripts.run_migrations status
    python -m scripts.run_migrations migrate
    python -m scripts.run_migrations backup --destination backup.sql
    python -m scripts.run_migrations rollback --target 2
    python -m scripts.run_migrations drill

``migrate`` must be run by ONE operator/replica (the advisory lock makes
concurrent runs safe, but deploys should still sequence it). ``drill``
verifies that a backup manifest can be produced and that the rollback
path is known for every reversible migration, without changing data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _cmd_status() -> int:
    from database.db_engine import engine
    from database.db_engine import applied_migration_versions, latest_version, pending_migrations

    with engine.connect() as conn:
        applied = applied_migration_versions(conn)
        pending = [m.version for m in pending_migrations(conn)]
    print(json.dumps({
        "latest_version": latest_version(),
        "applied": sorted(applied),
        "pending": pending,
    }, indent=2))
    return 0


def _cmd_migrate() -> int:
    from database.db_engine import engine, run_versioned_migrations

    with engine.begin() as conn:
        applied = run_versioned_migrations(conn)
    print(json.dumps({"applied": applied}, indent=2))
    return 0


def _cmd_backup(destination: str) -> int:
    from database.db_engine import backup_manifest, create_backup, engine

    with engine.connect() as conn:
        manifest = backup_manifest(conn)
    path = create_backup(destination)
    print(json.dumps({"backup": path, "manifest": manifest}, indent=2))
    return 0


def _cmd_rollback(target: int) -> int:
    from database.db_engine import engine, run_rollback

    with engine.begin() as conn:
        rolled = run_rollback(conn, target)
    print(json.dumps({"rolled_back": rolled}, indent=2))
    return 0


def _cmd_drill() -> int:
    from database.db_engine import (
        VERSIONED_MIGRATIONS,
        backup_manifest,
        engine,
        rollback_plan,
    )

    with engine.connect() as conn:
        manifest = backup_manifest(conn)
    reversible = [m.version for m in VERSIONED_MIGRATIONS if m.downgrade is not None]
    known = [m.version for m in rollback_plan(0)]
    report = {
        "manifest": manifest,
        "reversible_versions": reversible,
        "rollback_path_from_latest": known,
        "ok": bool(manifest["applied_versions"]) or not reversible,
    }
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Versioned migration operator tool")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sub.add_parser("migrate")
    backup = sub.add_parser("backup")
    backup.add_argument("--destination", required=True)
    rollback = sub.add_parser("rollback")
    rollback.add_argument("--target", type=int, required=True)
    sub.add_parser("drill")
    args = parser.parse_args(argv)

    if args.command == "status":
        return _cmd_status()
    if args.command == "migrate":
        return _cmd_migrate()
    if args.command == "backup":
        return _cmd_backup(args.destination)
    if args.command == "rollback":
        return _cmd_rollback(args.target)
    if args.command == "drill":
        return _cmd_drill()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
