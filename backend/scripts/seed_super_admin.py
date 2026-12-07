"""Seed a super-admin user directly in the database.

Used by CI (and local evaluation bootstraps) to create the account the
evaluation harness logs in with — the eval bootstraps its own `_eval-*`
org through the API, but that requires a pre-existing super admin.

Usage:
    uv run python -m scripts.seed_super_admin --email ci-admin@docusama.test --password '...'
Idempotent: if the user already exists, their role/password are updated.
"""

from __future__ import annotations

import argparse
import uuid

from database.db_engine import init_db
from database.models.user import User, UserRole
from core.security import hash_password


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed (or update) a super-admin user")
    parser.add_argument("--email", required=True)
    parser.add_argument("--password", required=True)
    parser.add_argument("--name", default="CI Admin")
    args = parser.parse_args()

    init_db()

    from database.db_engine import SessionLocal  # after init_db

    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == args.email).one_or_none()
        if user is None:
            user_id = uuid.uuid4()
            user = User(id=user_id, name=args.name, email=args.email,
                        password=hash_password(args.password),
                        organizationId=None, role=UserRole.SUPER_ADMIN)
            # AuditMixin columns are NOT NULL: the first bootstrap user
            # attributes itself. Set BEFORE flush — the INSERT carries them.
            user.createdBy = user_id
            user.modifiedBy = user_id
            db.add(user)
            print(f"created super-admin {args.email}")
        else:
            user.password = hash_password(args.password)
            user.role = UserRole.SUPER_ADMIN
            user.modifiedBy = user.id
            print(f"updated super-admin {args.email}")
        db.commit()
    finally:
        db.close()


if __name__ == "__main__":
    main()
