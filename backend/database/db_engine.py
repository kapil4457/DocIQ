from typing import Generator
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from database.models.base_model import Base
from config import get_database_url

from database.models import (  # noqa: F401
     document, document_version, document_chunk, organization, user, workspace
)
engine = create_engine(get_database_url(), pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def _apply_column_migrations(conn) -> None:
    """Idempotent ALTERs for columns added after create_all() first ran —
    create_all never alters existing tables, so upgrades live here.

    Tuple form: (table, column, ddl) — DDL runs when the column is missing.
    (table, None, ddl) — DDL runs unconditionally; the DDL itself must be
    idempotent (IF NOT EXISTS). Used for indexes and generated columns."""
    migrations = [
        ("workspaces", "is_deleted", 'ALTER TABLE workspaces ADD COLUMN is_deleted BOOLEAN DEFAULT FALSE NOT NULL'),
        ("workspaces", "deleted_at", 'ALTER TABLE workspaces ADD COLUMN deleted_at TIMESTAMP WITH TIME ZONE'),
        ("chat_conversations", "is_deleted", 'ALTER TABLE chat_conversations ADD COLUMN is_deleted BOOLEAN DEFAULT FALSE NOT NULL'),
        ("chat_conversations", "deleted_at", 'ALTER TABLE chat_conversations ADD COLUMN deleted_at TIMESTAMP WITH TIME ZONE'),
        ("users", "mcp_config", "ALTER TABLE users ADD COLUMN mcp_config JSONB"),
        ("users", "mcp_enabled", "ALTER TABLE users ADD COLUMN mcp_enabled BOOLEAN DEFAULT FALSE NOT NULL"),
        # Intent rename chit_chat → small_talk (industry-standard label). The
        # UPDATE is idempotent — on later boots it matches zero rows.
        ("chat_messages", None,
         "UPDATE chat_messages SET intent = 'small_talk' WHERE intent = 'chit_chat'"),
        # Version-diff cache: pre-scope-aware-fix rows stored scoped diffs
        # under full-diff keys; the table is a pure cache, so truncating on
        # boot guarantees no legacy partial result is ever served as full.
        ("document_version_diffs", None,
         "DELETE FROM document_version_diffs"),
        # Hybrid retrieval: lexical index over chunk text (generated tsvector,
        # GIN-indexed). content is immutable per chunk row.
        ("document_chunks", None,
         'ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS search_tsv tsvector '
         "GENERATED ALWAYS AS (to_tsvector('english', content)) STORED"),
        ("document_chunks", None,
         'CREATE INDEX IF NOT EXISTS ix_chunks_search_tsv ON document_chunks USING GIN (search_tsv)'),
    ]
    for table, column, ddl in migrations:
        if column is None:
            conn.execute(text(ddl))
            continue
        exists = conn.execute(
            text("""
                SELECT 1 FROM information_schema.columns
                WHERE table_name = :t AND column_name = :c
            """),
            {"t": table, "c": column},
        ).first()
        if not exists:
            conn.execute(text(ddl))


def init_db() -> None:
    # Extensions cannot be declared in models, so this stays here.
    # ORDER MATTERS: create_all must run BEFORE the column migrations — the
    # migrations ALTER tables that don't exist yet on a fresh database.
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)
    # engine.BEGIN (not connect): commit-as-you-go requires an explicit
    # commit — with engine.connect() these ALTERs/UPDATEs would silently
    # roll back when the connection closes.
    with engine.begin() as conn:
        _apply_column_migrations(conn)

def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
