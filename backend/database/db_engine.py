from typing import Generator
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from database.models.base_model import Base
from config import get_database_url

from database.models import (  # noqa: F401
     document, document_version, document_chunk, organization, user, workspace
)
# pool_recycle instead of pool_pre_ping: pre_ping costs one extra DB
# round-trip on EVERY checkout (~186ms cross-region) — a real tax on RAG
# turns, which check out a session multiple times. Recycle bounds stale
# connections by age instead (the Supabase pooler also replaces dead
# server-side connections); failures still surface as retryable errors.
# NOTE: integer seconds — this SQLAlchemy version rejects timedelta here.
engine = create_engine(
    get_database_url(),
    pool_recycle=240,
    pool_size=5,
    max_overflow=5,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def _apply_column_migrations(conn) -> None:
    """Idempotent ALTERs for columns added after create_all() first ran —
    create_all never alters existing tables, so upgrades live here.

    Tuple form: (table, column, ddl) — DDL runs when the column is missing.
    (table, None, ddl) — DDL runs unconditionally; the DDL itself must be
    idempotent (IF NOT EXISTS). Used for indexes and generated columns.

    ONE_TIME_MIGRATIONS (below) run exactly once per database, tracked in
    schema_migration_history — for data backfills/cleanups that must NOT
    re-execute on every boot (e.g. clearing a legacy cache once)."""
    migrations = [
        ("workspaces", "is_deleted", 'ALTER TABLE workspaces ADD COLUMN is_deleted BOOLEAN DEFAULT FALSE NOT NULL'),
        ("workspaces", "deleted_at", 'ALTER TABLE workspaces ADD COLUMN deleted_at TIMESTAMP WITH TIME ZONE'),
        ("chat_conversations", "is_deleted", 'ALTER TABLE chat_conversations ADD COLUMN is_deleted BOOLEAN DEFAULT FALSE NOT NULL'),
        ("chat_conversations", "deleted_at", 'ALTER TABLE chat_conversations ADD COLUMN deleted_at TIMESTAMP WITH TIME ZONE'),
        ("users", "mcp_config", "ALTER TABLE users ADD COLUMN mcp_config JSONB"),
        ("users", "mcp_enabled", "ALTER TABLE users ADD COLUMN mcp_enabled BOOLEAN DEFAULT FALSE NOT NULL"),
        ("users", "tool_calling_enabled", "ALTER TABLE users ADD COLUMN tool_calling_enabled BOOLEAN DEFAULT TRUE NOT NULL"),
        # Intent rename chit_chat → small_talk (industry-standard label). The
        # UPDATE is idempotent — on later boots it matches zero rows.
        ("chat_messages", None,
         "UPDATE chat_messages SET intent = 'small_talk' WHERE intent = 'chit_chat'"),
        # Hybrid retrieval: lexical index over chunk text (generated tsvector,
        # GIN-indexed). content is immutable per chunk row.
        ("document_chunks", None,
         'ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS search_tsv tsvector '
         "GENERATED ALWAYS AS (to_tsvector('english', content)) STORED"),
        ("document_chunks", None,
         'CREATE INDEX IF NOT EXISTS ix_chunks_search_tsv ON document_chunks USING GIN (search_tsv)'),
        # AI credits: micro-dollar cost column (replaces the earlier cent-
        # grained cost_cents). The one-time migration below converts legacy
        # cent rows (×10 000) and the old column is then dropped.
        ("ai_credit_usage", "cost_micros",
         'ALTER TABLE ai_credit_usage ADD COLUMN IF NOT EXISTS cost_micros BIGINT NOT NULL DEFAULT 0'),
        ("ai_credit_usage", None,
         'ALTER TABLE ai_credit_usage DROP COLUMN IF EXISTS cost_cents'),
        # Older deployments created `failed` as INTEGER even though callers
        # wrote booleans. Convert stored 0/1 values and preserve the default.
        ("ai_credit_usage", None,
         "DO $$ BEGIN "
         "IF EXISTS (SELECT 1 FROM information_schema.columns "
         "WHERE table_name = 'ai_credit_usage' AND column_name = 'failed' "
         "AND data_type IN ('smallint', 'integer', 'bigint')) THEN "
         "ALTER TABLE ai_credit_usage ALTER COLUMN failed DROP DEFAULT; "
         "ALTER TABLE ai_credit_usage ALTER COLUMN failed TYPE BOOLEAN USING failed <> 0; "
         "ALTER TABLE ai_credit_usage ALTER COLUMN failed SET DEFAULT FALSE; "
         "END IF; END $$;"),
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


# Data migrations that must run EXACTLY ONCE per database (tracked by name in
# schema_migration_history) — recurring startup deletes would wipe a live
# cache on every deploy/restart and clobber entries written by other running
# instances.
ONE_TIME_MIGRATIONS: list[tuple[str, str]] = [
    (
        "ai_credit_usage_cents_to_micros",
        # One-time conversion: legacy cent-grained ledger rows become
        # micro-dollar rows (×10 000). Runs once per database.
        # The legacy cost_cents column may not exist (fresh DBs) — guard.
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM information_schema.columns "
        "WHERE table_name='ai_credit_usage' AND column_name='cost_cents') THEN "
        "UPDATE ai_credit_usage SET cost_micros = cost_cents * 10000 "
        "WHERE cost_cents IS NOT NULL AND cost_cents > 0; END IF; END $$;",
    ),
    (
        "clear_pre_scope_aware_diff_cache",
        # Version-diff rows written before the scope-aware cache fix stored
        # scoped diffs under full-diff keys. The table is a pure cache; this
        # one-time cleanup removes the ambiguous legacy rows.
        "DELETE FROM document_version_diffs",
    ),
]


def _apply_one_time_migrations(conn) -> None:
    conn.execute(text("""
        CREATE TABLE IF NOT EXISTS schema_migration_history (
            name TEXT PRIMARY KEY,
            applied_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
        )
    """))
    for name, ddl in ONE_TIME_MIGRATIONS:
        applied = conn.execute(
            text("SELECT 1 FROM schema_migration_history WHERE name = :name"),
            {"name": name},
        ).first()
        if not applied:
            conn.execute(text(ddl))
            conn.execute(
                text("INSERT INTO schema_migration_history (name) VALUES (:name)"),
                {"name": name},
            )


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
        _apply_one_time_migrations(conn)

def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
