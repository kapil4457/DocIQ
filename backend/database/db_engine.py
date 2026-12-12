import hashlib
import inspect
import os
from dataclasses import dataclass
from typing import Callable, Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from database.models.base_model import Base
from config import get_database_url

from database.models import (  # noqa: F401
     document, document_version, document_chunk, organization, user, workspace,
     refresh_session, outbox_event,
)


def _int_env(name: str, default: int, *, minimum: int = 0) -> int:
    try:
        return max(minimum, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def pool_size() -> int:
    return _int_env("DB_POOL_SIZE", 5, minimum=1)


def pool_max_overflow() -> int:
    return _int_env("DB_MAX_OVERFLOW", 5)


def pool_timeout_seconds() -> int:
    return _int_env("DB_POOL_TIMEOUT", 30, minimum=1)


def pool_recycle_seconds() -> int:
    return _int_env("DB_POOL_RECYCLE", 240, minimum=1)


def statement_timeout_ms() -> int:
    """Per-connection statement timeout applied at connect (0 = disabled)."""
    return _int_env("DB_STATEMENT_TIMEOUT_MS", 30_000)


def lock_timeout_ms() -> int:
    return _int_env("DB_LOCK_TIMEOUT_MS", 10_000)


def _connect_args() -> dict:
    options = []
    if statement_timeout_ms() > 0:
        options.append(f"-c statement_timeout={statement_timeout_ms()}")
    if lock_timeout_ms() > 0:
        options.append(f"-c lock_timeout={lock_timeout_ms()}")
    return {"options": " ".join(options)} if options else {}


# pool_recycle instead of pool_pre_ping: pre_ping costs one extra DB
# round-trip on EVERY checkout (~186ms cross-region) — a real tax on RAG
# turns, which check out a session multiple times. Recycle bounds stale
# connections by age instead (the Supabase pooler also replaces dead
# server-side connections); failures still surface as retryable errors.
# NOTE: integer seconds — this SQLAlchemy version rejects timedelta here.
# Pool/statement timeouts are env-tunable so every replica applies the
# same bounded-wait policy (a stuck checkout or statement cannot hold a
# pooled connection forever).
engine = create_engine(
    get_database_url(),
    pool_recycle=pool_recycle_seconds(),
    pool_size=pool_size(),
    max_overflow=pool_max_overflow(),
    pool_timeout=pool_timeout_seconds(),
    connect_args=_connect_args(),
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

try:
    from utils.telemetry import instrument_engine

    instrument_engine(engine)
except Exception:  # noqa: BLE001 — telemetry DB spans must never break boot
    pass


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
        # Turn identity: every chat row of one RAG turn carries the same
        # turn_id (nullable for pre-existing rows).
        ("chat_messages", "turn_id", 'ALTER TABLE chat_messages ADD COLUMN turn_id UUID'),
        ("chat_messages", None,
         'CREATE INDEX IF NOT EXISTS ix_chat_messages_turn ON chat_messages (conversation_id, turn_id)'),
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
        # CacheKeyV2 context columns: exact lookups match the full answer
        # context, semantic lookups additionally filter by the context
        # fingerprints. Existing rows are cleared once by the migration
        # below, so every retained row carries a real key.
        ("semantic_cache", "cache_key",
         "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS cache_key VARCHAR(64) NOT NULL DEFAULT ''"),
        ("semantic_cache", "sharing_class",
         "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS sharing_class VARCHAR(32) NOT NULL DEFAULT 'user'"),
        ("semantic_cache", "document_scope",
         "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS document_scope VARCHAR(128) NOT NULL DEFAULT 'all'"),
        ("semantic_cache", "history_fingerprint",
         "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS history_fingerprint VARCHAR(64) NOT NULL DEFAULT 'none'"),
        ("semantic_cache", "tool_config_fingerprint",
         "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS tool_config_fingerprint VARCHAR(64) NOT NULL DEFAULT 'none'"),
        ("semantic_cache", "prompt_version",
         "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS prompt_version VARCHAR(32) NOT NULL DEFAULT 'v1'"),
        ("semantic_cache", "guardrail_version",
         "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS guardrail_version VARCHAR(32) NOT NULL DEFAULT 'v1'"),
        ("semantic_cache", "model_version",
         "ALTER TABLE semantic_cache ADD COLUMN IF NOT EXISTS model_version VARCHAR(256) NOT NULL DEFAULT 'auto'"),
        ("semantic_cache", None,
         'CREATE INDEX IF NOT EXISTS ix_semantic_cache_exact '
         'ON semantic_cache (organization_id, workspace_id, "createdBy", cache_key)'),
        ("semantic_cache", None,
         'CREATE INDEX IF NOT EXISTS ix_semantic_cache_context '
         'ON semantic_cache (organization_id, workspace_id, "createdBy", watermark, '
         'document_scope, sharing_class)'),
        # Retrieval/latest-version/inventory composite indexes for databases
        # created before these index definitions existed.
        ("document_versions", None,
         'CREATE INDEX IF NOT EXISTS ix_document_versions_latest_available '
         'ON document_versions ("documentId", status, "createdAt")'),
        ("document_versions", None,
         'CREATE INDEX IF NOT EXISTS ix_document_versions_status_created '
         'ON document_versions (status, "createdAt")'),
        ("document_chunks", None,
         'CREATE INDEX IF NOT EXISTS ix_document_chunks_version_order '
         'ON document_chunks (version_id, chunk_index, chunk_id)'),
        ("document_chunks", None,
         'CREATE INDEX IF NOT EXISTS ix_document_chunks_scope_version '
         'ON document_chunks (organization_id, workspace_id, version_id)'),
        # AI credits: micro-dollar cost column (replaces the earlier cent-
        # grained cost_cents). The one-time migration below converts legacy
        # cent rows (×10 000) and drops the old column ONLY after the
        # conversion is verified — the drop deliberately does NOT live here:
        # an earlier version dropped the column at boot time BEFORE the
        # one-time conversion ran, which made the conversion vacuous and
        # lost legacy costs.
        ("ai_credit_usage", "cost_micros",
         'ALTER TABLE ai_credit_usage ADD COLUMN IF NOT EXISTS cost_micros BIGINT NOT NULL DEFAULT 0'),
        # Ledger identity snapshots: users are hard-deleted, so billing
        # aggregates must not depend on live user rows.
        ("ai_credit_usage", "user_name",
         'ALTER TABLE ai_credit_usage ADD COLUMN IF NOT EXISTS user_name VARCHAR(255)'),
        ("ai_credit_usage", "user_email",
         'ALTER TABLE ai_credit_usage ADD COLUMN IF NOT EXISTS user_email VARCHAR(255)'),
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
        # NOTE: the conversion used to be vacuous on every upgraded
        # database — an earlier boot-time column migration dropped
        # cost_cents BEFORE this entry ran. The drop now lives only in the
        # verified companion entry below, so the legacy source is preserved
        # until conversion succeeds.
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM information_schema.columns "
        "WHERE table_name='ai_credit_usage' AND column_name='cost_cents') THEN "
        "UPDATE ai_credit_usage SET cost_micros = cost_cents * 10000 "
        "WHERE cost_cents IS NOT NULL AND cost_cents > 0; END IF; END $$;",
    ),
    (
        "ai_credit_usage_cents_to_micros_verified_drop",
        # Companion to the entry above: convert any remaining eligible rows
        # and drop the legacy column IN THE SAME STATEMENT. Atomic — if the
        # UPDATE fails, the DROP never runs, the migration is not recorded
        # as applied, and the next boot retries against the intact source.
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM information_schema.columns "
        "WHERE table_name='ai_credit_usage' AND column_name='cost_cents') THEN "
        "UPDATE ai_credit_usage SET cost_micros = cost_cents * 10000 "
        "WHERE cost_cents IS NOT NULL AND cost_micros = 0; "
        "ALTER TABLE ai_credit_usage DROP COLUMN cost_cents; END IF; END $$;",
    ),
    (
        "clear_pre_scope_aware_diff_cache",
        # Version-diff rows written before the scope-aware cache fix stored
        # scoped diffs under full-diff keys. The table is a pure cache; this
        # one-time cleanup removes the ambiguous legacy rows.
        "DELETE FROM document_version_diffs",
    ),
    (
        "clear_user_ambiguous_semantic_cache",
        # Every pre-existing row predates per-user cache keying and may
        # carry MCP/hybrid/user-specific tool answers — the stored payload
        # cannot prove otherwise, so the ambiguous rows are invalidated once.
        # New rows are written per user and for document-only turns only
        # (see services/ai/rag/semantic_cache.py).
        "DELETE FROM semantic_cache",
    ),
    (
        "clear_contextless_semantic_cache",
        # Rows written before CacheKeyV2 carry no history/tool/prompt/model
        # context. Their payload cannot prove which context produced them,
        # so they are cleared once rather than served with default keys.
        "DELETE FROM semantic_cache",
    ),
    (
        "ai_gateway_registry_single_default",
        # Runtime model resolution expects EXACTLY ONE default gateway.
        # Demote any extras (keeping the oldest), then a partial unique
        # index makes multiple defaults impossible at the database level —
        # the transactional demote in upsert_gateway is backstopped here.
        "UPDATE ai_gateway_registry SET is_default = FALSE "
        "WHERE is_default = TRUE AND id NOT IN ("
        "  SELECT id FROM ai_gateway_registry WHERE is_default = TRUE "
        "  ORDER BY \"createdAt\" ASC, id ASC LIMIT 1); "
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_ai_gateway_registry_single_default "
        "ON ai_gateway_registry (is_default) WHERE is_default = TRUE;",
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


# ---------------------------------------------------------------------------
# Versioned, single-runner migrations
#
# The column/one-time lists above remain the historical record; the versioned
# layer wraps them (versions 1–2) and adds every later change as a numbered
# migration with an optional downgrade. Applied versions are recorded in
# `schema_versions` with a checksum of the migration body, and the whole run
# takes a transaction-scoped Postgres advisory lock so concurrent replicas
# can never apply migrations twice (the lock releases at commit, which is
# pooling-safe). Rollback to a version requires downgrades for every later
# migration; irreversible steps (legacy additive columns / one-time data
# conversions) report their version so an operator restores from backup
# instead of guessing.
# ---------------------------------------------------------------------------

_MIGRATION_LOCK_KEY1 = 0x646f6373  # "docs"
_MIGRATION_LOCK_KEY2 = 1


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    upgrade: Callable
    downgrade: Callable | None = None

    def checksum(self) -> str:
        try:
            source = inspect.getsource(self.upgrade)
        except (OSError, TypeError):
            source = self.name
        return hashlib.sha256(f"{self.version}:{self.name}:{source}".encode()).hexdigest()[:32]


def _apply_auth_columns(conn) -> None:
    columns = [
        ("users", "password_must_change", "ALTER TABLE users ADD COLUMN IF NOT EXISTS password_must_change BOOLEAN NOT NULL DEFAULT FALSE"),
        ("users", "password_changed_at", "ALTER TABLE users ADD COLUMN IF NOT EXISTS password_changed_at TIMESTAMP WITH TIME ZONE"),
        ("users", "token_version", "ALTER TABLE users ADD COLUMN IF NOT EXISTS token_version INTEGER NOT NULL DEFAULT 0"),
    ]
    for table, column, ddl in columns:
        exists = conn.execute(
            text("SELECT 1 FROM information_schema.columns WHERE table_name = :t AND column_name = :c"),
            {"t": table, "c": column},
        ).first()
        if not exists:
            conn.execute(text(ddl))
    conn.execute(text(
        "CREATE INDEX IF NOT EXISTS ix_refresh_sessions_user_status "
        "ON refresh_sessions (user_id, status)"
    ))
    conn.execute(text(
        "CREATE INDEX IF NOT EXISTS ix_refresh_sessions_family ON refresh_sessions (token_family)"
    ))


def _downgrade_auth_columns(conn) -> None:
    conn.execute(text("DROP INDEX IF EXISTS ix_refresh_sessions_family"))
    conn.execute(text("DROP INDEX IF EXISTS ix_refresh_sessions_user_status"))
    conn.execute(text("ALTER TABLE users DROP COLUMN IF EXISTS token_version"))
    conn.execute(text("ALTER TABLE users DROP COLUMN IF EXISTS password_changed_at"))
    conn.execute(text("ALTER TABLE users DROP COLUMN IF EXISTS password_must_change"))


def _apply_outbox_columns(conn) -> None:
    conn.execute(text(
        "CREATE INDEX IF NOT EXISTS ix_outbox_events_pending "
        "ON outbox_events (status, available_at, created_at)"
    ))
    conn.execute(text(
        "CREATE INDEX IF NOT EXISTS ix_outbox_events_aggregate "
        "ON outbox_events (aggregate_id)"
    ))


def _downgrade_outbox_columns(conn) -> None:
    conn.execute(text("DROP INDEX IF EXISTS ix_outbox_events_aggregate"))
    conn.execute(text("DROP INDEX IF EXISTS ix_outbox_events_pending"))


VERSIONED_MIGRATIONS: list[Migration] = [
    Migration(1, "legacy_column_migrations", _apply_column_migrations),
    Migration(2, "legacy_one_time_migrations", _apply_one_time_migrations),
    Migration(3, "auth_session_columns", _apply_auth_columns, _downgrade_auth_columns),
    Migration(4, "outbox_indexes", _apply_outbox_columns, _downgrade_outbox_columns),
]


def _ensure_schema_versions(conn) -> None:
    conn.execute(text("""
        CREATE TABLE IF NOT EXISTS schema_versions (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            checksum TEXT NOT NULL,
            applied_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now()
        )
    """))


def _acquire_migration_lock(conn) -> None:
    """Single-runner guard. No-op on non-Postgres dialects (tests)."""
    try:
        dialect = conn.dialect.name if hasattr(conn, "dialect") else ""
    except Exception:  # noqa: BLE001
        dialect = ""
    if dialect != "postgresql":
        # Connection objects from engine.begin() expose dialect via get_bind.
        try:
            dialect = conn.get_bind().dialect.name
        except Exception:  # noqa: BLE001
            return
    if dialect == "postgresql":
        conn.execute(
            text("SELECT pg_advisory_xact_lock(:k1, :k2)"),
            {"k1": _MIGRATION_LOCK_KEY1, "k2": _MIGRATION_LOCK_KEY2},
        )


def applied_migration_versions(conn) -> dict[int, tuple[str, str]]:
    _ensure_schema_versions(conn)
    rows = conn.execute(text("SELECT version, name, checksum FROM schema_versions")).all()
    return {int(r[0]): (r[1], r[2]) for r in rows}


def latest_version() -> int:
    return max((m.version for m in VERSIONED_MIGRATIONS), default=0)


def pending_migrations(conn) -> list[Migration]:
    applied = applied_migration_versions(conn)
    return [m for m in VERSIONED_MIGRATIONS if m.version not in applied]


def migrations_current(conn) -> bool:
    applied = applied_migration_versions(conn)
    return latest_version() in applied


def run_versioned_migrations(conn) -> list[int]:
    """Apply every pending migration in version order. Returns the versions
    applied by THIS run (empty when the schema is already current)."""
    _acquire_migration_lock(conn)
    _ensure_schema_versions(conn)
    applied = applied_migration_versions(conn)
    by_version = {m.version: m for m in VERSIONED_MIGRATIONS}
    for version, (name, checksum) in applied.items():
        migration = by_version.get(version)
        if migration is None:
            continue
        if name != migration.name or checksum != migration.checksum():
            raise RuntimeError(
                f"Migration {version} checksum mismatch (recorded {name!r}); "
                "refusing to migrate a database whose history was edited"
            )
    applied_now: list[int] = []
    for migration in VERSIONED_MIGRATIONS:
        if migration.version in applied:
            continue
        migration.upgrade(conn)
        conn.execute(
            text("INSERT INTO schema_versions (version, name, checksum) VALUES (:v, :n, :c)"),
            {"v": migration.version, "n": migration.name, "c": migration.checksum()},
        )
        applied_now.append(migration.version)
    return applied_now


def rollback_plan(target_version: int) -> list[Migration]:
    """Migrations that must be downgraded to reach ``target_version``."""
    return [m for m in sorted(VERSIONED_MIGRATIONS, key=lambda m: m.version, reverse=True)
            if m.version > target_version]


def run_rollback(conn, target_version: int) -> list[int]:
    """Downgrade to ``target_version``. Raises RuntimeError listing any
    irreversible migration in the path (restore-from-backup territory)."""
    _acquire_migration_lock(conn)
    _ensure_schema_versions(conn)
    applied = applied_migration_versions(conn)
    rolled_back: list[int] = []
    for migration in rollback_plan(target_version):
        if migration.version not in applied:
            continue
        if migration.downgrade is None:
            raise RuntimeError(
                f"Migration {migration.version} ({migration.name}) is irreversible; "
                "restore from backup to roll back past it"
            )
        migration.downgrade(conn)
        conn.execute(text("DELETE FROM schema_versions WHERE version = :v"), {"v": migration.version})
        rolled_back.append(migration.version)
    return rolled_back


def backup_manifest(conn) -> dict:
    """Pre-migration backup evidence: applied versions + core table counts."""
    _ensure_schema_versions(conn)
    applied = sorted(applied_migration_versions(conn))
    counts: dict[str, int] = {}
    for table in ("users", "chat_conversations", "document_versions", "outbox_events"):
        try:
            counts[table] = int(conn.execute(text(f"SELECT count(*) FROM {table}")).scalar() or 0)
        except Exception:  # noqa: BLE001 — missing tables report as absent
            counts[table] = -1
    return {"applied_versions": applied, "latest_version": latest_version(), "table_counts": counts}


def create_backup(destination: str) -> str:
    """Dump the database with pg_dump. Operator-run only (never at boot):
    raises RuntimeError when pg_dump is unavailable instead of pretending."""
    import shutil
    import subprocess

    pg_dump = shutil.which("pg_dump")
    if not pg_dump:
        raise RuntimeError("pg_dump not found on PATH; cannot create a backup")
    url = get_database_url()
    dsn = url.render_as_string(hide_password=False)
    result = subprocess.run(
        [pg_dump, "--dbname", dsn, "--file", destination],
        capture_output=True, text=True, timeout=600, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"pg_dump failed with exit code {result.returncode}")
    return destination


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
        run_versioned_migrations(conn)

def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
