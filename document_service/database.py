"""Database engine and session management for Document Service."""

from typing import Generator
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from document_service.config import get_settings

# Import models so they register with Base.metadata before create_all()
# (DocumentChunkRecord lives in vector_store.models)
from document_service.models import (  # noqa: F401
    Document, DocumentVersion, DocumentScope, DocumentVersionStatus, MediaType
)
from document_service.vector_store.models import DocumentChunkRecord  # noqa: F401
from document_service.models.base import Base

settings = get_settings()

# Create engine with connection pooling
engine = create_engine(
    settings.database_url,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_timeout=settings.db_pool_timeout,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)


def _apply_column_migrations(conn) -> None:
    """Idempotent ALTER TABLEs for columns added to existing deployments.

    create_all() only creates MISSING TABLES; it never adds columns to tables
    that already exist. Every new column added to a model after initial
    deployment must be registered here, guarded by a catalog check so it is
    safe to run on every boot. (A full Alembic setup can replace this later.)
    """
    migrations = [
        # (table, column, DDL)
        ("document_versions", "security_claimed_at",
         'ALTER TABLE document_versions ADD COLUMN "security_claimed_at" TIMESTAMP WITH TIME ZONE'),
        ("document_versions", "security_lease_expires_at",
         'ALTER TABLE document_versions ADD COLUMN "security_lease_expires_at" TIMESTAMP WITH TIME ZONE'),
        ("document_versions", "security_worker_id",
         'ALTER TABLE document_versions ADD COLUMN security_worker_id VARCHAR(128)'),
        ("document_versions", "ingestion_attempt_count",
         'ALTER TABLE document_versions ADD COLUMN ingestion_attempt_count INTEGER DEFAULT 0 NOT NULL'),
        ("document_versions", "ingestion_worker_id",
         'ALTER TABLE document_versions ADD COLUMN ingestion_worker_id VARCHAR(128)'),
        ("document_versions", "ingestion_claimed_at",
         'ALTER TABLE document_versions ADD COLUMN "ingestion_claimed_at" TIMESTAMP WITH TIME ZONE'),
        ("document_versions", "ingestion_lease_expires_at",
         'ALTER TABLE document_versions ADD COLUMN "ingestion_lease_expires_at" TIMESTAMP WITH TIME ZONE'),
        ("document_versions", "ingestion_next_retry_at",
         'ALTER TABLE document_versions ADD COLUMN "ingestion_next_retry_at" TIMESTAMP WITH TIME ZONE'),
        ("document_versions", "ingestion_dead_lettered_at",
         'ALTER TABLE document_versions ADD COLUMN "ingestion_dead_lettered_at" TIMESTAMP WITH TIME ZONE'),
        ("document_versions", "ingested_at",
         'ALTER TABLE document_versions ADD COLUMN "ingested_at" TIMESTAMP WITH TIME ZONE'),
        ("document_versions", "ingestion_error",
         'ALTER TABLE document_versions ADD COLUMN ingestion_error TEXT'),
        ("document_versions", "extraction_metrics",
         'ALTER TABLE document_versions ADD COLUMN extraction_metrics JSONB'),
        ("document_chunks", "source_engine",
         'ALTER TABLE document_chunks ADD COLUMN source_engine VARCHAR(64)'),
    ]
    for table, column, ddl in migrations:
        exists = conn.execute(
            text(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name = :table AND column_name = :column"
            ),
            {"table": table, "column": column},
        ).first()
        if not exists:
            conn.execute(text(ddl))
            print(f"  migration applied: {table}.{column}")


def init_db() -> None:
    # Extensions cannot be declared in models, so this stays here.
    # Everything else (tables, columns, indexes) is defined on the models
    # and created by create_all() — but create_all() does NOT add columns to
    # existing tables, so _apply_column_migrations covers upgrades.
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        _apply_column_migrations(conn)
    Base.metadata.create_all(bind=engine)
    print("Database initialized successfully")


def get_db() -> Generator[Session, None, None]:
    """Get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_db_sync() -> Session:
    """Get a synchronous database session (for background tasks)."""
    return SessionLocal()