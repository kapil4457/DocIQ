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


def init_db() -> None:
    # Extensions cannot be declared in models, so this stays here.
    # Everything else (tables, columns, indexes) is defined on the models
    # and created by create_all().
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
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