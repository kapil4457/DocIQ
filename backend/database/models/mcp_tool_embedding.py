"""Persistent embeddings for the user's MCP tool catalogue.

Contract (explicitly NOT a cache):
- Rows are written when the user saves/enables their MCP configuration and
  stay as-is; no TTL, no expiry, no periodic sync (a future background
  re-sync service may land later, deliberately deferred).
- Reconciliation happens only on user action: re-toggling the MCP switch or
  saving the config triggers a SHA-diff sync (new/changed tools embedded,
  removed tools pruned).
- Request time NEVER writes here: the semantic tool fallback is a pure DB
  read. A server-side tool added after the last save has no embedding and is
  simply not semantically ranked until the next save — it remains reachable
  through lexical matching.
"""

from typing import Optional
import uuid

from sqlalchemy import String, ForeignKey, Index
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.dialects.postgresql import UUID, JSONB
from pgvector.sqlalchemy import Vector

from database.models.base_model import Base, AuditMixin
from database.models.semantic_cache import SEMANTIC_CACHE_DIMENSION


class McpToolEmbedding(Base, AuditMixin):
    __tablename__ = "mcp_tool_embeddings"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    userId: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    server: Mapped[str] = mapped_column(String(255), nullable=False)
    openai_name: Mapped[str] = mapped_column(String(255), nullable=False)
    tool: Mapped[str] = mapped_column(String(255), nullable=False)
    # SHA-256 of the description text at embed time — the diff unit.
    description_sha: Mapped[str] = mapped_column(String(64), nullable=False)
    # Model identity guards against mixing vectors across model changes.
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(SEMANTIC_CACHE_DIMENSION), nullable=False)
    extra: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    __table_args__ = (
        Index("uq_mcp_tool_embeddings", "userId", "server", "openai_name", unique=True),
    )
