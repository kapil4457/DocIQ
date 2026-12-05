"""Gateway-centric AI model configuration.

Hierarchy (all managed by the PLATFORM super admin):
  ai_gateway_registry — one row per provider/gateway (nebius, openrouter, …):
      base_url + encrypted api_key live here, so adding a gateway is data,
      not code (one generic OpenAI-compatible adapter serves them all).
  ai_model_catalog — models per gateway, with latest prices (USD per 1M).
      `allowed` enforces the cheap-tier policy; gemma is seeded allowed=false.
  ai_model_prices — append-only price history per catalog model.
  ai_org_model_config — per ORG, per task: primary + 2 fallback models, chosen
  from ANY configured gateway's catalog (picking a model from a second
  gateway IS the cross-gateway fallback). Absent rows → global default pool.
  Seeded as empty at organization creation.

Resolution for one model call (org, task):
  org's task chain → global env/default pool.
  Embedding is never remapped (dimension invariant).
"""

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, ForeignKey, Index, Numeric, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from database.models.base_model import Base, AuditMixin


def _now() -> datetime:
    return datetime.now(timezone.utc)


class AiGatewayRegistry(Base, AuditMixin):
    __tablename__ = "ai_gateway_registry"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(32), nullable=False, unique=True)  # nebius, openrouter, …
    display_name: Mapped[str] = mapped_column(String(64), nullable=False)
    # OpenAI-compatible endpoint; used by the generic adapter when the
    # gateway's key is DB-stored (env keys still take precedence for the
    # provider the backend booted with).
    base_url: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    # Encrypted (Fernet, same scheme as MCP credentials). Null = use env key.
    api_key_encrypted: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Marks the gateway new orgs are seeded with.
    is_default: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)


class AiModelCatalog(Base):
    __tablename__ = "ai_model_catalog"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    gateway_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("ai_gateway_registry.id", ondelete="CASCADE"), nullable=False
    )
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    display_name: Mapped[str] = mapped_column(String(128), nullable=False)
    modality: Mapped[str] = mapped_column(String(16), nullable=False)  # chat | embedding
    allowed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # Latest prices (denormalized; history in ai_model_prices).
    input_per_m: Mapped[Optional[float]] = mapped_column(Numeric(12, 6), nullable=True)
    output_per_m: Mapped[Optional[float]] = mapped_column(Numeric(12, 6), nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=_now, nullable=False)

    __table_args__ = (
        UniqueConstraint("gateway_id", "model", name="uq_ai_model_catalog_gateway_model"),
    )


class AiModelPrice(Base):
    __tablename__ = "ai_model_prices"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("ai_model_catalog.id", ondelete="CASCADE"), nullable=False
    )
    input_per_m: Mapped[float] = mapped_column(Numeric(12, 6), nullable=False)
    output_per_m: Mapped[float] = mapped_column(Numeric(12, 6), nullable=False)
    changed_by: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(default=_now, nullable=False)

    __table_args__ = (
        Index("ix_ai_model_prices_model", "model_id", "created_at"),
    )


class AiOrgModelConfig(Base, AuditMixin):
    """Per org, per task: the model chain (primary + 2 fallbacks), each layer
    referencing a catalog model from any gateway. Platform super admin
    manages; org admins have no access."""

    __tablename__ = "ai_org_model_config"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False
    )
    task: Mapped[str] = mapped_column(String(32), nullable=False)  # generation | routing | light
    primary_model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("ai_model_catalog.id", ondelete="RESTRICT"), nullable=False
    )
    fallback1_model_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("ai_model_catalog.id", ondelete="RESTRICT"), nullable=True
    )
    fallback2_model_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("ai_model_catalog.id", ondelete="RESTRICT"), nullable=True
    )
    modifiedBy: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)

    __table_args__ = (
        UniqueConstraint("organization_id", "task", name="uq_ai_org_model_config_org_task"),
    )
