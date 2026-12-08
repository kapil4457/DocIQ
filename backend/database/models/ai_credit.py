"""AI credit system models.

AiCreditAllocation — what an org super admin grants each member: a monthly
AI credit budget. One row per (org, user); the CURRENT month's allocation is
the active one (admin edits take effect immediately; history is preserved by
the usage ledger, not by keeping multiple allocation rows).

AiCreditUsage — one row per model call (append-only ledger). The period is
derived from createdAt ('YYYY-MM', UTC), so the month resets on the 1st
without a cron job: any balance query filters usage rows to the current
period. The ledger IS the billing history: an org is charged monthly by
(number of active members) × (usage done), computable by grouping this table.

Credit unit: 1 credit = 1 US CENT for BUDGETS (allocations); SPEND is ledgered
in MICRO-DOLLARS (`cost_micros`, 1 unit = $0.000001) — precise enough that
a single greeting bills its true cost instead of a rounded-up cent. The
ledger locks `cost_micros` at call time using the per-model price
table (services/ai/credits/pricing.py) so later price changes never rewrite
history. Tokens stay on every ledger row for auditability.

Legacy note: early allocations recorded tokens-as-credits; the semantics
changed to cents before any production allocation existed. Pre-change dev
rows (if any) overstate budgets by ×(1/price-per-token) — delete them.
"""

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import String, ForeignKey, Index, Integer, BigInteger, DateTime, Boolean
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from database.models.base_model import Base, AuditMixin


def current_period(now: datetime | None = None) -> str:
    """'YYYY-MM' period key (UTC). Month reset = period rollover."""
    now = now or datetime.now(timezone.utc)
    return f"{now.year:04d}-{now.month:02d}"


class AiCreditAllocation(Base, AuditMixin):
    __tablename__ = "ai_credit_allocations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    # Monthly credit budget for this member, in US CENTS (1 credit = $0.01).
    monthly_credits: Mapped[int] = mapped_column(Integer, nullable=False)
    # Free-form note (e.g. "engineering tier"), optional.
    note: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    __table_args__ = (
        Index("uq_ai_credit_alloc_org_user", "organization_id", "user_id", unique=True),
    )


class AiCreditUsage(Base, AuditMixin):
    __tablename__ = "ai_credit_usage"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    # Identity snapshots at call time: users are HARD-deleted, and
    # inner-joining live user rows made deleted members' historical spend
    # vanish from billing aggregates. The ledger is the billing history, so
    # it carries its own identity evidence.
    user_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    user_email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    # 'YYYY-MM' period (UTC) at the time of the call — the ledger is the
    # billing history; a period never changes once written.
    period: Mapped[str] = mapped_column(String(7), nullable=False)
    task: Mapped[str] = mapped_column(String(32), nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Exact cost in MICRO-DOLLARS (1 unit = $0.000001), computed by the
    # pricing table AT CALL TIME (integer math; price changes never rewrite
    # history). BIGINT: org-wide monthly totals can exceed INT's $2147 cap.
    cost_micros: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    # True when the call FAILED after consuming tokens (retries included) —
    # failed calls still bill, but are auditable per attempt.
    failed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    __table_args__ = (
        Index("ix_ai_credit_usage_user_period", "user_id", "period"),
        Index("ix_ai_credit_usage_org_period", "organization_id", "period"),
    )


class AiCreditReservation(Base):
    """Temporary budget hold while a provider call is in flight."""

    __tablename__ = "ai_credit_reservations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    period: Mapped[str] = mapped_column(String(7), nullable=False)
    reserved_micros: Mapped[int] = mapped_column(BigInteger, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        Index("ix_ai_credit_reservation_user_period", "organization_id", "user_id", "period"),
        Index("ix_ai_credit_reservation_expiry", "expires_at"),
    )


class AiCreditAllocationHistory(Base):
    """Audit trail of every allocation change an org super admin makes.

    One row per change: the new value, the value it replaced, who made the
    change and when. Append-only — never updated or deleted. The actor is
    stored explicitly (not via AuditMixin) because the actor is the meaning
    of the record: 'who set the budget' is the audit answer."""
    __tablename__ = "ai_credit_allocation_history"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    # The allocation value AFTER this change (US cents), and what it replaced
    # (None = first-time grant).
    monthly_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    previous_cents: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    changed_by: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=False
    )
    note: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        Index("ix_ai_credit_alloc_hist_user", "organization_id", "user_id", "created_at"),
    )
