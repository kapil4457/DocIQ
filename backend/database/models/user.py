from datetime import datetime
from enum import Enum
import uuid
from sqlalchemy import Boolean, DateTime, Enum as SAEnum, ForeignKey, Integer, String
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column
from database.models.base_model import Base, AuditMixin
from typing import Optional


class UserRole(str, Enum):
    PARTICIPANT = "participant"
    ORG_ADMIN = "org_admin"
    ORG_SUPER_ADMIN = "org_super_admin"
    SUPER_ADMIN = "super_admin"

class User(Base, AuditMixin):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password: Mapped[str] = mapped_column(String(255), nullable=False)
    organizationId: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("organizations.id", ondelete="SET NULL"), nullable=True
    )
    role: Mapped[UserRole] = mapped_column(
        SAEnum(UserRole, name="user_role", values_callable=lambda e: [m.value for m in e]),
        nullable=False,
    )
    # Per-user MCP integration: one validated config (Claude-style
    # {"mcpServers": {...}} with HTTP/SSE servers only) and an account-wide
    # kill switch. Null config = never configured; enabled without config
    # is treated as disabled at runtime.
    mcp_config: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)
    mcp_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # Tool-calling toggle (settings page): ON = the agentic tool loop
    # (search_documents, query_data, MCP, versions); OFF = the fast
    # retrieval→generate pipeline. MCP embeddings are managed independently
    # of this flag — a toggle flip never re-embeds anything.
    tool_calling_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # Forced-change credential flow: generated temporary passwords set this
    # flag; the account may only change its password (and log out) until
    # the user replaces the temporary credential.
    password_must_change: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )
    password_changed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Access-token generation counter: bumped on password reset/change,
    # role change and refresh-token reuse detection. Tokens carry the
    # counter at issue time (`tv` claim); a mismatch means the token was
    # issued before a security-relevant change and is rejected.
    token_version: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
