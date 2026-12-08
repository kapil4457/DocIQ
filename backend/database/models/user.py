from enum import Enum
import uuid
from sqlalchemy import Boolean, Enum as SAEnum, ForeignKey, String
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
