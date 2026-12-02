"""Per-user MCP configuration endpoints. Each user owns exactly one config;
`enabled` is the account-wide kill switch."""

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from database.db_engine import get_db
from services.mcp_service import get_mcp_settings, save_mcp_config, set_mcp_enabled
from utils.auth_dependencies import CurrentUser

router = APIRouter(prefix="/user/mcp", tags=["MCP"])


class McpConfigRequest(BaseModel):
    """Raw Claude-style config as a JSON string (matches the settings
    textarea exactly — invalid JSON is reported with line/column) or an
    already-parsed object (null/empty clears the stored config)."""

    config: str | dict | None = Field(None, description="Claude-style MCP config JSON")


class McpEnabledRequest(BaseModel):
    enabled: bool = Field(..., description="Account-wide MCP kill switch")


@router.get("/config")
def read_mcp_config(user: CurrentUser, db: Annotated[Session, Depends(get_db)]):
    return get_mcp_settings(db, user)


@router.put("/config")
def write_mcp_config(
    request: McpConfigRequest,
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
):
    return save_mcp_config(db, user, request.config)


@router.put("/enabled")
def write_mcp_enabled(
    request: McpEnabledRequest,
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
):
    return set_mcp_enabled(db, user, request.enabled)
