"""Consumption statistics endpoints.

- GET /consumption/me — any authenticated member sees their own usage.
- GET /consumption/organization/{organization_id} — org_super_admin sees the
  org-wide aggregate, per-workspace and per-user splits; `user_id` narrows to
  one member's detailed view (used by the expandable member rows).
"""

import uuid
from datetime import datetime
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from database.db_engine import get_db
from dto.response.consumption import ConsumptionResponse, OrgConsumptionResponse
from services.consumption_service import (
    get_my_consumption_handler,
    get_org_consumption_handler,
)
from utils.auth_dependencies import CurrentUser, _org_super_admin

router = APIRouter(prefix="/consumption", tags=["Consumption"])


@router.get("/me", response_model=ConsumptionResponse)
def my_consumption(
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
    from_: Annotated[Optional[datetime], Query(alias="from")] = None,
    to: Annotated[Optional[datetime], Query()] = None,
):
    return get_my_consumption_handler(db, user, from_, to)


@router.get("/organization/{organization_id}", response_model=OrgConsumptionResponse)
def organization_consumption(
    organization_id: uuid.UUID,
    user: Annotated[object, Depends(_org_super_admin)],
    db: Annotated[Session, Depends(get_db)],
    from_: Annotated[Optional[datetime], Query(alias="from")] = None,
    to: Annotated[Optional[datetime], Query()] = None,
    user_id: Annotated[Optional[uuid.UUID], Query()] = None,
):
    return get_org_consumption_handler(db, organization_id, from_, to, detail_user_id=user_id)
