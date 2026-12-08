"""AI model config API — PLATFORM SUPER ADMIN ONLY.

Gateway-centric configuration:
- Gateways (base_url + API key, Fernet-encrypted)
- Models per gateway (+ prices, with history)
- Per-gateway task chains (primary + 2 fallbacks)
- Per-org gateway selection (primary + fallback gateway)

Org admins have no access here (they manage member AI credit budgets only).
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from core.auth_dependencies import SuperAdmin
from database.db_engine import get_db
from database.models.user import User
from dto.request.ai_model_config import (
    CreateGatewayRequest,
    SetModelAllowedRequest,
    SetOrgTaskConfigRequest,
    UpsertGatewayRequest,
    UpsertModelRequest,
    UpdateModelRequest,
)
from dto.response.ai_model_config import (
    GatewayEntry,
    GatewayListResponse,
    ModelCatalogEntry,
    ModelCatalogResponse,
    OrgModelConfigResponse,
    TaskChainEntry,
    TaskChainResponse,
)
from services.ai.gateway import model_config as svc
from database.models.ai_model_config import AiGatewayRegistry

router = APIRouter(prefix="/admin/ai-gateways", tags=["AI Model Config"])


@router.get("", response_model=GatewayListResponse)
def list_gateways(admin: SuperAdmin, db: Annotated[Session, Depends(get_db)]):
    return GatewayListResponse(gateways=[GatewayEntry(**g) for g in svc.list_gateways(db)])


@router.put("")
def upsert_gateway(request: CreateGatewayRequest, admin: SuperAdmin,
                   db: Annotated[Session, Depends(get_db)]):
    # Create-specific DTO: name/displayName are required so a new gateway
    # is fully identified; the single-default invariant is enforced
    # transactionally in svc.upsert_gateway plus a partial unique index.
    row = svc.upsert_gateway(db, actor_id=admin.id, name=request.name,
                             display_name=request.displayName,
                             base_url=request.baseUrl,
                             api_key_plain=request.apiKey,
                             is_default=request.isDefault, active=request.active)
    return {"gateway": svc._gateway_dict(row), "message": "Gateway saved"}


@router.put("/{gateway_id}")
def update_gateway(gateway_id: uuid.UUID, request: UpsertGatewayRequest,
                   admin: SuperAdmin, db: Annotated[Session, Depends(get_db)]):
    row = db.get(AiGatewayRegistry, gateway_id)
    if row is None:
        from core.exception_handler import NotFoundError
        raise NotFoundError("Unknown gateway")
    updated = svc.upsert_gateway(db, actor_id=admin.id, name=row.name,
                                 display_name=request.displayName or row.display_name,
                                 base_url=request.baseUrl,
                                 api_key_plain=request.apiKey,
                                 is_default=request.isDefault, active=request.active)
    return {"gateway": svc._gateway_dict(updated), "message": "Gateway updated"}


@router.delete("/{gateway_id}")
def delete_gateway(gateway_id: uuid.UUID, admin: SuperAdmin,
                   db: Annotated[Session, Depends(get_db)]):
    removed = svc.delete_gateway(db, gateway_id=gateway_id)
    return {"removed": removed, "message": "Gateway deleted" if removed else "Unknown gateway"}


@router.get("/{gateway_id}/models", response_model=ModelCatalogResponse)
def list_models(gateway_id: uuid.UUID, admin: SuperAdmin,
                db: Annotated[Session, Depends(get_db)],
                include_inactive: bool = False):
    return ModelCatalogResponse(
        models=[ModelCatalogEntry(**m) for m in svc.list_models(
            db, gateway_id=gateway_id, include_inactive=include_inactive)])


@router.put("/{gateway_id}/models/{model_id}")
def update_model(gateway_id: uuid.UUID, model_id: uuid.UUID,
                 request: UpdateModelRequest, admin: SuperAdmin,
                 db: Annotated[Session, Depends(get_db)]):
    row = svc.update_model(
        db, actor_id=admin.id, gateway_id=gateway_id, model_id=model_id,
        model=request.model, display_name=request.displayName,
        modality=request.modality, input_per_m=request.inputPerM,
        output_per_m=request.outputPerM, allowed=request.allowed,
        active=request.active,
    )
    return {"model": svc._model_dict(row), "message": "Model updated"}


@router.delete("/{gateway_id}/models/{model_id}")
def delete_model(gateway_id: uuid.UUID, model_id: uuid.UUID, admin: SuperAdmin,
                 db: Annotated[Session, Depends(get_db)]):
    removed = svc.delete_model(db, gateway_id=gateway_id, model_id=model_id)
    if not removed:
        from core.exception_handler import NotFoundError
        raise NotFoundError("Unknown model for gateway")
    return {"removed": True, "message": "Model deleted"}


@router.put("/{gateway_id}/models")
def upsert_model(gateway_id: uuid.UUID, request: UpsertModelRequest,
                 admin: SuperAdmin, db: Annotated[Session, Depends(get_db)]):
    row = svc.upsert_model(db, actor_id=admin.id, gateway_id=gateway_id,
                           model=request.model, display_name=request.displayName,
                           modality=request.modality, input_per_m=request.inputPerM,
                           output_per_m=request.outputPerM, allowed=request.allowed)
    return {"model": svc._model_dict(row), "message": "Model saved"}


@router.put("/models/{model_id}/allowed")
def set_model_allowed(model_id: uuid.UUID, request: SetModelAllowedRequest,
                      admin: SuperAdmin, db: Annotated[Session, Depends(get_db)]):
    row = svc.set_model_allowed(db, model_id=model_id, allowed=request.allowed)
    return {"model": svc._model_dict(row), "message": "Model availability updated"}


@router.get("/organization/{organization_id}/tasks", response_model=TaskChainResponse)
def get_org_task_config(organization_id: uuid.UUID, admin: SuperAdmin,
                        db: Annotated[Session, Depends(get_db)]):
    return TaskChainResponse(gatewayId=str(organization_id),
                             tasks=[TaskChainEntry(**t) for t in
                                    svc.get_org_model_config(db, organization_id=organization_id)])


@router.put("/organization/{organization_id}/tasks")
def set_org_task_config(organization_id: uuid.UUID, request: SetOrgTaskConfigRequest,
                        admin: SuperAdmin, db: Annotated[Session, Depends(get_db)]):
    def _uuid_or_none(v: str | None) -> uuid.UUID | None:
        return uuid.UUID(v) if v else None
    svc.set_org_model_config(
        db, actor_id=admin.id, organization_id=organization_id, task=request.task,
        primary_model_id=uuid.UUID(request.primaryModelId),
        fallback1_model_id=_uuid_or_none(request.fallback1ModelId),
        fallback2_model_id=_uuid_or_none(request.fallback2ModelId))
    return {"task": request.task, "message": "Org task chain saved"}


@router.delete("/organization/{organization_id}/tasks/{task}")
def delete_org_task_config(organization_id: uuid.UUID, task: str, admin: SuperAdmin,
                           db: Annotated[Session, Depends(get_db)]):
    removed = svc.delete_org_model_config(db, organization_id=organization_id, task=task)
    return {"removed": removed, "message": "Org override removed — global chain applies"}
