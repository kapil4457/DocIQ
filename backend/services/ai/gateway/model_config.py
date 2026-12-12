"""Gateway-centric AI model configuration service.

Authority: the PLATFORM super admin manages everything — gateways (base_url +
API key, Fernet-encrypted), their model catalogs + prices, per-gateway task
chains, and per-org gateway selection. Org admins never touch model config.

Resolution for one model call (org, task):
  1. org's task chain (per-org config — models may come from ANY gateway,
     so cross-gateway fallback happens naturally)
  2. global chain from the active default gateway's database catalog

All gateways are OpenAI-compatible (one generic adapter, `openai_compat`),
so the calling code never changes — adding a gateway is data.
Query embedding uses the code-configured model in services/ai/config.py; it
does not use this catalog for model selection.

Caching: chains resolve per call; a 30s TTL cache keeps it off the hot path
while making admin changes effective within a minute. Multi-instance safe
(everything reads the same DB).
"""

from __future__ import annotations

import logging
import time
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.exception_handler import AppError, BadRequestError, NotFoundError
from database.models.ai_model_config import (
    AiGatewayRegistry,
    AiModelCatalog,
    AiModelPrice,
    AiOrgModelConfig,
)

logger = logging.getLogger("app.ai.gateway.model_config")

MAPPABLE_TASKS = ("generation", "routing", "light")
_CACHE_TTL_SECONDS = 30.0
_cache: dict[str, tuple[float, list[dict]]] = {}


class ModelConfigError(AppError):
    status_code = 400
    default_detail = "Invalid model configuration"


# --- gateways ----------------------------------------------------------------

def list_gateways(db: Session) -> list[dict]:
    rows = db.execute(
        select(AiGatewayRegistry).order_by(AiGatewayRegistry.name)
    ).scalars().all()
    return [_gateway_dict(r) for r in rows]


def _gateway_dict(r: AiGatewayRegistry) -> dict:
    from core.secret_box import mask_secret

    return {
        "id": str(r.id), "name": r.name, "displayName": r.display_name,
        "baseUrl": r.base_url, "isDefault": r.is_default, "active": r.active,
        "hasApiKey": r.api_key_encrypted is not None,
        "apiKeyMasked": mask_secret(r.api_key_encrypted) if r.api_key_encrypted else None,
    }


def _demote_other_defaults(db: Session, keep_name: str, actor_id: uuid.UUID) -> None:
    """Demote every default gateway other than `keep_name` with an IMMEDIATE
    UPDATE. This must hit the database before a promoted/created default
    row is flushed — SQLAlchemy does not guarantee UPDATE-before-INSERT
    ordering within one mapper flush, and the partial unique index
    (uq_ai_gateway_registry_single_default) rejects the transaction if the
    old default is still TRUE at that moment."""
    from sqlalchemy import update as sql_update

    db.execute(
        sql_update(AiGatewayRegistry)
        .where(
            AiGatewayRegistry.is_default == True,  # noqa: E712
            AiGatewayRegistry.name != keep_name,
        )
        .values(is_default=False, modifiedBy=actor_id)
    )


def upsert_gateway(db: Session, *, actor_id: uuid.UUID, name: str, display_name: str,
                   base_url: str | None = None, api_key_plain: str | None = None,
                   is_default: bool = False, active: bool | None = None) -> AiGatewayRegistry:
    """Create or update a gateway. `api_key_plain` is stored Fernet-encrypted
    (same scheme as MCP credentials); omit to keep the stored key."""
    from services.mcp_service import _encrypt_header_value
    name = name.strip().lower()
    if not name.replace("-", "").replace("_", "").isalnum():
        raise BadRequestError("Gateway name must be alphanumeric with - or _")
    row = db.execute(select(AiGatewayRegistry).where(AiGatewayRegistry.name == name)).scalar_one_or_none()
    if row is None:
        if active is False and is_default:
            raise BadRequestError("An inactive gateway cannot be the default")
        # Single-default invariant: creating a default gateway demotes every
        # other default in the SAME transaction — the previous create path
        # left multiple defaults behind and runtime resolution ("the"
        # default) then depended on row order. A partial unique index
        # (db_engine) backstops this at the database level.
        if is_default:
            _demote_other_defaults(db, name, actor_id)
        row = AiGatewayRegistry(name=name, display_name=display_name, base_url=base_url,
                                is_default=is_default,
                                active=active if active is not None else True,
                                createdBy=actor_id, modifiedBy=actor_id)
        db.add(row)
        db.flush()
    else:
        row.display_name = display_name
        if base_url is not None:
            row.base_url = base_url
        if is_default:
            # only one default gateway — demote FIRST (immediate SQL), then
            # promote this row, so the unique index never sees two defaults.
            _demote_other_defaults(db, name, actor_id)
            row.is_default = True
        if active is not None:
            row.active = active
            if not active:
                row.is_default = False
        row.modifiedBy = actor_id
    # Invalidate the gateway adapter cache in policy.py so the next call
    # rebuilds the adapter with the updated key/URL.
    from services.ai.gateway.policy import _db_gateway_cache, invalidate_gateway_resolution
    _db_gateway_cache.pop(name, None)
    invalidate_gateway_resolution(name)
    _cache.clear()
    if api_key_plain:
        row.api_key_encrypted = _encrypt_header_value(api_key_plain)
    db.commit()
    return row


def get_default_gateway(db: Session) -> AiGatewayRegistry:
    row = db.execute(select(AiGatewayRegistry).where(
        AiGatewayRegistry.is_default == True,  # noqa: E712
        AiGatewayRegistry.active == True,  # noqa: E712
    )).scalars().first()
    if row is None:
        raise AppError("No default gateway configured — seed the gateway registry first")
    return row


def seed_default_gateway(db: Session, *, actor_id: uuid.UUID) -> AiGatewayRegistry:
    """Seed the default gateway catalog; credentials are added in the admin UI."""
    row = db.execute(select(AiGatewayRegistry).where(AiGatewayRegistry.name == "nebius")).scalar_one_or_none()
    if row is None:
        row = AiGatewayRegistry(name="nebius", display_name="Nebius", base_url=None,
                                is_default=True)
        db.add(row)
        db.flush()
    # Seed models under this gateway (idempotent).
    models = [
        ("Qwen/Qwen3-30B-A3B-Instruct-2507", "Qwen3-30B-A3B-Instruct", "chat", True, 0.10, 0.30),
        ("openai/gpt-oss-120b", "GPT-OSS-120B", "chat", True, 0.15, 0.60),
        ("zai-org/GLM-5.3-Flash", "GLM-5.3-Flash", "chat", True, 0.15, 0.50),
        ("google/gemma-3-27b-it", "Gemma-3-27B", "chat", False, 0.10, 0.30),
    ]
    for model, display, modality, allowed, inp, outp in models:
        existing = db.execute(
            select(AiModelCatalog).where(AiModelCatalog.gateway_id == row.id,
                                         AiModelCatalog.model == model)
        ).scalar_one_or_none()
        if existing is None:
            existing = AiModelCatalog(gateway_id=row.id, model=model, display_name=display,
                                      modality=modality, allowed=allowed,
                                      input_per_m=inp, output_per_m=outp)
            db.add(existing)
            db.flush()
        db.add(AiModelPrice(model_id=existing.id, input_per_m=inp, output_per_m=outp,
                            changed_by=actor_id))
    db.commit()
    return row


# --- models + prices ---------------------------------------------------------

def list_models(db: Session, *, gateway_id: uuid.UUID | None = None,
                only_allowed: bool = False,
                include_inactive: bool = False) -> list[dict]:
    stmt = select(AiModelCatalog)
    if not include_inactive:
        stmt = stmt.where(AiModelCatalog.active == True)  # noqa: E712
    if gateway_id is not None:
        stmt = stmt.where(AiModelCatalog.gateway_id == gateway_id)
    if only_allowed:
        stmt = stmt.where(AiModelCatalog.allowed == True)  # noqa: E712
    rows = db.execute(stmt.order_by(AiModelCatalog.display_name)).scalars().all()
    return [_model_dict(r) for r in rows]


def _model_dict(r: AiModelCatalog) -> dict:
    return {
        "id": str(r.id), "gatewayId": str(r.gateway_id), "model": r.model,
        "displayName": r.display_name, "modality": r.modality, "allowed": r.allowed,
        "active": r.active,
        "inputPerM": float(r.input_per_m) if r.input_per_m is not None else None,
        "outputPerM": float(r.output_per_m) if r.output_per_m is not None else None,
    }


def upsert_model(db: Session, *, actor_id: uuid.UUID, gateway_id: uuid.UUID, model: str,
                 display_name: str, modality: str, input_per_m: float, output_per_m: float,
                 allowed: bool = True) -> AiModelCatalog:
    if modality not in ("chat", "embedding"):
        raise BadRequestError("modality must be 'chat' or 'embedding'")
    row = db.execute(select(AiModelCatalog).where(AiModelCatalog.gateway_id == gateway_id,
                                                  AiModelCatalog.model == model)).scalar_one_or_none()
    if row is None:
        row = AiModelCatalog(gateway_id=gateway_id, model=model, display_name=display_name,
                             modality=modality, allowed=allowed,
                             input_per_m=input_per_m, output_per_m=output_per_m)
        db.add(row)
        db.flush()
    else:
        row.display_name = display_name
        row.allowed = allowed
        row.active = True
        row.input_per_m = input_per_m
        row.output_per_m = output_per_m
    db.add(AiModelPrice(model_id=row.id, input_per_m=input_per_m,
                        output_per_m=output_per_m, changed_by=actor_id))
    db.commit()
    _invalidate_gateway(gateway_id)
    return row


def update_model(db: Session, *, actor_id: uuid.UUID, gateway_id: uuid.UUID,
                 model_id: uuid.UUID, model: str, display_name: str,
                 modality: str, input_per_m: float, output_per_m: float,
                 allowed: bool, active: bool) -> AiModelCatalog:
    if modality not in ("chat", "embedding"):
        raise BadRequestError("modality must be 'chat' or 'embedding'")
    row = db.get(AiModelCatalog, model_id)
    if row is None or row.gateway_id != gateway_id:
        raise NotFoundError("Unknown model for gateway")

    model = model.strip()
    display_name = display_name.strip()
    if not model or not display_name:
        raise BadRequestError("Model ID and display name are required")
    duplicate = db.execute(select(AiModelCatalog.id).where(
        AiModelCatalog.gateway_id == gateway_id,
        AiModelCatalog.model == model,
        AiModelCatalog.id != model_id,
    )).scalar_one_or_none()
    if duplicate is not None:
        raise BadRequestError("A model with this ID already exists under the gateway")

    if modality == "embedding" and row.modality == "chat" and _model_is_referenced(db, model_id):
        raise BadRequestError(
            "A model used by an organization task chain must remain a chat model")

    prices_changed = (
        row.input_per_m is None or row.output_per_m is None
        or float(row.input_per_m) != input_per_m
        or float(row.output_per_m) != output_per_m
    )
    row.model = model
    row.display_name = display_name
    row.modality = modality
    row.input_per_m = input_per_m
    row.output_per_m = output_per_m
    row.allowed = allowed
    row.active = active
    if prices_changed:
        db.add(AiModelPrice(
            model_id=row.id,
            input_per_m=input_per_m,
            output_per_m=output_per_m,
            changed_by=actor_id,
        ))
    db.commit()
    _invalidate_gateway(gateway_id)
    return row


def delete_model(db: Session, *, gateway_id: uuid.UUID, model_id: uuid.UUID) -> bool:
    row = db.get(AiModelCatalog, model_id)
    if row is None or row.gateway_id != gateway_id:
        return False
    if _model_is_referenced(db, model_id):
        raise BadRequestError(
            "Model is used by an organization task chain; replace or remove that chain first")
    db.delete(row)
    db.commit()
    _invalidate_gateway(gateway_id)
    return True


def _model_is_referenced(db: Session, model_id: uuid.UUID) -> bool:
    return db.execute(select(AiOrgModelConfig.id).where(
        (AiOrgModelConfig.primary_model_id == model_id)
        | (AiOrgModelConfig.fallback1_model_id == model_id)
        | (AiOrgModelConfig.fallback2_model_id == model_id)
    ).limit(1)).scalar_one_or_none() is not None


def delete_gateway(db: Session, *, gateway_id: uuid.UUID) -> bool:
    """Remove a gateway and cascade its models. Blocked when org configs
    reference its models, or when it is the last remaining gateway."""
    row = db.get(AiGatewayRegistry, gateway_id)
    if row is None:
        return False
    from sqlalchemy import func
    remaining = db.execute(select(func.count()).select_from(AiGatewayRegistry)).scalar() or 0
    if remaining <= 1:
        raise BadRequestError("Cannot delete the last gateway")
    try:
        db.delete(row)  # models CASCADE; org-config FKs are RESTRICT
        db.commit()
    except Exception as exc:  # noqa: BLE001 — referenced by org configs
        db.rollback()
        raise BadRequestError(
            "Gateway is referenced by organization model configs — remove those overrides first")
    from services.ai.gateway.policy import _db_gateway_cache, invalidate_gateway_resolution
    _db_gateway_cache.pop(row.name, None)
    invalidate_gateway_resolution(row.name)
    _cache.clear()
    return True


def set_model_allowed(db: Session, *, model_id: uuid.UUID, allowed: bool) -> AiModelCatalog:
    row = db.get(AiModelCatalog, model_id)
    if row is None:
        raise AppError("Unknown model")
    row.allowed = allowed
    db.commit()
    _invalidate_gateway(row.gateway_id)
    return row


# --- resolution with TTL cache (used by PolicyGateway) -------------------------

def get_org_model_config(db: Session, *, organization_id: uuid.UUID) -> list[dict]:
    """The org's effective chains: explicit per-org rows merged with the
    global default pool. Chain entries carry their gateway for adapter lookup."""
    rows = db.execute(
        select(AiOrgModelConfig).where(AiOrgModelConfig.organization_id == organization_id)
    ).scalars().all()
    by_task = {r.task: r for r in rows}
    out = []
    for task in MAPPABLE_TASKS:
        r = by_task.get(task)
        if r is None:
            out.append({"task": task, "source": "global",
                        "chain": _global_chain(task)})
            continue
        models = [db.get(AiModelCatalog, mid) for mid in
                  (r.primary_model_id, r.fallback1_model_id, r.fallback2_model_id)]
        out.append({"task": task, "source": "org",
                    "chain": [_model_dict(m) | {"gatewayName": _gateway_name(db, m.gateway_id)} if m else None
                              for m in models]})
    return out


def _gateway_name(db: Session, gateway_id: uuid.UUID) -> str | None:
    gw = db.get(AiGatewayRegistry, gateway_id)
    return gw.name if gw else None


def set_org_model_config(db: Session, *, actor_id: uuid.UUID, organization_id: uuid.UUID,
                         task: str, primary_model_id: uuid.UUID,
                         fallback1_model_id: uuid.UUID | None,
                         fallback2_model_id: uuid.UUID | None) -> AiOrgModelConfig:
    """Platform super admin sets one task's chain for one org. Models may come
    from ANY configured gateway (cross-gateway fallback by construction)."""
    if task not in MAPPABLE_TASKS:
        raise BadRequestError(f"task must be one of {MAPPABLE_TASKS}")
    model_ids = [mid for mid in (primary_model_id, fallback1_model_id, fallback2_model_id)
                 if mid is not None]
    models = [db.get(AiModelCatalog, mid) for mid in model_ids]
    if any(m is None for m in models):
        raise BadRequestError("Unknown model id in chain")
    if any(not m.allowed or not m.active for m in models):
        raise BadRequestError("Only allowed, active models may be mapped")
    if any(m.modality != "chat" for m in models):
        raise BadRequestError("Only chat models may map to generation tasks")
    if len({m.model for m in models}) != len(models):
        raise ModelConfigError("Duplicate model in chain — layers must be distinct")
    row = db.execute(select(AiOrgModelConfig).where(
        AiOrgModelConfig.organization_id == organization_id,
        AiOrgModelConfig.task == task)).scalar_one_or_none()
    if row is None:
        row = AiOrgModelConfig(organization_id=organization_id, task=task,
                               primary_model_id=primary_model_id,
                               fallback1_model_id=fallback1_model_id,
                               fallback2_model_id=fallback2_model_id,
                               createdBy=actor_id, modifiedBy=actor_id)
        db.add(row)
    else:
        row.primary_model_id = primary_model_id
        row.fallback1_model_id = fallback1_model_id
        row.fallback2_model_id = fallback2_model_id
        row.modifiedBy = actor_id
    db.commit()
    _invalidate(organization_id)
    return row


def delete_org_model_config(db: Session, *, organization_id: uuid.UUID, task: str) -> bool:
    """Remove an org override → the org falls back to the global chain."""
    row = db.execute(select(AiOrgModelConfig).where(
        AiOrgModelConfig.organization_id == organization_id,
        AiOrgModelConfig.task == task)).scalar_one_or_none()
    if row is None:
        return False
    db.delete(row)
    db.commit()
    _invalidate(organization_id)
    return True


def resolve_for_org(organization_id: uuid.UUID | None, task: str) -> list[dict]:
    """The (gateway, provider, model) candidate chain for one call:
    org task config → global pool. Never raises."""
    if organization_id is None or task not in MAPPABLE_TASKS:
        return _global_chain(task)
    cache_key = f"{organization_id}:{task}"
    cached = _cache.get(cache_key)
    if cached and time.monotonic() - cached[0] < _CACHE_TTL_SECONDS:
        return cached[1]
    try:
        from database.db_engine import SessionLocal
        db = SessionLocal()
        try:
            row = db.execute(select(AiOrgModelConfig).where(
                AiOrgModelConfig.organization_id == organization_id,
                AiOrgModelConfig.task == task)).scalar_one_or_none()
            if row is None:
                return _global_chain(task)
            models = [db.get(AiModelCatalog, mid) for mid in
                      (row.primary_model_id, row.fallback1_model_id, row.fallback2_model_id)]
            chain = []
            for model in models:
                if (model is None or not model.active or not model.allowed
                        or model.modality != "chat"):
                    continue
                gateway = db.get(AiGatewayRegistry, model.gateway_id)
                if gateway is not None and gateway.active:
                    chain.append({
                        "gateway": gateway.name,
                        "provider": gateway.name,
                        "model": model.model,
                    })
            result = chain if chain else _global_chain(task)
        finally:
            db.close()
    except Exception as exc:  # noqa: BLE001 — config failure never breaks a turn
        logger.warning("Org model config lookup failed (using global chain): %s", exc)
        return _global_chain(task)
    _cache[cache_key] = (time.monotonic(), result)
    return result


def _global_chain(task: str) -> list[dict]:
    if task not in ("generation", "routing", "light"):
        return []
    try:
        from database.db_engine import SessionLocal
        db = SessionLocal()
        try:
            rows = db.execute(
                select(AiModelCatalog.model, AiGatewayRegistry.name)
                .join(AiGatewayRegistry, AiGatewayRegistry.id == AiModelCatalog.gateway_id)
                .where(
                    AiGatewayRegistry.is_default == True,  # noqa: E712
                    AiGatewayRegistry.active == True,  # noqa: E712
                    AiModelCatalog.active == True,  # noqa: E712
                    AiModelCatalog.allowed == True,  # noqa: E712
                    AiModelCatalog.modality == "chat",
                )
                .order_by(AiModelCatalog.created_at, AiModelCatalog.model)
            ).all()
        finally:
            db.close()
    except Exception as exc:  # noqa: BLE001 — configuration failures must not select unconfigured models
        logger.error("Default model catalog unavailable: %s", exc)
        return []

    return [
        {"gateway": gateway_name, "provider": gateway_name, "model": model}
        for model, gateway_name in rows[:3]
    ]


def _invalidate(organization_id: uuid.UUID) -> None:
    for key in list(_cache):
        if key.startswith(f"{organization_id}:"):
            _cache.pop(key, None)


def _invalidate_gateway(gateway_id: uuid.UUID) -> None:
    # Gateway and catalog changes can affect every organization's chain.
    _cache.clear()
    from services.ai.credits.pricing import invalidate_price_cache
    invalidate_price_cache()
