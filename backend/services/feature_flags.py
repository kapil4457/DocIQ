"""Ordered rollout flags with canary buckets and instant kill switches.

Every behaviour-changing capability sits behind a named flag so a rollout
can be canaried per tenant and reversed without a deploy:

    scope_v2 -> turn_context_v2 -> tools_v2 -> structured_outputs_v2
             -> cache_v2 -> batched_execution_v2

Resolution order (first match wins):

1. kill switch  ``FEATURE_<NAME>_KILL_SWITCH=true``  -> disabled
2. explicit     ``FEATURE_<NAME>=true|false``
3. canary pct   ``FEATURE_<NAME>_CANARY_PERCENT=0..100`` — deterministic
   bucket from the tenant id, so a tenant stays in or out consistently
4. shadow mode  ``FEATURE_<NAME>_SHADOW=true`` — enabled for reads/shadow
   evaluation but reported separately in the rollout snapshot
5. registry default (all currently shipped capabilities default enabled;
   setting a default off is a one-line rollback)

``is_enabled`` is deliberately cheap (env reads + a hash) because it sits
on hot paths; rollout state is snapshotted at startup/readiness instead of
threading flag values through every call.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass

logger = logging.getLogger("app.services.feature_flags")

FLAG_SCOPE = "scope_v2"
FLAG_TURN_CONTEXT = "turn_context_v2"
FLAG_TOOLS = "tools_v2"
FLAG_STRUCTURED_OUTPUTS = "structured_outputs_v2"
FLAG_CACHE = "cache_v2"
FLAG_BATCHED_EXECUTION = "batched_execution_v2"

ROLLOUT_ORDER = (
    FLAG_SCOPE,
    FLAG_TURN_CONTEXT,
    FLAG_TOOLS,
    FLAG_STRUCTURED_OUTPUTS,
    FLAG_CACHE,
    FLAG_BATCHED_EXECUTION,
)


@dataclass(frozen=True)
class FlagDefinition:
    name: str
    default_enabled: bool = True
    description: str = ""


FLAG_REGISTRY: dict[str, FlagDefinition] = {
    FLAG_SCOPE: FlagDefinition(FLAG_SCOPE, True, "server-resolved tenancy scope on every chat path"),
    FLAG_TURN_CONTEXT: FlagDefinition(FLAG_TURN_CONTEXT, True, "turn identity, lifecycle and absolute deadlines"),
    FLAG_TOOLS: FlagDefinition(FLAG_TOOLS, True, "deterministic typed tool execution boundary"),
    FLAG_STRUCTURED_OUTPUTS: FlagDefinition(FLAG_STRUCTURED_OUTPUTS, True, "native structured model I/O contracts"),
    FLAG_CACHE: FlagDefinition(FLAG_CACHE, True, "context-keyed semantic cache with per-signal retrieval"),
    FLAG_BATCHED_EXECUTION: FlagDefinition(FLAG_BATCHED_EXECUTION, True, "batched embeddings and call reduction"),
}


def _env_name(flag: str) -> str:
    return f"FEATURE_{flag.upper()}"


def _truthy(raw: str | None) -> bool | None:
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off", ""):
        return False
    return None


def order_index(flag: str) -> int:
    try:
        return ROLLOUT_ORDER.index(flag)
    except ValueError:
        return len(ROLLOUT_ORDER)


def bucket_for(flag: str, tenant_id: object) -> int:
    """Stable 0..99 bucket for canary decisions."""
    material = f"{flag}:{tenant_id}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return int.from_bytes(digest[:4], "big") % 100


def is_enabled(flag: str, *, tenant_id: object = None) -> bool:
    definition = FLAG_REGISTRY.get(flag)
    if definition is None:
        # Unknown flags fail closed: an unregistered capability must never
        # silently ship enabled.
        logger.warning("Unknown feature flag queried: %s", flag)
        return False

    kill_switch = _truthy(os.getenv(f"{_env_name(flag)}_KILL_SWITCH"))
    if kill_switch:
        return False

    explicit = _truthy(os.getenv(_env_name(flag)))
    if explicit is not None:
        return explicit

    canary_raw = os.getenv(f"{_env_name(flag)}_CANARY_PERCENT", "").strip()
    if canary_raw:
        try:
            percent = max(0, min(100, int(canary_raw)))
        except ValueError:
            percent = 100
        if tenant_id is None:
            return percent >= 100
        return bucket_for(flag, tenant_id) < percent

    if _truthy(os.getenv(f"{_env_name(flag)}_SHADOW")):
        return True

    return definition.default_enabled


def is_kill_switched(flag: str) -> bool:
    return bool(_truthy(os.getenv(f"{_env_name(flag)}_KILL_SWITCH")))


def is_shadow(flag: str) -> bool:
    return bool(_truthy(os.getenv(f"{_env_name(flag)}_SHADOW"))) and not is_kill_switched(flag)


def rollout_state(*, tenant_id: object = None) -> dict:
    """Snapshot for readiness/startup reporting (safe to expose)."""
    flags = {
        name: {
            "enabled": is_enabled(name, tenant_id=tenant_id),
            "killSwitched": is_kill_switched(name),
            "shadow": is_shadow(name),
            "order": order_index(name),
        }
        for name in ROLLOUT_ORDER
    }
    return {"flags": flags, "order": list(ROLLOUT_ORDER)}


def validate_rollout_order(enabled: set[str] | None = None) -> list[str]:
    """Guard: a later capability enabled while an earlier one is off is a
    rollout misconfiguration (e.g. cache_v2 without scope_v2). Returns the
    list of violations; empty means the enabled set is a valid prefix."""
    enabled = set(ROLLOUT_ORDER if enabled is None else enabled)
    violations: list[str] = []
    seen_disabled: str | None = None
    for name in ROLLOUT_ORDER:
        if name not in enabled:
            seen_disabled = name
        elif seen_disabled is not None:
            violations.append(
                f"{name} is enabled but earlier capability {seen_disabled} is disabled"
            )
    return violations


def rollback_plan(flag: str) -> list[str]:
    """Flags that must be disabled (in reverse order) to roll back ``flag``."""
    index = order_index(flag)
    return list(reversed(ROLLOUT_ORDER[index:]))
