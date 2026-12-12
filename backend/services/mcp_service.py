"""Per-user MCP (Model Context Protocol) configuration.

Step 1 (this module): storage + validation. Each user owns exactly one MCP
config — the industry-standard Claude-style shape:

    {
      "mcpServers": {
        "github": {"url": "https://mcp.example.com/github", "headers": {"Authorization": "..."}}
      }
    }

Only HTTP/SSE (remote) servers are accepted. stdio servers ({"command": ...})
spawn user-specified executables on the backend host — arbitrary code
execution in a multi-tenant service — and are rejected with a clear error.

Step 2 (separate module, services/mcp_gateway.py): a gateway that connects
to enabled servers, lists their tools, and surfaces them to the agentic loop.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import logging
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy.orm import Session

from database.models.user import User
from core.exception_handler import BadRequestError, NotFoundError

logger = logging.getLogger("app.services.mcp")

# Keyed singleflight for background catalogue syncs: at most one sync per
# USER is queued/running, and a repeated save coalesces onto it. A later
# save's changes are picked up when the running sync's own discovery runs;
# the next save simply reconciles again.
_SYNC_INFLIGHT: set[uuid.UUID] = set()
_SYNC_INFLIGHT_LOCK = threading.Lock()


def syncs_in_flight() -> int:
    with _SYNC_INFLIGHT_LOCK:
        return len(_SYNC_INFLIGHT)


def reset_sync_inflight() -> None:
    """Test/ops hook: forget in-flight markers (workers still finish)."""
    with _SYNC_INFLIGHT_LOCK:
        _SYNC_INFLIGHT.clear()

_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_MAX_SERVERS = 20
_MAX_JSON_CHARS = 32_000
_MAX_HEADERS = 10
_MAX_HEADER_VALUE_CHARS = 1_000

# --- Credential encryption at rest -------------------------------------------
# MCP header values (bearer tokens, API keys) are stored ENCRYPTED in
# users.mcp_config with envelope encryption (core/secret_box.py): a fresh
# data key per value, wrapped by a configured KEK/KMS key. Legacy v1 rows
# (Fernet derived from the JWT secret) still decrypt during the transition;
# read failures degrade to dropping the header, never crashing.
_ENC_PREFIX = "enc:v2:"


def _fernet():
    """Legacy Fernet helper kept for the v1 decrypt path and old callers."""
    from core.secret_box import legacy_fernet

    return legacy_fernet()


def _encrypt_header_value(value: str) -> str:
    from core.secret_box import encrypt_secret

    return encrypt_secret(value)


def _decrypt_header_value(value: str) -> str:
    if not isinstance(value, str):
        return value
    if not value.startswith(("enc:v1:", "enc:v2:")):
        # Legacy plaintext rows (pre-encryption) read as-is; they are
        # re-encrypted on the next save.
        return value
    from core.secret_box import decrypt_secret

    try:
        return decrypt_secret(value)
    except Exception:  # noqa: BLE001 — a bad credential drops the header
        logger.warning("MCP credential failed to decrypt (rotated key?) — dropping header")
        return ""


def _encrypt_config_headers(config_dict: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(config_dict))
    for definition in (out.get("mcpServers") or {}).values():
        headers = definition.get("headers")
        if isinstance(headers, dict):
            definition["headers"] = {
                k: _encrypt_header_value(v) for k, v in headers.items()
            }
    return out


def _decrypt_config_headers(config_dict: Any) -> Any:
    if not isinstance(config_dict, dict):
        return config_dict
    out = json.loads(json.dumps(config_dict))
    for definition in (out.get("mcpServers") or {}).values():
        headers = definition.get("headers")
        if isinstance(headers, dict):
            definition["headers"] = {
                k: _decrypt_header_value(v) for k, v in headers.items()
            }
    return out


@dataclass(frozen=True)
class McpServerSpec:
    """One validated remote MCP server from the user's config."""

    name: str
    url: str
    transport: str = "http"        # "http" (streamable) | "sse"
    headers: dict[str, str] = field(default_factory=dict)

    def sanitized(self) -> dict[str, Any]:
        """Config shape persisted to the DB — headers kept verbatim so the
        config round-trips exactly as the user wrote it."""
        return {
            "url": self.url,
            "transport": self.transport,
            **({"headers": self.headers} if self.headers else {}),
        }


@dataclass(frozen=True)
class McpConfig:
    servers: list[McpServerSpec]

    def sanitized(self) -> dict[str, Any]:
        return {"mcpServers": {s.name: s.sanitized() for s in self.servers}}

    @property
    def server_names(self) -> list[str]:
        return [s.name for s in self.servers]


def _fail(msg: str) -> None:
    raise BadRequestError(msg)


def parse_mcp_config(raw: str | dict[str, Any]) -> McpConfig:
    """Validate a user-supplied MCP config into McpConfig. Raises
    BadRequestError with an actionable message on any violation.

    Accepts a JSON string (from the settings textarea) or an already-parsed
    dict (from the API JSON body)."""
    if isinstance(raw, str):
        if not raw.strip():
            _fail("MCP config cannot be empty")
        if len(raw) > _MAX_JSON_CHARS:
            _fail(f"MCP config exceeds {_MAX_JSON_CHARS} characters")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            _fail(f"MCP config is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})")
    else:
        data = raw

    if not isinstance(data, dict):
        _fail("MCP config must be a JSON object")

    unknown_top = sorted(set(data.keys()) - {"mcpServers"})
    if unknown_top:
        _fail(f"Unknown top-level keys: {', '.join(unknown_top)}. Only 'mcpServers' is allowed.")

    servers_obj = data.get("mcpServers")
    if not isinstance(servers_obj, dict):
        _fail("'mcpServers' must be an object mapping server names to server definitions")
    if len(servers_obj) == 0:
        _fail("'mcpServers' must contain at least one server")
    if len(servers_obj) > _MAX_SERVERS:
        _fail(f"At most {_MAX_SERVERS} MCP servers are allowed (got {len(servers_obj)})")

    servers: list[McpServerSpec] = []
    for name, definition in servers_obj.items():
        if not isinstance(name, str) or not _SERVER_NAME_RE.match(name):
            _fail(
                f"Invalid server name {name!r}: use 1-64 characters, letters, "
                "numbers, dots, dashes or underscores, starting with a letter or number"
            )
        if not isinstance(definition, dict):
            _fail(f"Server {name!r} must be an object")
        if definition.get("command") is not None or definition.get("args") is not None:
            _fail(
                f"Server {name!r} uses a stdio transport (command/args). Only "
                "remote HTTP/SSE servers are supported in DocuSama."
            )
        url = definition.get("url")
        if not isinstance(url, str) or not url.strip():
            _fail(f"Server {name!r} must define a 'url'")
        url = url.strip()
        # HTTPS required — except explicit loopback (localhost/127.0.0.1/[::1]),
        # the documented DEV/evaluation exemption (MCP_ALLOW_LOOPBACK=true):
        # plaintext to loopback never leaves the machine, and the local eval
        # MCP mock server needs it.
        # Hostname must be parsed (urlsplit) and matched EXACTLY — a prefix
        # check would accept "http://localhost.attacker.example".
        try:
            parsed = urlsplit(url)
        except ValueError:
            parsed = None
        loopback_hosts = {"localhost", "127.0.0.1", "::1"}
        host = ((parsed.hostname or "") if parsed else "").lower().rstrip(".")
        allow_loopback = os.getenv("MCP_ALLOW_LOOPBACK", "").strip().lower() in ("1", "true", "yes")
        is_loopback = (
            parsed is not None
            and parsed.scheme == "http"
            and allow_loopback
            and (host in loopback_hosts or host.endswith(".localhost"))
        )
        if not url.lower().startswith("https://") and not is_loopback:
            _fail(
                f"Server {name!r}: 'url' must start with https:// "
                f"(got {url[:40]!r}) — plaintext http:// would expose auth headers "
                "(localhost/127.0.0.1 is the documented development exemption)"
            )

        transport = definition.get("transport", "http")
        if transport not in ("http", "sse"):
            _fail(
                f"Server {name!r}: 'transport' must be 'http' or 'sse' (got {transport!r})"
            )

        headers: dict[str, str] = {}
        raw_headers = definition.get("headers")
        if raw_headers is not None:
            if not isinstance(raw_headers, dict):
                _fail(f"Server {name!r}: 'headers' must be an object of string values")
            if len(raw_headers) > _MAX_HEADERS:
                _fail(f"Server {name!r}: at most {_MAX_HEADERS} headers are allowed")
            for hkey, hval in raw_headers.items():
                if not isinstance(hkey, str) or not hkey.strip():
                    _fail(f"Server {name!r}: header names must be non-empty strings")
                if not isinstance(hval, str):
                    _fail(f"Server {name!r}: header {hkey!r} must be a string")
                if len(hval) > _MAX_HEADER_VALUE_CHARS:
                    _fail(f"Server {name!r}: header {hkey!r} exceeds {_MAX_HEADER_VALUE_CHARS} characters")
                headers[hkey.strip()] = hval

        unknown = sorted(set(definition.keys()) - {"url", "transport", "headers"})
        if unknown:
            _fail(
                f"Server {name!r} has unsupported keys: {', '.join(unknown)}. "
                "Allowed: url, transport, headers."
            )

        servers.append(McpServerSpec(name=name, url=url, transport=transport, headers=headers))

    if len({s.name.lower() for s in servers}) != len(servers):
        _fail("Duplicate server names are not allowed")

    return McpConfig(servers=servers)


def get_mcp_settings(db: Session, user: User) -> dict[str, Any]:
    """Read the user's MCP config + enabled flag. Header values are DECRYPTED
    here so the settings textarea round-trips the credentials the user saved."""
    return {"config": _decrypt_config_headers(user.mcp_config), "enabled": bool(user.mcp_enabled), "tool_calling": bool(user.tool_calling_enabled)}


def save_mcp_config(db: Session, user: User, raw: str | dict[str, Any]) -> dict[str, Any]:
    """Validate and persist the user's single MCP config. Enabled state is
    preserved; an empty/null config clears the stored one (and disables)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        user.mcp_config = None
        user.mcp_enabled = False
        db.commit()
        return get_mcp_settings(db, user)

    if isinstance(raw, dict) and not raw:
        user.mcp_config = None
        user.mcp_enabled = False
        db.commit()
        return get_mcp_settings(db, user)

    parsed = parse_mcp_config(raw)
    # Headers (bearer tokens, API keys) are encrypted before persistence —
    # the DB never stores credential plaintext.
    user.mcp_config = _encrypt_config_headers(parsed.sanitized())
    db.commit()
    synced = True
    if user.mcp_config and user.tool_calling_enabled:
        # Off the request path: discovery + embedding can take seconds, so
        # one keyed background job per user reconciles the catalogue. The
        # save returns immediately; the NEXT save picks up any failure.
        synced = schedule_tool_embedding_sync(user.id)
    return {**get_mcp_settings(db, user), "embeddings_synced": synced}


def schedule_tool_embedding_sync(user_id: uuid.UUID) -> bool:
    """Queue one background catalogue sync for `user_id`.

    Returns True when a job was started (or one is already in flight —
    callers coalesce). The worker owns its OWN session: the request session
    is never used from another thread.
    """
    with _SYNC_INFLIGHT_LOCK:
        if user_id in _SYNC_INFLIGHT:
            return True
        _SYNC_INFLIGHT.add(user_id)

    # Tenant attribution for the background embedding call (no turn
    # deadline/cancellation — the request is already gone).
    from services.ai.gateway import context as ai_context

    parent = ai_context.get_ai_request_context()
    background_ctx = (
        ai_context.AiRequestContext(
            organization_id=parent.organization_id,
            user_id=parent.user_id,
            conversation_id=parent.conversation_id,
            turn_id=parent.turn_id,
        )
        if parent is not None
        else None
    )

    def _run() -> None:
        try:
            if background_ctx is not None:
                ai_context.set_ai_request_context(background_ctx)
            from database.db_engine import SessionLocal

            db = SessionLocal()
            try:
                owner = db.get(User, user_id)
                if owner is not None:
                    sync_user_tool_embeddings(db, owner)
            finally:
                db.close()
        except Exception:  # noqa: BLE001 — background work is best-effort
            logger.warning(
                "Background MCP tool-embedding sync failed for user %s",
                user_id, exc_info=True,
            )
        finally:
            ai_context.clear_ai_request_context()
            with _SYNC_INFLIGHT_LOCK:
                _SYNC_INFLIGHT.discard(user_id)

    threading.Thread(
        target=_run, name=f"mcp-embedding-sync-{user_id}", daemon=True,
    ).start()
    return True


def sync_user_tool_embeddings(db: Session, user: User) -> bool:
    """SHA-diff sync of the persistent MCP tool embeddings for one user.

    Stages (each already maximal for its dependency chain):
      1. Catalogue discovery — build_mcp_bridge connects to all servers in
         PARALLEL (internal ThreadPoolExecutor); the catalogue cache makes
         repeat saves near-instant.
      2. Diff — per-tool description SHA vs stored rows: new/changed tools
         embed in ONE batch call (embedding depends on discovery's output,
         so it cannot start before stage 1 completes).
      3. Persist — upsert deltas, prune removed tools/servers, prune rows
         under a stale model name.

    Completeness gates (never prune against a partial catalogue, never
    report success for a partial or failed sync):
      - any per-server discovery failure -> the sync is skipped entirely;
        rows stay at their previous state and False is returned;
      - a catalogue that stopped at the tool cap -> deltas are embedded
        but pruning is disabled and False is returned.

    Best-effort: failures are logged and leave previous rows intact.
    Returns True ONLY when the sync completed cleanly (including
    'nothing to do')."""
    from services.mcp_tool_embeddings import sync_tool_embeddings
    from services.mcp_gateway import build_mcp_bridge
    from services.ai.config import get_ai_config
    from services.ai.gateways.registry import build_generation_gateway

    try:
        config = get_active_mcp_config(user)
        if config is None:
            return True  # nothing configured — vacuously synced
        ai_config = get_ai_config()
        gateway = build_generation_gateway()
        bridge = build_mcp_bridge(
            config,
            connect_timeout=ai_config.mcp_connect_timeout,
            tool_timeout=ai_config.mcp_tool_timeout,
            max_tools=ai_config.mcp_max_tools,
            policy=ai_config.mcp_tool_policy,
            cache_key=str(user.id),
            read_only_tool_allowlist=ai_config.mcp_read_only_tool_allowlist,
            read_only_unannotated_tool_allowlist=(
                ai_config.mcp_read_only_unannotated_tool_allowlist
            ),
            catalog_ttl_seconds=ai_config.mcp_catalog_ttl_seconds,
        )
        try:
            if bridge.failures:
                # PARTIAL discovery: at least one configured server could not
                # be reached, so the catalogue cannot prove which stored rows
                # are gone. Embed nothing, prune nothing, report failure.
                logger.warning(
                    "MCP tool-embedding sync skipped for user %s — incomplete "
                    "catalogue (failed servers: %s)",
                    user.id, "; ".join(bridge.failures),
                )
                return False
            # bridge.entries carry FULL descriptions + openai_name —
            # routing_catalog() truncates descriptions to 160 chars, which
            # would make stored SHAs mismatch the runtime's full-text hashes.
            active_servers = {spec.name for spec in config.servers}
            entries = [e for e in bridge.entries if e.get("server") in active_servers]
            embed_batch_fn = (
                lambda texts: gateway.embed_batch(
                    texts, model=None,
                    timeout=ai_config.embedding_timeout,
                    dimensions=ai_config.embedding_dimensions,
                )
            )
            embed_fn = (
                lambda text: gateway.embed_query(
                    text, model=None,
                    timeout=ai_config.embedding_timeout,
                    dimensions=ai_config.embedding_dimensions,
                )
            )
            outcome = sync_tool_embeddings(
                db,
                user_id=user.id,
                entries=entries,
                embed_fn=embed_fn,
                embed_batch_fn=embed_batch_fn,
                model_name=ai_config.embedding_model,
                active_servers=active_servers,
                prune_allowed=not getattr(bridge, "catalog_truncated", False),
            )
            if not outcome.ok:
                logger.warning(
                    "MCP tool-embedding sync did not complete for user %s: %s",
                    user.id, outcome.error,
                )
            elif not outcome.pruned_allowed:
                logger.warning(
                    "MCP tool-embedding sync for user %s ran without pruning "
                    "(catalogue stopped at the tool cap); re-save once the "
                    "catalogue is complete to reconcile removals",
                    user.id,
                )
            # A sync that ran against a PARTIAL catalogue is not a successful
            # sync: embeddings were refreshed but removals could not be
            # reconciled, so the saved settings must not report success.
            return outcome.ok and outcome.pruned_allowed
        finally:
            bridge.close()
    except Exception:  # noqa: BLE001 — best-effort; embeddings stay at previous state
        logger.warning("MCP tool-embedding sync failed for user %s", user.id, exc_info=True)
        return False


def set_tool_calling(db: Session, user: User, enabled: bool) -> dict[str, Any]:
    """THE single toggle (settings page): ON = the agentic tool loop with the
    user's MCP integrations; OFF = the fast retrieval→generate pipeline with
    no tool exposure. `mcp_enabled` follows this flag (kept as a column for
    audit/history) — flipping NEVER touches MCP tool embeddings (they belong
    to the catalogue, not the mode), so it is free and instant."""
    user.tool_calling_enabled = bool(enabled)
    user.mcp_enabled = bool(enabled) and user.mcp_config is not None
    db.commit()
    return {**get_mcp_settings(db, user), "tool_calling": bool(user.tool_calling_enabled)}


def get_active_mcp_config(user: User) -> McpConfig | None:
    """Runtime accessor for the agent loop: the user's parsed config, or None
    when MCP is disabled/unconfigured. Stored header values are decrypted
    first; the decrypted dict is re-validated (it was validated at save time,
    so failures here are logged, not surfaced — a corrupt row must not break
    the chat turn)."""
    if not user.mcp_enabled or not user.mcp_config:
        return None
    try:
        return parse_mcp_config(_decrypt_config_headers(user.mcp_config))
    except Exception as exc:  # noqa: BLE001 — degrade, never break the turn
        logger.warning("Stored MCP config for user %s failed re-validation: %s", user.id, exc)
        return None
