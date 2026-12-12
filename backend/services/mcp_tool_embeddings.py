"""Persistent embedding management for the user's MCP tool catalogue.

Contract (explicitly NOT a cache — see database/models/mcp_tool_embedding.py):
- Rows are written when the user saves/enables their MCP configuration and
  stay as-is. No TTL, no expiry, no periodic sync.
- Reconciliation is user-actioned only: `sync_tool_embeddings` runs a
  SHA-diff per server — new/changed tools embedded (one batch per sync),
  removed tools pruned — and updates nothing else.
- Request time never writes here and never embeds: the semantic tool
  fallback is a pure DB read (`load_tool_embeddings`).

The sync is best-effort: failures are logged and leave the previous rows
intact (stale-but-valid embeddings are strictly better than none). The
returned ``EmbeddingSyncOutcome`` reports the REAL result — a sync whose
embedding call failed, whose vectors were malformed, or whose commit
failed is NOT successful, and a caller holding a partial catalogue must
pass ``prune_allowed=False`` so rows for tools it simply never saw are
never deleted.
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from database.models.mcp_tool_embedding import McpToolEmbedding

logger = logging.getLogger("app.mcp.tool_embeddings")

# One sync per USER at a time. Different users' catalogues are independent,
# so a global lock needlessly serialized every save across the process.
_SYNC_LOCKS: dict[uuid.UUID, threading.Lock] = {}
_SYNC_LOCKS_GUARD = threading.Lock()


def _sync_lock_for(user_id: uuid.UUID) -> threading.Lock:
    with _SYNC_LOCKS_GUARD:
        lock = _SYNC_LOCKS.get(user_id)
        if lock is None:
            lock = threading.Lock()
            _SYNC_LOCKS[user_id] = lock
        return lock

# A returned batch must carry exactly one vector per text, every vector
# non-empty, finite and dimensionally consistent — anything else is a
# failed sync (rows stay at their previous state), never a partial write.
_MAX_VECTOR_DIMENSION = 16_384


@dataclass(frozen=True)
class EmbeddingSyncOutcome:
    """Real result of one catalogue sync, for logging and reporting."""

    ok: bool
    embedded: int = 0
    unchanged: int = 0
    pruned: int = 0
    pruned_allowed: bool = True
    error: str | None = None
    counters: dict[str, int] = field(default_factory=dict)

    def as_counters(self) -> dict[str, int]:
        return dict(self.counters)


def _sha_of(entry: dict[str, Any]) -> str:
    return hashlib.sha256(
        f"{entry['tool']}: {entry['description']}".encode("utf-8")
    ).hexdigest()


def load_tool_embeddings(
    db: Session,
    *,
    user_id: uuid.UUID,
    model_name: str,
) -> dict[str, list[float]]:
    """Request-path reader: openai_name -> embedding vector, for the given
    embedding model only (a model change means every row is stale and must
    be re-synced, never mixed)."""
    rows = db.execute(
        select(McpToolEmbedding.openai_name, McpToolEmbedding.embedding).where(
            McpToolEmbedding.userId == user_id,
            McpToolEmbedding.model_name == model_name,
        )
    ).all()
    return {name: list(vec) for name, vec in rows}


def _vectors_are_valid(vectors: list[list[float]], expected: int) -> str | None:
    """Return a failure reason when a provider batch is unusable."""
    if len(vectors) != expected:
        return f"batch returned {len(vectors)} vectors for {expected} inputs"
    dimension: int | None = None
    for vector in vectors:
        if not isinstance(vector, (list, tuple)) or not vector:
            return "batch returned an empty vector"
        if len(vector) > _MAX_VECTOR_DIMENSION:
            return f"batch returned a {len(vector)}-dimension vector"
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            return "batch returned vectors of inconsistent dimension"
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in vector
        ):
            return "batch returned non-finite or non-numeric components"
    return None


def sync_tool_embeddings(
    db: Session,
    *,
    user_id: uuid.UUID,
    entries: list[dict[str, Any]],
    embed_fn: Callable[[str], list[float]],
    embed_batch_fn: Callable[[list[str]], list[list[float]]] | None,
    model_name: str,
    active_servers: set[str],
    prune_allowed: bool = True,
) -> EmbeddingSyncOutcome:
    """SHA-diff sync for one user's whole MCP catalogue.

    entries: the discovered catalogue entries (all servers), each with
      openai_name / server / tool / description.
    active_servers: the servers present in the user's CURRENT config —
      rows belonging to servers absent from this set are pruned.
    prune_allowed: pass False when the catalogue may be PARTIAL (a server
      failed discovery, or the tool cap stopped enumeration). Pruning is
      then skipped — deleting rows for tools the catalogue never saw would
      destroy valid embeddings — while embedding deltas stays safe.
    Returns the real outcome: ok is True only when nothing failed.
    """
    with _sync_lock_for(user_id):
        stats = {"embedded": 0, "unchanged": 0, "pruned": 0}
        try:
            existing = db.execute(
                select(McpToolEmbedding).where(
                    McpToolEmbedding.userId == user_id
                )
            ).scalars().all()
        except Exception:  # noqa: BLE001 — best-effort sync
            logger.warning("Tool-embedding sync: failed to read existing rows", exc_info=True)
            return EmbeddingSyncOutcome(
                ok=False, error="failed to read existing rows", counters=stats
            )

        by_key = {(r.server, r.openai_name): r for r in existing}
        wanted_keys: set[tuple[str, str]] = set()

        deltas: list[tuple[McpToolEmbedding | None, dict[str, Any], str]] = []
        for entry in entries:
            server = entry["server"]
            if server not in active_servers:
                continue  # catalog entry for a server not in the current config
            key = (server, entry["openai_name"])
            wanted_keys.add(key)
            sha = _sha_of(entry)
            row = by_key.get(key)
            if row is not None and row.model_name == model_name:
                if row.description_sha == sha:
                    stats["unchanged"] += 1
                    continue
                deltas.append((row, entry, sha))  # description changed -> re-embed
            else:
                deltas.append((None, entry, sha))  # new tool (or stale model row)

        # Prune ONLY against a catalogue that is known to be complete: rows
        # not present in the current catalogue, tools of servers no longer
        # in the config, and all rows under a stale model_name.
        if prune_allowed:
            prunable = []
            for key, row in by_key.items():
                if row.model_name != model_name or key not in wanted_keys:
                    prunable.append(row)
            for row in prunable:
                db.delete(row)
                stats["pruned"] += 1

        if not deltas:
            try:
                db.commit()
            except Exception:  # noqa: BLE001
                db.rollback()
                logger.warning("Tool-embedding sync: commit failed", exc_info=True)
                return EmbeddingSyncOutcome(
                    ok=False, error="commit failed", counters=stats
                )
            logger.info(
                "MCP tool-embedding sync: embedded=%d unchanged=%d pruned=%d",
                stats["embedded"], stats["unchanged"], stats["pruned"],
            )
            return EmbeddingSyncOutcome(
                ok=True,
                embedded=stats["embedded"],
                unchanged=stats["unchanged"],
                pruned=stats["pruned"],
                pruned_allowed=prune_allowed,
                counters=stats,
            )

        try:
            texts = [f"{e['tool']}: {e['description']}" for _, e, _ in deltas]
            if embed_batch_fn is not None:
                vectors = embed_batch_fn(texts)
            else:
                vectors = [embed_fn(t) for t in texts]
        except Exception as exc:  # noqa: BLE001 — keep previous rows intact
            db.rollback()
            logger.warning("Tool-embedding sync: batch embed failed (%s); rows unchanged", exc)
            return EmbeddingSyncOutcome(
                ok=False, error=f"batch embed failed: {exc}", counters=stats
            )

        invalid = _vectors_are_valid(vectors, len(deltas))
        if invalid is not None:
            db.rollback()
            logger.warning("Tool-embedding sync: %s; rows unchanged", invalid)
            return EmbeddingSyncOutcome(ok=False, error=invalid, counters=stats)

        for (row, entry, sha), vector in zip(deltas, vectors):
            if row is None:
                db.add(McpToolEmbedding(
                    userId=user_id,
                    server=entry["server"],
                    openai_name=entry["openai_name"],
                    tool=entry["tool"],
                    description_sha=sha,
                    model_name=model_name,
                    embedding=list(vector),
                    # AuditMixin columns are NOT NULL — attribute the rows to
                    # the owning user (same pattern as seed_super_admin).
                    createdBy=user_id,
                    modifiedBy=user_id,
                ))
                stats["embedded"] += 1
            else:
                row.description_sha = sha
                row.embedding = list(vector)
                row.model_name = model_name
                row.modifiedBy = user_id
                stats["embedded"] += 1

        try:
            db.commit()
            logger.info(
                "MCP tool-embedding sync: embedded=%d unchanged=%d pruned=%d",
                stats["embedded"], stats["unchanged"], stats["pruned"],
            )
        except Exception:  # noqa: BLE001 — previous rows stay intact
            db.rollback()
            logger.warning("Tool-embedding sync: commit failed; rows unchanged", exc_info=True)
            return EmbeddingSyncOutcome(
                ok=False, error="commit failed", counters=stats
            )
        return EmbeddingSyncOutcome(
            ok=True,
            embedded=stats["embedded"],
            unchanged=stats["unchanged"],
            pruned=stats["pruned"],
            pruned_allowed=prune_allowed,
            counters=stats,
        )


def prune_all_for_user(db: Session, *, user_id: uuid.UUID) -> int:
    """Remove every embedding row for a user (config cleared/disabled for
    good). Returns the number of rows removed."""
    result = db.execute(
        delete(McpToolEmbedding).where(McpToolEmbedding.userId == user_id)
    )
    db.commit()
    return result.rowcount or 0
