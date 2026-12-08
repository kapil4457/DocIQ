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
intact (stale-but-valid embeddings are strictly better than none).
"""

from __future__ import annotations

import hashlib
import logging
import threading
import uuid
from typing import Any, Callable

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from database.models.mcp_tool_embedding import McpToolEmbedding

logger = logging.getLogger("app.mcp.tool_embeddings")

_SYNC_LOCK = threading.Lock()  # one sync at a time per process (they are rare)


def _description_sha(entry: dict[str, Any]) -> str:
    return hashlib.sha256(
        f"{entry['tool']}: {entry['description']}".encode("utf-8")
    ).hexdigest()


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


def sync_tool_embeddings(
    db: Session,
    *,
    user_id: uuid.UUID,
    entries: list[dict[str, Any]],
    embed_fn: Callable[[str], list[float]],
    embed_batch_fn: Callable[[list[str]], list[list[float]]] | None,
    model_name: str,
    active_servers: set[str],
) -> dict[str, int]:
    """SHA-diff sync for one user's whole MCP catalogue.

    entries: the discovered catalogue entries (all servers), each with
      openai_name / server / tool / description.
    active_servers: the servers present in the user's CURRENT config —
      rows belonging to servers absent from this set are pruned.
    Returns counters for logging.

    Steps:
      1. Load existing rows (user, model).
      2. Diff per (server, openai_name) on description SHA:
         - missing or changed -> embed (one batch for all deltas)
         - present -> untouched (never expires, never re-embedded)
      3. Prune: tools removed from the catalog, tools of servers no longer
         in the config, and all rows under a stale model_name.
    """
    with _SYNC_LOCK:
        stats = {"embedded": 0, "unchanged": 0, "pruned": 0}
        try:
            existing = db.execute(
                select(McpToolEmbedding).where(
                    McpToolEmbedding.userId == user_id
                )
            ).scalars().all()
        except Exception:  # noqa: BLE001 — best-effort sync
            logger.warning("Tool-embedding sync: failed to read existing rows", exc_info=True)
            return stats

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
                deltas.append((None, entry, sha))  # new tool

        # Prune: rows not present in the current catalogue or model.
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
            return stats

        try:
            texts = [f"{e['tool']}: {e['description']}" for _, e, _ in deltas]
            if embed_batch_fn is not None:
                vectors = embed_batch_fn(texts)
            else:
                vectors = [embed_fn(t) for t in texts]
        except Exception as exc:  # noqa: BLE001 — keep previous rows intact
            logger.warning("Tool-embedding sync: batch embed failed (%s); rows unchanged", exc)
            db.rollback()
            return stats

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
        return stats


def prune_all_for_user(db: Session, *, user_id: uuid.UUID) -> int:
    """Remove every embedding row for a user (config cleared/disabled for
    good). Returns the number of rows removed."""
    result = db.execute(
        delete(McpToolEmbedding).where(McpToolEmbedding.userId == user_id)
    )
    db.commit()
    return result.rowcount or 0
