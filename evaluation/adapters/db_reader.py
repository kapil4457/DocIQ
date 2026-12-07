"""READ-ONLY adapter over the shared Postgres: fetches audit evidence
(TOOL_CALL/TOOL_RESULT/RETRIEVAL/ANSWER rows) that deterministic scorers
need. The evaluation service NEVER writes here — enforced by using a
read-only transaction at every call."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import create_engine, text

from config import get_eval_config

CONF = get_eval_config()

_engine = None


def _get_engine():
    global _engine
    if _engine is None:
        url = (
            f"postgresql+psycopg://{CONF.db_user}:{CONF.db_password}"
            f"@{CONF.db_host}:{CONF.db_port}/{CONF.db_name}"
        )
        _engine = create_engine(url, pool_pre_ping=True)
    return _engine


def _read(sql: str, params: dict) -> list[dict]:
    """Every read runs in an explicitly read-only transaction — a safety
    net for the boundary rule (evaluation never writes to DocuSama tables)."""
    with _get_engine().connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        rows = conn.execute(text(sql), params).mappings().all()
        conn.rollback()
    return [dict(r) for r in rows]


def get_conversation_id_for_run(user_message_id: str) -> str | None:
    rows = _read(
        'SELECT conversation_id::text AS cid FROM chat_messages WHERE id = :mid',
        {"mid": user_message_id},
    )
    return rows[0]["cid"] if rows else None


def get_turn_trace(conversation_id: str, user_message_id: str) -> dict:
    """The full audit trace for ONE turn: the user message, everything the
    agent did between it and the final answer, and the answer itself."""
    user_row = _read(
        'SELECT "createdAt" FROM chat_messages WHERE id = :mid',
        {"mid": user_message_id},
    )
    if not user_row:
        return {}
    created_at = user_row[0]["createdAt"]

    rows = _read("""
        SELECT id::text AS id, category, role, status, content,
               intent, citations, metadata_json, prompt_tokens,
               completion_tokens, model, provider, "createdAt"
        FROM chat_messages
        WHERE conversation_id = :cid AND "createdAt" >= :since
        ORDER BY "createdAt" ASC, id ASC
    """, {"cid": conversation_id, "since": created_at})

    trace: dict[str, Any] = {
        "conversation_id": conversation_id,
        "user_message_id": user_message_id,
        "tool_calls": [],
        "tool_results": [],
        "retrieval": None,
        "answer": None,
        "query": None,
        "steps": [],
    }
    for r in rows:
        cat = r["category"]
        entry = {
            "id": r["id"],
            "content": r["content"],
            "metadata": r["metadata_json"],
            "intent": r["intent"],
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "model": r["model"],
            "provider": r["provider"],
            "created_at": r["createdAt"].isoformat() if r["createdAt"] else None,
        }
        if cat == "query":
            trace["query"] = entry
        elif cat == "answer":
            trace["answer"] = entry
        elif cat == "retrieval" and trace["retrieval"] is None:
            meta = r["metadata_json"] or {}
            trace["retrieval"] = {
                **entry,
                "sources": meta.get("sources", []),
                "chunks_found": meta.get("chunks_found", 0),
            }
        elif cat == "tool_call":
            trace["tool_calls"].append(entry)
            trace["steps"].append({"kind": "tool_call", **entry})
        elif cat == "tool_result":
            trace["tool_results"].append(entry)
            trace["steps"].append({"kind": "tool_result", **entry})
    return trace


def recent_qa_turns(since_hours: float = 24.0, limit: int = 200) -> list[dict]:
    """Production rows for the shadow scorer: user question + answer +
    retrieval metadata per conversation turn."""
    rows = _read("""
        WITH turns AS (
            SELECT cm.id, cm.conversation_id::text AS cid, cm.category, cm.content,
                   cm.citations, cm.metadata_json, cm.status, cm.intent,
                   cm.prompt_tokens, cm.completion_tokens, cm.latency_ms,
                   cm."createdAt",
                   ROW_NUMBER() OVER (
                       PARTITION BY cm.conversation_id, cm.category
                       ORDER BY cm."createdAt" DESC
                   ) AS rn
            FROM chat_messages cm
            WHERE cm.category IN ('query', 'answer', 'retrieval')
              AND cm."createdAt" >= now() - make_interval(hours => :hours)
        )
        SELECT * FROM turns WHERE rn <= :limit ORDER BY "createdAt" ASC
    """, {"hours": since_hours, "limit": limit})

    by_convo: dict[str, dict] = {}
    for r in rows:
        convo = by_convo.setdefault(r["cid"], {"cid": r["cid"], "turns": []})
        convo["turns"].append(r)
    return list(by_convo.values())
