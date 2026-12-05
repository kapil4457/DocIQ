"""Live RAG end-to-end verification (requires a database-configured AI gateway).

Prerequisites:
  - An active default AI gateway with URL and API key configured in Platform Admin
  - JEV_AI_API_KEY set (Jev intent classification) — or INTENT_CLASSIFIER=llm
  - Database reachable, with at least one ingested document (chunks in
    document_chunks whose version status = 'available')

What it does:
  1. Creates a conversation scoped to the org of the most recent available
     document (auto-discovers one).
  2. Sends one compound query that exercises classification, rewrite,
     retrieval, and generation.
  3. Prints the answer, citations, retrieval sources, and usage.

Usage:
  python verify_rag.py
"""

import logging
import uuid

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("verify-rag")

from sqlalchemy import text  # noqa: E402
from database.db_engine import engine  # noqa: E402
from database.models.chat import ChatConversation  # noqa: E402
from database.models.document import Document  # noqa: E402
from database.models.user import User  # noqa: E402
from services.ai.config import get_ai_config  # noqa: E402
from services.ai.gateways.registry import _resolve_default_gateway  # noqa: E402
from services.ai.gateways.base import GatewayError  # noqa: E402
from services.chat_service import send_message_handler, SessionLocal  # noqa: E402


def find_seed_context() -> tuple[uuid.UUID, str]:
    """Pick the org of the most recent ingested document + its workspace + a real user id."""
    with engine.begin() as conn:
        row = conn.execute(text("""
            SELECT d."organizationId" AS org_id, d.document_name, d.id AS doc_id,
                   d."workspaceId" AS workspace_id
            FROM documents d
            JOIN document_versions dv ON dv."documentId" = d.id
            WHERE dv.status = 'available'
            ORDER BY dv."createdAt" DESC
            LIMIT 1
        """)).mappings().first()
    if not row:
        raise SystemExit("No ingested document found — ingest something first.")
    return (
        uuid.UUID(str(row["org_id"])),
        str(row["document_name"]),
        uuid.UUID(str(row["workspace_id"])) if row["workspace_id"] else None,
    )


def find_user(org_id: uuid.UUID) -> uuid.UUID:
    with engine.begin() as conn:
        row = conn.execute(text(
            "SELECT id FROM users WHERE \"organizationId\" = :org LIMIT 1"
        ), {"org": str(org_id)}).first()
    if not row:
        raise SystemExit("No user in that organization — create one first.")
    return uuid.UUID(str(row[0]))


def main() -> None:
    config = get_ai_config()
    config.validate()
    try:
        _resolve_default_gateway()
    except GatewayError as exc:
        raise SystemExit(
            "Configure an active default gateway with a URL and API key in "
            f"Platform Admin > AI Gateways: {exc}"
        ) from exc
    if config.intent_classifier == "jev" and not config.typesafe_api_key:
        log.warning("JEV_AI_API_KEY missing — Jev will fail over to the LLM classifier")

    org_id, doc_name, workspace_id = find_seed_context()
    user_id = find_user(org_id)
    log.info(
        "Seeded against document %r in org %s (workspace scope: %s)",
        doc_name, org_id, workspace_id,
    )

    db = SessionLocal()
    try:
        user = db.query(User).filter(User.id == user_id).first()
        conversation = ChatConversation(
            organization_id=org_id, workspace_id=workspace_id, user_id=user_id,
            title="verify-rag",
        )
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
        log.info("Conversation created: %s", conversation.id)

        query = (
            f"Give a one-paragraph summary of the document '{doc_name}' and "
            "mention anything notable it contains."
        )
        log.info("Query: %s", query)

        result = send_message_handler(db, conversation.id, user, query, None)
        answer = result["assistant"]

        print("\n" + "=" * 70)
        print("ANSWER:", answer.content)
        print("=" * 70)
        print("status:", answer.status, "| intent:", answer.intent,
              "| model:", answer.model)
        print("tokens:", answer.prompt_tokens, "in /", answer.completion_tokens, "out")
        print("citations:")
        for c in result["citations"]:
            print(f"  [{c['source_no']}] {c['document_name']} "
                  f"pages={c['pages']} chunks={c['chunk_ids']}")
        print("retrieved sources:")
        for r in result["retrieved"]:
            print(f"  [{r['source_no']}] dist={r['distance']:.3f} "
                  f"chunks={r['chunk_id'][:8]}...")

        # cleanup: remove the verification conversation
        convo = db.query(ChatConversation).filter(
            ChatConversation.id == conversation.id
        ).first()
        if convo:
            db.delete(convo)
            db.commit()
            log.info("Verification conversation deleted")
    finally:
        db.close()


if __name__ == "__main__":
    main()
