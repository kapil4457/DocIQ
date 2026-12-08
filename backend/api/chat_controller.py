"""Chat / RAG controllers."""

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from core.exception_handler import AppError
from database.db_engine import get_db
from database.models.chat import ChatMessage
from dto.request.chat import CreateConversationRequest, SendMessageRequest
from dto.response.chat import (
    CitationDTO,
    ConversationDTO,
    CreateConversationResponse,
    DeleteConversationResponse,
    ListConversationsResponse,
    ListMessagesResponse,
    MessageDTO,
    RetrievedSourceDTO,
    SendMessageResponse,
)
from services import chat_service
from core.auth_dependencies import CurrentUser
from middlewares.rate_limiting import chat_limit_string, limiter
from middlewares.stream_concurrency import acquire_stream_slot, release_stream_slot
from services.ai.gateways.base import GatewayCancelled, GatewayError

logger = logging.getLogger("app.controllers.chat")

router = APIRouter(prefix="/chat", tags=["Chat"])


def _conversation_dto(conversation) -> ConversationDTO:
    return ConversationDTO(
        id=conversation.id,
        organization_id=conversation.organization_id,
        workspace_id=conversation.workspace_id,
        user_id=conversation.user_id,
        title=conversation.title,
        created_at=conversation.createdAt,
    )


@router.post("/conversations", response_model=CreateConversationResponse)
def create_conversation(
    payload: CreateConversationRequest,
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
):
    try:
        conversation = chat_service.create_conversation_handler(db, user, payload)
    except Exception as exc:
        _raise_mapped(exc)
    return CreateConversationResponse(
        conversation=_conversation_dto(conversation),
        message="Conversation created successfully",
    )


@router.get("/conversations", response_model=ListConversationsResponse)
def list_conversations(
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
    workspaceId: uuid.UUID | None = None,
):
    conversations = chat_service.list_conversations_handler(db, user, workspace_id=workspaceId)
    return ListConversationsResponse(
        conversations=[_conversation_dto(c) for c in conversations],
        message="Conversations fetched successfully",
    )


@router.get("/conversations/{conversation_id}/messages", response_model=ListMessagesResponse)
def get_messages(
    conversation_id: uuid.UUID,
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
):
    try:
        messages = chat_service.get_messages_handler(db, conversation_id, user)
    except Exception as exc:
        _raise_mapped(exc)
    return ListMessagesResponse(
        conversation_id=conversation_id,
        messages=[MessageDTO(**_message_dto(m)) for m in messages],
        message="Messages fetched successfully",
    )


@router.post("/conversations/{conversation_id}/messages", response_model=SendMessageResponse)
@limiter.limit(lambda: chat_limit_string())
def send_message(
    request: Request,
    conversation_id: uuid.UUID,
    payload: SendMessageRequest,
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
):
    try:
        result = chat_service.send_message_handler(
            db, conversation_id, user, payload.query, payload.documentIds
        )
    except Exception as exc:
        _raise_mapped(exc)

    assistant = result["assistant"]
    return SendMessageResponse(
        conversation_id=result["conversation_id"],
        user_message_id=result["user_message_id"],
        answer=MessageDTO(**_message_dto(assistant)),
        citations=[CitationDTO(**c) for c in result["citations"]],
        retrieved=[RetrievedSourceDTO(**r) for r in result["retrieved"]],
        message="Answer generated successfully",
    )


@router.post("/conversations/{conversation_id}/messages/stream")
@limiter.limit(lambda: chat_limit_string())
def send_message_stream(
    request: Request,
    conversation_id: uuid.UUID,
    payload: SendMessageRequest,
    user: CurrentUser,
    stream_slot: str = Depends(acquire_stream_slot),
):
    """SSE stream of one RAG turn: realtime progress and provisional draft
    events followed by a final `done` event carrying the same payload as the
    non-streaming endpoint. The worker thread owns its DB session."""
    import json
    import queue
    import threading

    async def generate():
        import asyncio
        events: queue.Queue = queue.Queue(maxsize=32)
        cancel_event = threading.Event()
        worker_db = next(get_db())

        def publish(item: dict) -> bool:
            while not cancel_event.is_set():
                try:
                    events.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def run():
            try:
                if cancel_event.is_set():
                    return
                result = chat_service.send_message_handler(
                    worker_db, conversation_id, user, payload.query, payload.documentIds,
                    on_event=lambda label, detail=None: publish({
                        "type": "step", "label": label, "detail": detail,
                    }),
                    on_token=lambda item: publish({
                        "type": "draft",
                        "content": item.get("content", ""),
                        "reset": item.get("type") == "reset",
                    }),
                    cancel_event=cancel_event,
                )
                publish({
                    "type": "done",
                    "payload": {
                        "conversation_id": str(result["conversation_id"]),
                        "user_message_id": str(result["user_message_id"]),
                        "assistant": _message_dto(result["assistant"]),
                        "citations": result["citations"],
                        "retrieved": result["retrieved"],
                    },
                })
            except GatewayCancelled as exc:
                if not cancel_event.is_set():
                    publish({
                        "type": "error",
                        **_stream_error_payload(exc),
                    })
            except Exception as exc:
                if not isinstance(exc, AppError):
                    logger.exception("Chat stream worker failed")
                publish({"type": "error", **_stream_error_payload(exc)})
            finally:
                worker_db.close()

        threading.Thread(target=run, daemon=True).start()
        loop = asyncio.get_running_loop()
        last_keepalive = loop.time()
        try:
            while True:
                try:
                    item = await asyncio.to_thread(events.get, timeout=1)
                except queue.Empty:
                    if loop.time() - last_keepalive >= 15:
                        yield ": keep-alive\n\n"
                        last_keepalive = loop.time()
                    continue
                yield f"event: {item['type']}\ndata: {json.dumps(item, ensure_ascii=False, default=str)}\n\n"
                if item["type"] in ("done", "error"):
                    break
        finally:
            cancel_event.set()
            release_stream_slot(stream_slot)

    return StreamingResponse(generate(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })


def _stream_error_payload(exc: Exception) -> dict:
    if isinstance(exc, GatewayError):
        return {
            "code": "generation_unavailable",
            "status_code": 503,
            "detail": "We couldn't generate a response right now. Please try again shortly.",
        }
    if isinstance(exc, AppError):
        status_code = exc.status_code
        detail = (
            exc.detail
            if status_code < status.HTTP_500_INTERNAL_SERVER_ERROR
            else "We couldn't complete your request. Please try again."
        )
        return {
            "code": "application_error",
            "status_code": status_code,
            "detail": detail,
        }
    return {
        "code": "internal_error",
        "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
        "detail": "We couldn't complete your request. Please try again.",
    }


@router.delete("/conversations/{conversation_id}", response_model=DeleteConversationResponse)
def delete_conversation(
    conversation_id: uuid.UUID,
    user: CurrentUser,
    db: Annotated[Session, Depends(get_db)],
):
    try:
        result = chat_service.delete_conversation_handler(db, conversation_id, user)
    except Exception as exc:
        _raise_mapped(exc)
    return DeleteConversationResponse(
        conversation_id=conversation_id,
        deleted_messages=result["message_count"],
        message=result["message"],
    )


def _message_dto(message: ChatMessage) -> dict:
    metadata = message.metadata_json
    return {
        "id": message.id,
        "role": message.role.value if hasattr(message.role, "value") else message.role,
        "category": message.category.value if hasattr(message.category, "value") else message.category,
        "content": message.content,
        "citations": message.citations,
        "metadata": metadata,
        "intent": message.intent,
        "needs_info": (metadata or {}).get("needs_info"),
        "prompt_tokens": message.prompt_tokens,
        "completion_tokens": message.completion_tokens,
        "latency_ms": message.latency_ms,
        "model": message.model,
        "provider": message.provider,
        "status": message.status,
        "created_at": message.createdAt,
    }


def _raise_mapped(exc: Exception):
    """Map service-layer errors to HTTP — aligned with the SSE contract.

    The non-stream endpoints return the SAME safe payload family as
    `_stream_error_payload`. AppError subclasses keep their actionable
    detail; provider/gateway failures become a generic 503; unexpected
    exceptions become a generic 500 — never `str(exc)`, which carries
    provider bodies, keys and request internals."""
    from core.exception_handler import NotFoundError, ForbiddenError, AppError

    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, NotFoundError):
        raise HTTPException(status_code=404, detail=exc.detail)
    if isinstance(exc, ForbiddenError):
        raise HTTPException(status_code=403, detail=exc.detail)
    if isinstance(exc, AppError):
        if exc.status_code < status.HTTP_500_INTERNAL_SERVER_ERROR:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail)
        logger.exception("Unhandled chat error")
        raise HTTPException(
            status_code=exc.status_code,
            detail="We couldn't complete your request. Please try again.",
        )
    if isinstance(exc, GatewayError):
        logger.exception("Chat generation failed")
        raise HTTPException(
            status_code=503,
            detail="We couldn't generate a response right now. Please try again shortly.",
        )
    logger.exception("Unhandled chat error")
    raise HTTPException(
        status_code=500,
        detail="We couldn't complete your request. Please try again.",
    )
