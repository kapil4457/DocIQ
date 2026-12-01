"""Chat/RAG orchestration: one query → answer, with every step persisted.

Step order and crash-safety:
  1. persist user message (category=query)          ← audit FIRST
  2. classify intent (Jev → LLM fallback → default)  ← fail-open
  3. history: standalone-question rewrite + verbatim/summary split
  4. embed standalone question (dimension-guarded)
  5. retrieve latest-available-version chunks (tenant-scoped)
  6. empty retrieval → graceful no-context answer (zero citations)
  7. generate answer, parse citations
  8. persist retrieval row + assistant row (even on failure)

Unsupported intents (version_comparison, future flows) are classified but
currently fall through to document_qa handling — old document versions never
leak into normal answers.
"""

from __future__ import annotations

import logging
import time
import uuid

from sqlalchemy.orm import Session

from database.models.chat import (
    ChatConversation,
    ChatMessage,
    MessageCategory,
    MessageRole,
)
from services.ai.config import AIConfig
from services.ai.gateways.base import GatewayError
from services.ai.rag.retrieval import RetrievalService
from services.ai.rag.history import HistoryService
from services.ai.rag.answer import AnswerService
from services.ai.tokens import PromptBudget
from services.ai.classifiers.registry import get_intent_classifier_service
from services.ai.classifiers.base import (
    INTENT_DOCUMENT_QA,
    INTENT_CHIT_CHAT,
    is_greeting,
)
from services.ai.rag.answer import synthesize_answers

logger = logging.getLogger("app.ai.rag.orchestrator")

NO_CONTEXT_ANSWER = (
    "I couldn't find anything related to your question in the available "
    "documents. Try rephrasing the question, or check whether the right "
    "documents are uploaded and processed."
)


class RagOrchestrator:
    def __init__(self, config: AIConfig, db_session_factory) -> None:
        self.config = config
        self.retrieval = RetrievalService(db_session_factory)
        self.history = HistoryService(gateway=None, config=config)
        self.answer = AnswerService(gateway=None, config=config)
        self._gateway = None
        self._decomposer = None
        self.db_session_factory = db_session_factory

    def _gateway_lazy(self):
        if self._gateway is None:
            from services.ai.gateways.registry import build_generation_gateway
            self._gateway = build_generation_gateway()
            self.history.gateway = self._gateway
            self.answer.gateway = self._gateway
        return self._gateway

    def answer_query(
        self,
        db: Session,
        *,
        conversation: ChatConversation,
        query: str,
        document_ids: list[uuid.UUID] | None = None,
    ) -> ChatMessage:
        """Full RAG turn. Returns the persisted assistant ChatMessage."""
        config = self.config
        gateway = self._gateway_lazy()

        # 1. Persist the user query FIRST (crash-safe audit trail).
        user_message = ChatMessage(
            conversation_id=conversation.id,
            role=MessageRole.USER,
            category=MessageCategory.QUERY,
            content=query,
            status="complete",
        )
        db.add(user_message)
        db.commit()

        started = time.perf_counter()
        retrieval_metadata: dict = {}
        intent_label = INTENT_DOCUMENT_QA
        try:
            # 2. History fetch. Classification happens AFTER the standalone
            # rewrite (below) — the rewrite resolves pronouns/ellipsis
            # ("did they change anything about it?" → "...about clause 4.2
            # of the supplier agreement?"), which is what makes anaphoric
            # queries classifiable at all.
            recent_turns = self.history.fetch_turns(
                db, conversation.id, exclude_message_id=user_message.id
            )

            budget = PromptBudget.resolve(config)

            # 3a. Deterministic greeting short-circuit: a pure greeting is
            # ALWAYS answered conversationally — no rewrite, no classification
            # call, no retrieval. Works even with every AI provider down.
            if is_greeting(query):
                intent_label = INTENT_CHIT_CHAT
                retrieval_metadata["intent"] = {
                    "label": INTENT_CHIT_CHAT,
                    "confidence": 1.0,
                    "classifier": "rule",
                }
                history_context = self.history.build_history_context(
                    db, conversation, recent_turns, budget,
                    gateway_timeout=config.generation_timeout,
                )
                return self._answer_chit_chat(
                    db,
                    conversation=conversation,
                    query=query,
                    history_context=history_context,
                    retrieval_metadata=retrieval_metadata,
                    started=started,
                )

            # 3. Standalone question + verbatim/summary history split.
            standalone = self.history.rewrite_standalone_question(
                query, recent_turns, timeout=config.generation_timeout
            )
            history_context = self.history.build_history_context(
                db, conversation, recent_turns, budget,
                gateway_timeout=config.generation_timeout,
            )
            db.commit()  # persist cached history summary if rebuilt

            # 4. Intent classification on the REWRITTEN question + snippet.
            # Fail-open to document_qa on errors/low confidence — a miss never
            # leaks old versions into the answer.
            history_snippet = "\n".join(
                f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content'][:500]}"
                for t in recent_turns[-4:]
            )
            classification = get_intent_classifier_service().classify(
                standalone, history_snippet, config.intent_timeout
            )
            intent_label = classification.intent
            retrieval_metadata["intent"] = {
                "label": classification.intent,
                "confidence": classification.confidence,
                "classifier": classification.classifier,
                "raw_query": query,
                "standalone_question": standalone,
                "is_compound": classification.is_compound,
            }

            # 5a. Compound gate: Jev's calibrated Bool (or LLM's) flags
            # multi-part queries. Decompose into fixed-intent sub-queries,
            # execute each once (depth-1 fan-out — sub-queries NEVER
            # re-classify), synthesize. Chit-chat never decomposes.
            if classification.is_compound and intent_label != INTENT_CHIT_CHAT:
                return self._answer_compound(
                    db,
                    conversation=conversation,
                    original_query=query,
                    standalone=standalone,
                    history_snippet=history_snippet,
                    recent_turns=recent_turns,
                    history_context=history_context,
                    retrieval_metadata=retrieval_metadata,
                    budget=budget,
                    started=started,
                    document_ids=document_ids,
                )

            # 5b. Chit-chat flow: greetings/small talk get a conversational
            # reply — no retrieval, no citations (a "hello" should never be
            # answered with "couldn't find anything in your documents").
            if intent_label == INTENT_CHIT_CHAT:
                return self._answer_chit_chat(
                    db,
                    conversation=conversation,
                    query=query,
                    history_context=history_context,
                    retrieval_metadata=retrieval_metadata,
                    started=started,
                )

            # 5. Embed the standalone question (dimension-guarded).
            query_embedding = gateway.embed_query(
                standalone,
                model=config.embedding_model,
                timeout=config.embedding_timeout,
                dimensions=config.embedding_dimensions,
            )

            # 6. Retrieve: latest available versions, tenant-scoped.
            retrieval = self.retrieval.search(
                query_embedding=query_embedding,
                organization_id=conversation.organization_id,
                workspace_id=conversation.workspace_id,
                top_k=config.top_k,
                max_per_doc=config.max_per_doc,
                max_distance=config.max_distance,
                document_ids=document_ids,
            )

            # 7. Empty retrieval → graceful no-context answer.
            if retrieval.empty:
                assistant = ChatMessage(
                    conversation_id=conversation.id,
                    role=MessageRole.ASSISTANT,
                    category=MessageCategory.ANSWER,
                    content=NO_CONTEXT_ANSWER,
                    citations={"sources": []},
                    metadata_json={"retrieval": {**retrieval_metadata, "chunks_found": 0}},
                    intent=intent_label,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    status="complete",
                    model=config.response_model,
                    provider=config.gateway_provider,
                )
                db.add(assistant)
                db.commit()
                return assistant

            # 8. Generate with citation markers.
            answer_result = self.answer.generate(
                query=query,
                history=history_context.recent_turns,
                older_summary=history_context.older_summary,
                retrieval=retrieval,
                budget=budget,
                timeout=config.generation_timeout,
            )

            # 9. Persist retrieval audit + assistant answer.
            retrieval_row = ChatMessage(
                conversation_id=conversation.id,
                role=MessageRole.ASSISTANT,
                category=MessageCategory.RETRIEVAL,
                content="[retrieval record]",
                metadata_json={
                    **retrieval_metadata,
                    "standalone_question": standalone,
                    "top_k": config.top_k,
                    "max_distance": config.max_distance,
                    "chunks_found": len(retrieval.chunks),
                    "sources": [
                        {
                            "source_no": i,
                            "chunk_id": c.chunk_id,
                            "document_id": c.document_id,
                            "version_id": c.version_id,
                            "distance": c.distance,
                            "pages": c.pages,
                        }
                        for i, c in enumerate(retrieval.chunks, start=1)
                    ],
                },
                intent=intent_label,
                model=config.embedding_model,
                provider=config.gateway_provider,
                status="complete",
            )
            assistant = ChatMessage(
                conversation_id=conversation.id,
                role=MessageRole.ASSISTANT,
                category=MessageCategory.ANSWER,
                content=answer_result.answer,
                citations={"sources": answer_result.citations},
                intent=intent_label,
                prompt_tokens=answer_result.prompt_tokens,
                completion_tokens=answer_result.completion_tokens,
                latency_ms=int((time.perf_counter() - started) * 1000),
                model=answer_result.model,
                provider=answer_result.provider,
                status="complete" if answer_result.citations_complete else "degraded",
            )
            db.add(retrieval_row)
            db.add(assistant)
            db.commit()
            return assistant

        except GatewayError as exc:
            logger.exception("RAG generation failed for conversation %s", conversation.id)
            assistant = ChatMessage(
                conversation_id=conversation.id,
                role=MessageRole.ASSISTANT,
                category=MessageCategory.ANSWER,
                content="Sorry — I couldn't generate an answer right now. Please try again.",
                intent=intent_label,
                latency_ms=int((time.perf_counter() - started) * 1000),
                status="failed",
                model=config.response_model,
                provider=config.gateway_provider,
                metadata_json={"error": str(exc)[:500]},
            )
            db.add(assistant)
            db.commit()
            raise

    # -- chit-chat path ---------------------------------------------------------

    _CHAT_SYSTEM = (
        "You are DocuMate, DocIQ's document chat assistant. Your name is "
        "DocuMate — introduce yourself as DocuMate if asked who you are. "
        "The user is greeting or making small talk. Respond warmly but "
        "professionally. Never use emojis or decorative symbols. "
        "You can briefly mention that you answer questions about their "
        "uploaded documents, but do not invent document content and do "
        "not run through a search for this message."
    )

    _CHAT_FOLLOWUP_SYSTEM = (
        "You are DocuMate, DocIQ's document chat assistant. You have ALREADY "
        "introduced yourself earlier in this conversation — do not repeat "
        "your name or introduction. The user is greeting or making small "
        "talk again. Reply with a brief, warm, professional acknowledgment "
        "(one or two sentences). Never use emojis or decorative symbols. "
        "Do not give the user instructions or commands — no 'please upload', "
        "'now tell me' or similar imperative phrasing; instead acknowledge "
        "their message kindly and let them know you are happy to help with "
        "their documents whenever they need it. Do not invent document "
        "content and do not run a document search for this message."
    )

    def _answer_chit_chat(
        self,
        db: Session,
        *,
        conversation: ChatConversation,
        query: str,
        history_context,
        retrieval_metadata: dict,
        started: float,
    ) -> ChatMessage:
        """Conversational reply for greetings/small talk: no retrieval, no citations.

        First chit-chat exchange uses the intro prompt; any later greeting in
        the SAME conversation switches to the short follow-up prompt so DocuMate
        never repeats the full self-introduction turn after turn.
        """
        config = self.config
        gateway = self._gateway_lazy()

        prior_chit_chat = (
            db.query(ChatMessage)
            .filter(
                ChatMessage.conversation_id == conversation.id,
                ChatMessage.category == MessageCategory.ANSWER,
                ChatMessage.intent == INTENT_CHIT_CHAT,
            )
            .count()
        )
        system = (
            self._CHAT_FOLLOWUP_SYSTEM
            if prior_chit_chat > 0
            else self._CHAT_SYSTEM
        )

        messages = [
            {"role": turn["role"], "content": turn["content"]}
            for turn in history_context.recent_turns
        ]
        messages.append({"role": "user", "content": query})

        result = gateway.complete(
            system=system,
            messages=messages,
            max_tokens=min(256, config.max_output_tokens),
            temperature=0.5,
            timeout=config.generation_timeout,
            model=config.response_model,
        )

        assistant = ChatMessage(
            conversation_id=conversation.id,
            role=MessageRole.ASSISTANT,
            category=MessageCategory.ANSWER,
            content=result.text,
            citations={"sources": []},
            intent=INTENT_CHIT_CHAT,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            latency_ms=int((time.perf_counter() - started) * 1000),
            model=result.model or config.response_model,
            provider=result.provider,
            status="complete",
            metadata_json={"chit_chat": True, **retrieval_metadata},
        )
        db.add(assistant)
        db.commit()
        return assistant

    # -- compound-query path ---------------------------------------------------

    def _answer_compound(
        self,
        db: Session,
        *,
        conversation: ChatConversation,
        original_query: str,
        standalone: str,
        history_snippet: str,
        recent_turns: list[dict[str, str]],
        history_context,
        retrieval_metadata: dict,
        budget: PromptBudget,
        started: float,
        document_ids: list[uuid.UUID] | None,
    ) -> ChatMessage:
        """Depth-1 fan-out: decompose → run each sub-query through its intent
        flow → synthesize. Sub-queries never re-classify (termination guard).
        """
        config = self.config
        gateway = self._gateway_lazy()
        from services.ai.rag.decomposition import Decomposer

        if self._decomposer is None:
            self._decomposer = Decomposer(gateway, config)
        sub_queries = self._decomposer.decompose(
            standalone, history_snippet, timeout=config.intent_timeout
        )

        # Budget split: each sub-flow gets an equal share of the SOURCES
        # budget; history was prepared once and is reused verbatim per draft.
        n = len(sub_queries)
        per_sub_sources = max(budget.sources_budget // n, 500)

        drafts: list[dict] = []
        for sub in sub_queries:
            # version_comparison sub-queries fall through to document_qa
            # handling (latest versions) until the comparison flow lands.
            effective_intent = (
                sub.intent if sub.intent != INTENT_CHIT_CHAT else INTENT_DOCUMENT_QA
            )
            try:
                embedding = gateway.embed_query(
                    sub.sub_query,
                    model=config.embedding_model,
                    timeout=config.embedding_timeout,
                    dimensions=config.embedding_dimensions,
                )
                retrieval = self.retrieval.search(
                    query_embedding=embedding,
                    organization_id=conversation.organization_id,
                    workspace_id=conversation.workspace_id,
                    top_k=config.top_k,
                    max_per_doc=config.max_per_doc,
                    max_distance=config.max_distance,
                    document_ids=document_ids,
                )
            except GatewayError as exc:
                logger.warning("Sub-retrieval failed for %r (%s)", sub.sub_query, exc)
                retrieval = None

            # Persist one retrieval audit row per sub-query, win or lose.
            db.add(ChatMessage(
                conversation_id=conversation.id,
                role=MessageRole.ASSISTANT,
                category=MessageCategory.RETRIEVAL,
                content="[retrieval record]",
                metadata_json={
                    **retrieval_metadata,
                    "sub_query": sub.sub_query,
                    "intent": effective_intent,
                    "chunks_found": len(retrieval.chunks) if retrieval else 0,
                    "sources": [
                        {
                            "source_no": i,
                            "chunk_id": c.chunk_id,
                            "document_id": c.document_id,
                            "version_id": c.version_id,
                            "distance": c.distance,
                            "pages": c.pages,
                        }
                        for i, c in enumerate(retrieval.chunks, start=1)
                    ] if retrieval else [],
                },
                intent=effective_intent,
                model=config.embedding_model,
                provider=config.gateway_provider,
                status="complete",
            ))

            if retrieval is not None and not retrieval.empty:
                sub_budget = PromptBudget(
                    total=budget.total,
                    overhead=budget.overhead,
                    output_reserve=budget.output_reserve,
                    history_budget=budget.history_budget,
                    sources_budget=per_sub_sources,
                )
                answer_result = self.answer.generate(
                    query=sub.sub_query,
                    history=history_context.recent_turns,
                    older_summary=history_context.older_summary,
                    retrieval=retrieval,
                    budget=sub_budget,
                    timeout=config.generation_timeout,
                )
                drafts.append({
                    "sub_query": sub.sub_query,
                    "intent": effective_intent,
                    "answer": answer_result.answer,
                    "answer_result": answer_result,
                    "chunks": retrieval.chunks,
                })
            else:
                drafts.append({
                    "sub_query": sub.sub_query,
                    "intent": effective_intent,
                    "answer": NO_CONTEXT_ANSWER,
                    "chunks": [],
                })
        db.commit()

        non_empty = [d for d in drafts if d["chunks"]]
        latency_ms = int((time.perf_counter() - started) * 1000)

        # Exactly one non-empty draft → return it directly, no synthesis call.
        if len(non_empty) == 1:
            draft = non_empty[0]
            answer_result = draft["answer_result"]
            assistant = ChatMessage(
                conversation_id=conversation.id,
                role=MessageRole.ASSISTANT,
                category=MessageCategory.ANSWER,
                content=answer_result.answer,
                citations={"sources": answer_result.citations},
                intent=draft["intent"],
                prompt_tokens=answer_result.prompt_tokens,
                completion_tokens=answer_result.completion_tokens,
                latency_ms=latency_ms,
                model=answer_result.model,
                provider=answer_result.provider,
                status="complete" if answer_result.citations_complete else "degraded",
                metadata_json={
                    "decomposition": {
                        "original_query": original_query,
                        "sub_queries": [
                            {"sub_query": d["sub_query"], "intent": d["intent"],
                             "answered_from_documents": bool(d["chunks"])}
                            for d in drafts
                        ],
                        **retrieval_metadata,
                    }
                },
            )
            db.add(assistant)
            db.commit()
            return assistant

        # Synthesis: renumber combined sources, one merge call.
        synthesis = synthesize_answers(
            gateway,
            config,
            original_query=original_query,
            sub_answers=drafts,
            timeout=config.generation_timeout,
        )
        assistant = ChatMessage(
            conversation_id=conversation.id,
            role=MessageRole.ASSISTANT,
            category=MessageCategory.ANSWER,
            content=synthesis.answer,
            citations={"sources": synthesis.citations},
            intent="compound",
            prompt_tokens=synthesis.prompt_tokens,
            completion_tokens=synthesis.completion_tokens,
            latency_ms=int((time.perf_counter() - started) * 1000),
            model=synthesis.model,
            provider=synthesis.provider,
            status="complete" if synthesis.citations_complete else "degraded",
            metadata_json={
                "decomposition": {
                    "original_query": original_query,
                    "sub_queries": [
                        {"sub_query": d["sub_query"], "intent": d["intent"],
                         "answered_from_documents": bool(d["chunks"])}
                        for d in drafts
                    ],
                    **retrieval_metadata,
                }
            },
        )
        db.add(assistant)
        db.commit()
        return assistant

