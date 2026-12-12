"""AI gateway / RAG configuration, read from environment."""

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

# Load backend/.env before ANY os.getenv read below. This module can be
# imported (and get_ai_config() called at chat_service import time) BEFORE
# backend/config.py runs its own load_dotenv — without this, the first
# get_ai_config() freezes an empty key into the lru_cache for the process.
from pathlib import Path
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def _env_csv_set(name: str) -> frozenset[str]:
    return frozenset(
        value.strip()
        for value in os.getenv(name, "").split(",")
        if value.strip()
    )


@dataclass(frozen=True)
class AIConfig:
    # Compatibility switch for the evaluation-only mock adapter. All real
    # gateways are resolved from the database.
    gateway_mode: str = os.getenv("AI_GATEWAY_PROVIDER", "database")
    generation_timeout: float = _env_float("RAG_GENERATION_TIMEOUT", 120.0)
    max_output_tokens: int = _env_int("RAG_MAX_OUTPUT_TOKENS", 2000)
    temperature: float = _env_float("RAG_TEMPERATURE", 0.1)

    # --- RAG orchestration mode ---
    # "pipeline" → fixed rewrite→retrieve→generate flow (legacy fallback).
    # "agentic"  → bounded tool-calling loop: the model decides when to search,
    #              re-search, ask the user, reply conversationally, or submit.
    # Default is agentic: MCP tools, query_data and list_documents only exist
    # in the agent loop — a pipeline default would silently drop them for
    # fresh installs.
    rag_mode: str = os.getenv("RAG_MODE", "agentic")
    # Maximum evidence-tool iterations. The agent receives one additional
    # model iteration for final answer submission.
    agent_max_tool_iterations: int = _env_int("RAG_AGENT_MAX_TOOL_ITERATIONS", 6)
    # Hard execution quotas on top of the iteration cap: how many tool
    # dispatches one model response may request, how many a whole turn may
    # execute, and how many may target one MCP server. Rejected/replayed
    # calls do not consume quota.
    agent_max_tool_calls_per_response: int = _env_int(
        "RAG_AGENT_MAX_TOOL_CALLS_PER_RESPONSE", 4
    )
    agent_max_tool_calls_per_turn: int = _env_int(
        "RAG_AGENT_MAX_TOOL_CALLS_PER_TURN", 16
    )
    agent_max_mcp_calls_per_server: int = _env_int(
        "RAG_AGENT_MAX_MCP_CALLS_PER_SERVER", 6
    )
    # Documents returned per list_documents tool page (paginated so a large
    # workspace cannot blow the prompt budget).
    agent_list_documents_page_size: int = _env_int("RAG_AGENT_LIST_DOCS_PAGE_SIZE", 25)
    # ONE absolute wall-clock budget for a whole turn, propagated to every
    # blocking operation (model calls, embeddings, MCP discovery, tool
    # calls). Per-call timeouts stay as they are; this bounds their SUM so a
    # turn can never outlive its welcome (disconnects, retries, trickling
    # providers included). 0 disables the turn-level bound.
    turn_deadline_seconds: float = _env_float("RAG_TURN_DEADLINE_SECONDS", 150.0)

    # --- Pipeline router ---
    # The unified router produces the typed TurnDecision (standalone
    # question, intent, source, subquestions) through the gateway's
    # native structured-output channel; the turn is dispatched on the
    # typed intent. Routing failure fails open to document_qa.
    intent_timeout: float = _env_float("RAG_INTENT_TIMEOUT", 8.0)
    # Completion caps for the two routing-task calls. These are deliberately
    # separate from max_output_tokens (the generation cap): reasoning models
    # spend part of the completion budget thinking before emitting any text,
    # so the old hardcoded 512/256 caps guaranteed fail-open for them.
    router_max_output_tokens: int = _env_int("RAG_ROUTER_MAX_OUTPUT_TOKENS", 1536)
    rewrite_max_output_tokens: int = _env_int("RAG_REWRITE_MAX_OUTPUT_TOKENS", 1024)

    # --- Query embedding (fixed in code; dimension is a schema invariant) ---
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dimensions: int = _env_int("RAG_EMBEDDING_DIMENSIONS", 4096)
    embedding_timeout: float = _env_float("RAG_EMBEDDING_TIMEOUT", 60.0)

    # --- User MCP integrations (per-user remote HTTP/SSE servers) ---
    mcp_connect_timeout: float = _env_float("RAG_MCP_CONNECT_TIMEOUT", 6.0)
    mcp_tool_timeout: float = _env_float("RAG_MCP_TOOL_TIMEOUT", 30.0)
    mcp_max_tools: int = _env_int("RAG_MCP_MAX_TOOLS", 64)
    # "read_only" requires an operator-owned exact URL::tool allowlist entry
    # and a readOnlyHint; server annotations alone never grant permission.
    # "all" is an explicit opt-in that exposes every discovered tool.
    mcp_tool_policy: str = os.getenv("RAG_MCP_TOOL_POLICY", "read_only")
    mcp_read_only_tool_allowlist: frozenset[str] = _env_csv_set(
        "RAG_MCP_READ_ONLY_TOOLS"
    )
    mcp_read_only_unannotated_tool_allowlist: frozenset[str] = _env_csv_set(
    "RAG_MCP_READ_ONLY_UNANNOTATED_TOOLS"
    )

    mcp_catalog_ttl_seconds: int = max(
    1, _env_int("RAG_MCP_CATALOG_TTL_SECONDS", 1800)
    )
    # Semantic MCP tool selection: when lexical matching yields no tool
    # (technical queries like "what is cdn?"), rank tool descriptions by
    # embedding similarity and offer the closest ones. Description embeddings
    # are memoized per catalog; the query embed is one call.
    mcp_semantic_tools_enabled: bool = _env_bool("RAG_MCP_SEMANTIC_TOOLS", "true")
    mcp_semantic_distance: float = _env_float("RAG_MCP_SEMANTIC_DISTANCE", 0.72)

    # --- Retrieval guardrails ---
    top_k: int = _env_int("RAG_TOP_K", 10)
    max_per_doc: int = _env_int("RAG_MAX_PER_DOC", 4)
    # Max cosine distance for a chunk to be considered relevant (pgvector <=>)
    max_distance: float = _env_float("RAG_MAX_DISTANCE", 0.85)
    # Chunks shorter than this are excluded from retrieval. Ultra-short chunks
    # (figure placeholder captions like "Figure: X reference asset.", table
    # header fragments, page refs) embed near-identically to each other and
    # cluster at ~0.49 distance to EVERY query, crowding real content out of
    # the top-k. Real answer-bearing content is never this short.
    min_chunk_chars: int = _env_int("RAG_MIN_CHUNK_CHARS", 80)
    # Optional bounded local reranker over the fused candidate head. Disabled
    # by default: it is only justified when an offline recall/nDCG comparison
    # shows a gain larger than its measured latency cost (the local reranker
    # is deterministic and makes no model call).
    retrieval_rerank_enabled: bool = _env_bool("RAG_RERANK_ENABLED", "false")
    retrieval_rerank_top_n: int = _env_int("RAG_RERANK_TOP_N", 20)
    retrieval_rerank_weight: float = _env_float("RAG_RERANK_WEIGHT", 0.25)

    # --- Semantic cache (response-level, pgvector-backed) ---
    # Repeated questions in the same workspace are served from the cache
    # (exact text match first, then cosine similarity). Tenant-scoped
    # unconditionally; watermark-staled by document versioning.
    semantic_cache_enabled: bool = _env_bool("RAG_SEMANTIC_CACHE_ENABLED", "true")
    # Force a miss — evaluation harness runs set this so benchmarks measure
    # the model, not the cache.
    semantic_cache_bypass: bool = _env_bool("RAG_CACHE_BYPASS", "false")
    # Max cosine distance for a cache hit (1 - similarity ≤ this).
    semantic_cache_threshold: float = _env_float("RAG_SEMANTIC_CACHE_THRESHOLD", 0.08)
    semantic_cache_max_entries: int = _env_int("RAG_SEMANTIC_CACHE_MAX_ENTRIES", 500)

    # --- Token budgeting (chars/4 heuristic; see tokens.py) ---
    max_prompt_tokens: int = _env_int("RAG_MAX_PROMPT_TOKENS", 24000)
    history_share: float = _env_float("RAG_HISTORY_SHARE", 0.20)
    prompt_overhead_tokens: int = _env_int("RAG_PROMPT_OVERHEAD_TOKENS", 400)
    history_recent_turns: int = _env_int("RAG_HISTORY_RECENT_TURNS", 6)

    # --- Multi-intent routing ---
    # The typed routing decision carries up to N self-contained
    # subquestions for compound requests, each executed through its own
    # retrieval flow and merged by one synthesis call.
    max_sub_queries: int = _env_int("RAG_MAX_SUB_QUERIES", 3)

    # --- Input guardrails ---
    max_query_chars: int = _env_int("RAG_MAX_QUERY_CHARS", 2000)
    max_history_turns_fetch: int = _env_int("RAG_HISTORY_MAX_TURNS", 30)

    def validate(self) -> None:
        """Fail fast on incoherent config (mirrors document_service philosophy)."""
        if self.max_output_tokens < 256:
            raise ValueError("RAG_MAX_OUTPUT_TOKENS must be >= 256")
        if self.router_max_output_tokens < 256:
            raise ValueError("RAG_ROUTER_MAX_OUTPUT_TOKENS must be >= 256")
        if self.rewrite_max_output_tokens < 256:
            raise ValueError("RAG_REWRITE_MAX_OUTPUT_TOKENS must be >= 256")
        if self.max_prompt_tokens < self.max_output_tokens + 2000:
            raise ValueError("RAG_MAX_PROMPT_TOKENS too small for output reserve; raise it")
        if not (0.0 < self.history_share < 0.5):
            raise ValueError("RAG_HISTORY_SHARE must be in (0, 0.5)")
        if self.embedding_dimensions <= 0:
            raise ValueError("RAG_EMBEDDING_DIMENSIONS must be positive")
        # Query and ingestion dimensions are one schema invariant: letting
        # them drift independently produces silently unsearchable vectors.
        vector_dimension = _env_int("VECTOR_DIMENSION", 4096)
        if self.embedding_dimensions != vector_dimension:
            raise ValueError(
                "RAG_EMBEDDING_DIMENSIONS must match VECTOR_DIMENSION "
                f"({self.embedding_dimensions} != {vector_dimension})"
            )
        if self.max_sub_queries < 1:
            raise ValueError("RAG_MAX_SUB_QUERIES must be >= 1")
        if self.agent_max_tool_calls_per_response < 1:
            raise ValueError("RAG_AGENT_MAX_TOOL_CALLS_PER_RESPONSE must be >= 1")
        if self.agent_max_tool_calls_per_turn < self.agent_max_tool_calls_per_response:
            raise ValueError(
                "RAG_AGENT_MAX_TOOL_CALLS_PER_TURN must be >= "
                "RAG_AGENT_MAX_TOOL_CALLS_PER_RESPONSE"
            )
        if self.agent_max_mcp_calls_per_server < 1:
            raise ValueError("RAG_AGENT_MAX_MCP_CALLS_PER_SERVER must be >= 1")


@lru_cache
def get_ai_config() -> AIConfig:
    """Cached AI config accessor."""
    return AIConfig()
