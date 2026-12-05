"""AI gateway / RAG configuration, read from environment.

All knobs are env-driven so the deployment can switch providers (Nebius,
future gateways; Jev vs LLM classifier) without code changes.
"""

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


@dataclass(frozen=True)
class AIConfig:
    # --- Generation gateway ---
    gateway_provider: str = os.getenv("AI_GATEWAY_PROVIDER", "nebius")
    nebius_api_key: str = os.getenv("NEBIUS_API_KEY", "")
    nebius_base_url: str = os.getenv("NEBIUS_BASE_URL", "https://api.studio.nebius.ai/v1")
    response_model: str = os.getenv(
        "RAG_RESPONSE_MODEL", "google/gemma-3-27b-it"
    )
    generation_timeout: float = _env_float("RAG_GENERATION_TIMEOUT", 120.0)
    max_output_tokens: int = _env_int("RAG_MAX_OUTPUT_TOKENS", 2000)
    temperature: float = _env_float("RAG_TEMPERATURE", 0.2)

    # --- RAG orchestration mode ---
    # "pipeline" → fixed rewrite→retrieve→generate flow (legacy fallback).
    # "agentic"  → bounded tool-calling loop: the model decides when to search,
    #              re-search, ask the user, reply conversationally, or submit.
    # Default is agentic: MCP tools, query_data and list_documents only exist
    # in the agent loop — a pipeline default would silently drop them for
    # fresh installs.
    rag_mode: str = os.getenv("RAG_MODE", "agentic")
    # Hard cap on agent tool iterations (search/ask/submit requests) per turn.
    agent_max_tool_iterations: int = _env_int("RAG_AGENT_MAX_TOOL_ITERATIONS", 6)
    # Documents returned per list_documents tool page (paginated so a large
    # workspace cannot blow the prompt budget).
    agent_list_documents_page_size: int = _env_int("RAG_AGENT_LIST_DOCS_PAGE_SIZE", 25)

    # --- Pipeline router (RAG_MODE=pipeline only) ---
    # "unified" → ONE structured LLM call per turn producing the standalone
    #             question AND the intent/compound decision (default).
    # "legacy"  → the original two-step flow: rewrite_standalone_question +
    #             intent classifier (Jev → LLM fallback).
    rag_router: str = os.getenv("RAG_ROUTER", "unified")

    # --- Query embedding (must match the chunk table's model + dimension) ---
    embedding_model: str = os.getenv("RAG_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-8B")
    embedding_dimensions: int = _env_int("RAG_EMBEDDING_DIMENSIONS", 4096)
    embedding_timeout: float = _env_float("RAG_EMBEDDING_TIMEOUT", 60.0)

    # --- User MCP integrations (per-user remote HTTP/SSE servers) ---
    mcp_connect_timeout: float = _env_float("RAG_MCP_CONNECT_TIMEOUT", 6.0)
    mcp_tool_timeout: float = _env_float("RAG_MCP_TOOL_TIMEOUT", 30.0)
    mcp_max_tools: int = _env_int("RAG_MCP_MAX_TOOLS", 64)
    # Tool safety policy: "read_only" exposes only tools whose MCP server
    # marked them annotations.readOnlyHint=true (the agent can never trigger
    # external writes/deletes); "all" exposes every discovered tool.
    mcp_tool_policy: str = os.getenv("RAG_MCP_TOOL_POLICY", "read_only")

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

    # --- Intent classification ---
    # "jev" → TypeSafe Jev System-One classifier; "llm" → generation gateway;
    # anything else → skip classification (default intent document_qa).
    intent_classifier: str = os.getenv("INTENT_CLASSIFIER", "jev")
    intent_confidence_floor: float = _env_float("RAG_INTENT_CONFIDENCE_FLOOR", 0.6)
    intent_timeout: float = _env_float("RAG_INTENT_TIMEOUT", 8.0)
    # Official docs name the key JEV_AI_API_KEY; TYPESAFE_* kept as fallback.
    typesafe_api_key: str = os.getenv("JEV_AI_API_KEY", "") or os.getenv(
        "TYPESAFE_API_KEY", ""
    )
    typesafe_base_url: str = os.getenv("JEV_BASE_URL", "") or os.getenv(
        "TYPESAFE_BASE_URL", "https://jev-ai.pro/api"
    )
    typesafe_model: str = os.getenv("TYPESAFE_MODEL", "jev-latest")

    # --- Multi-intent decomposition (compound queries) ---
    # When Jev flags a query as compound, an LLM splits it into up to N
    # self-contained sub-queries, each executed through its own flow.
    max_sub_queries: int = _env_int("RAG_MAX_SUB_QUERIES", 3)

    # --- Input guardrails ---
    max_query_chars: int = _env_int("RAG_MAX_QUERY_CHARS", 2000)
    max_history_turns_fetch: int = _env_int("RAG_HISTORY_MAX_TURNS", 30)

    def validate(self) -> None:
        """Fail fast on incoherent config (mirrors document_service philosophy)."""
        if self.max_output_tokens < 256:
            raise ValueError("RAG_MAX_OUTPUT_TOKENS must be >= 256")
        if self.max_prompt_tokens < self.max_output_tokens + 2000:
            raise ValueError("RAG_MAX_PROMPT_TOKENS too small for output reserve; raise it")
        if not (0.0 < self.history_share < 0.5):
            raise ValueError("RAG_HISTORY_SHARE must be in (0, 0.5)")
        if self.embedding_dimensions <= 0:
            raise ValueError("RAG_EMBEDDING_DIMENSIONS must be positive")
        if self.max_sub_queries < 1:
            raise ValueError("RAG_MAX_SUB_QUERIES must be >= 1")


@lru_cache
def get_ai_config() -> AIConfig:
    """Cached AI config accessor."""
    return AIConfig()
