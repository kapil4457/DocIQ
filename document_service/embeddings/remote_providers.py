"""Remote embedding providers for the ingestion pipeline (OpenAI-compatible APIs).

Mirrors intelligence/routing/vision_providers.py: a generic OpenAI-compatible
client, a Nebius Token Factory subclass, and a registry keyed by
EMBEDDING_PROVIDER. Adding a vendor = one class + one registry entry.

Unlike the vision fallback (optional enhancement), the embedding provider
defines the vector space of everything in pgvector - silently switching
providers would corrupt retrieval, so a misconfigured remote provider RAISES
instead of degrading. Callers decide how to handle it.
"""

from __future__ import annotations

import logging
import time
from typing import Callable

import requests

from document_service.embeddings.base import BaseEmbeddingProvider

logger = logging.getLogger(__name__)


class EmbeddingProviderError(RuntimeError):
    """Raised when a remote embedding provider cannot complete a request."""


class OpenAICompatibleEmbeddingProvider(BaseEmbeddingProvider):
    """Embeddings from any OpenAI-compatible /embeddings endpoint.

    The ``dimension`` property lazily probes the API with one short text the
    first time it is accessed and memoizes the result - this both reports the
    true vector size (catching servers that ignore a ``dimensions`` override)
    and validates auth/connectivity at startup rather than mid-ingestion.
    """

    RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
    MAX_ATTEMPTS = 3
    RETRY_BACKOFF_SECONDS = 2.0
    PROBE_TEXT = "docusama dimension probe"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 120.0,
        dimensions: int | None = None,
    ) -> None:
        base_url = (base_url or "").rstrip("/")
        if not base_url:
            raise EmbeddingProviderError("base_url is required")
        if not api_key:
            raise EmbeddingProviderError("api_key is required")
        if not model:
            raise EmbeddingProviderError("model is required")
        if dimensions is not None and dimensions < 2:
            raise EmbeddingProviderError("dimensions must be a positive integer >= 2")
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = float(timeout_seconds)
        self.dimensions_requested = dimensions
        self._session = requests.Session()
        self._dimension: int | None = None
        # Cumulative API usage; the pipeline reads these after embedding to
        # build extraction_metrics. Token counts only (no USD math).
        self.total_prompt_tokens: int = 0
        self.total_requests: int = 0

    # -- BaseEmbeddingProvider ----------------------------------------------

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            vectors = self.embed_documents([self.PROBE_TEXT])
            self._dimension = len(vectors[0])
            if self.dimensions_requested and self._dimension != self.dimensions_requested:
                logger.warning(
                    "Embedding API ignored the dimensions=%d parameter and returned %d-dim vectors",
                    self.dimensions_requested, self._dimension,
                )
            logger.info("Embedding provider dimension resolved: %d", self._dimension)
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload: dict = {"model": self.model, "input": texts}
        if self.dimensions_requested:
            payload["dimensions"] = self.dimensions_requested
        data = self._request(payload)
        # Responses are not guaranteed to be index-ordered; restore order.
        vectors = sorted(data, key=lambda item: item.get("index", 0))
        if len(vectors) != len(texts):
            raise EmbeddingProviderError(
                f"Embedding API returned {len(vectors)} vectors for {len(texts)} inputs"
            )
        return [[float(v) for v in item["embedding"]] for item in vectors]

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise EmbeddingProviderError("Query text cannot be empty")
        return self.embed_documents([text])[0]

    # -- internals -----------------------------------------------------------

    def _request(self, payload: dict) -> list[dict]:
        last_error: Exception | None = None
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                response = self._session.post(
                    f"{self.base_url}/embeddings",
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    timeout=self.timeout_seconds,
                )
                if response.status_code == 200:
                    body = response.json()
                    data = body.get("data")
                    if not isinstance(data, list) or not data:
                        raise EmbeddingProviderError(
                            f"Unexpected embedding response shape: {str(body)[:300]}"
                        )
                    usage = body.get("usage") or {}
                    self.total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.total_requests += 1
                    return data
                if response.status_code in self.RETRYABLE_STATUS:
                    last_error = EmbeddingProviderError(
                        f"HTTP {response.status_code}: {response.text[:300]}"
                    )
                else:
                    # Non-retryable (auth, bad model, ...): fail immediately.
                    raise EmbeddingProviderError(
                        f"HTTP {response.status_code}: {response.text[:300]}"
                    )
            except requests.RequestException as exc:
                last_error = exc

            if attempt < self.MAX_ATTEMPTS:
                delay = self.RETRY_BACKOFF_SECONDS * attempt
                logger.warning(
                    "Embedding API attempt %d/%d failed (%s); retrying in %.1fs",
                    attempt, self.MAX_ATTEMPTS, last_error, delay,
                )
                time.sleep(delay)

        raise EmbeddingProviderError(
            f"Embedding request failed after {self.MAX_ATTEMPTS} attempts: {last_error}"
        ) from last_error


class NebiusEmbeddingProvider(OpenAICompatibleEmbeddingProvider):
    """Nebius Token Factory (OpenAI-compatible) embedding provider."""

    DEFAULT_BASE_URL = "https://api.studio.nebius.ai/v1"
    DEFAULT_MODEL = "Qwen/Qwen3-Embedding-8B"

    def __init__(self, api_key: str, model: str, base_url: str = DEFAULT_BASE_URL, **kwargs) -> None:
        super().__init__(base_url=base_url, api_key=api_key, model=model, **kwargs)


# Extension point: register new vendors here.
PROVIDER_REGISTRY: dict[str, Callable[[], BaseEmbeddingProvider]] = {}


def _build_nebius() -> NebiusEmbeddingProvider:
    from document_service.config import get_settings

    settings = get_settings()
    return NebiusEmbeddingProvider(
        api_key=settings.nebius_api_key,
        model=settings.embedding_model,
        base_url=settings.nebius_base_url,
        timeout_seconds=settings.embedding_timeout,
        dimensions=settings.embedding_dimensions or None,
    )


PROVIDER_REGISTRY["nebius"] = _build_nebius


def build_remote_embedding_provider() -> BaseEmbeddingProvider | None:
    """Build the configured remote embedding provider, or None to use local.

    RAISES (never degrades silently) when EMBEDDING_PROVIDER names a provider
    that is unknown or misconfigured: the embedding provider determines the
    vector space of indexed chunks, and quietly switching providers mid-life
    would corrupt retrieval consistency.
    """
    from document_service.config import get_settings

    provider_name = (get_settings().embedding_provider or "").strip().lower()
    if not provider_name or provider_name in {"none", "local"}:
        return None

    factory = PROVIDER_REGISTRY.get(provider_name)
    if factory is None:
        raise EmbeddingProviderError(
            f"Unknown EMBEDDING_PROVIDER {provider_name!r} "
            f"(available: {', '.join(sorted(PROVIDER_REGISTRY))})"
        )
    provider = factory()
    # Pricing/ledger identity: which vendor serves this model — the same
    # model name can be priced differently per provider.
    provider.provider_name = provider_name
    return provider
