"""Batching, validation and normalization around an embedding provider."""

from __future__ import annotations

from document_service.chunking.base import DocumentChunk
from document_service.embeddings.base import BaseEmbeddingProvider


class EmbeddingManager:
    def __init__(self, provider: BaseEmbeddingProvider, batch_size: int = 32) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.provider = provider
        self.batch_size = batch_size

    @property
    def dimension(self) -> int:
        return self.provider.dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            batch_vectors = self.provider.embed_documents(batch)
            if len(batch_vectors) != len(batch):
                raise RuntimeError("Embedding provider returned a different number of vectors than inputs")
            for vector in batch_vectors:
                if len(vector) != self.dimension:
                    raise ValueError(
                        f"Embedding dimension mismatch: expected {self.dimension}, got {len(vector)}"
                    )
                vectors.append([float(value) for value in vector])
        return vectors

    def embed_chunks(self, chunks: list[DocumentChunk]) -> list[list[float]]:
        return self.embed_texts([chunk.text for chunk in chunks])

    def embed_query(self, query: str) -> list[float]:
        vector = self.provider.embed_query(query)
        if len(vector) != self.dimension:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self.dimension}, got {len(vector)}"
            )
        return [float(value) for value in vector]
