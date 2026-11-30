"""Shared chunk model and chunker interface."""

from __future__ import annotations

import math
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

from document_service.intelligence.canonical.document import CanonicalDocument


def estimate_tokens(text: str) -> int:
    """Cheap conservative estimate; replace with the embedding tokenizer if needed."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


@dataclass(slots=True)
class DocumentChunk:
    chunk_id: str
    text: str
    chunk_type: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, text: str, chunk_type: str, metadata: dict[str, Any] | None = None) -> DocumentChunk:
        return cls(
            chunk_id=uuid.uuid4().hex,
            text=text,
            chunk_type=chunk_type,
            token_count=estimate_tokens(text),
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseChunker(ABC):
    @abstractmethod
    def chunk_document(self, document: CanonicalDocument) -> list[DocumentChunk]:
        raise NotImplementedError
