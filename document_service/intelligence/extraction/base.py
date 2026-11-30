"""Shared contracts for document extraction components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class DocumentExtractionError(RuntimeError):
    """Raised when a document cannot be converted into an extractable form."""


@dataclass(slots=True)
class ExtractionResult:
    source_path: Path
    document: Any
    parser_name: str
    warnings: list[str] = field(default_factory=list)


class BaseDocumentParser(ABC):
    @abstractmethod
    def parse(self, source_path: Path) -> ExtractionResult:
        """Parse one complete input file; implementations must not split it."""
        raise NotImplementedError
