"""Deterministic grounding validation for structured answer blocks.

Grounding is a code judgment, never a prose judgment:

* every block must reference at least one chunk id that was actually
  included in the model's context;
* when the model supplies verbatim quotes, each quote is checked against
  the cited chunk text (normalized whitespace + case) — a quote that does
  not occur in any cited chunk makes the block ungrounded;
* the resulting metrics (citation precision, citation recall, unsupported
  claim rate) are persisted with the answer so citation quality is
  measurable instead of guessed.

No model call and no fuzzy matching: a quote either occurs in its cited
source or it does not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

_WS_RE = re.compile(r"\s+")


def normalize_span(value: str | None) -> str:
    """Whitespace/case-normalized text for deterministic span checks."""
    return _WS_RE.sub(" ", (value or "").strip().casefold())


def quote_matches_chunk(quote: str | None, chunk_text: str | None) -> bool:
    """True when ``quote`` occurs verbatim (normalized) in ``chunk_text``."""
    normalized_quote = normalize_span(quote)
    if not normalized_quote:
        return False
    return normalized_quote in normalize_span(chunk_text)


@dataclass(frozen=True)
class ValidatedBlock:
    """One answer block after reference/quote validation."""

    markdown: str
    chunk_ids: tuple[str, ...]
    quote_verified: bool | None
    evidence_call_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CitationMetrics:
    """Measured citation quality for one answer draft."""

    blocks_total: int
    blocks_grounded: int
    references_total: int
    references_valid: int
    quotes_checked: int
    quotes_verified: int

    @property
    def citation_precision(self) -> float:
        if self.references_total == 0:
            return 1.0
        return self.references_valid / self.references_total

    @property
    def citation_recall(self) -> float:
        if self.blocks_total == 0:
            return 1.0
        return self.blocks_grounded / self.blocks_total

    @property
    def unsupported_claim_rate(self) -> float:
        if self.blocks_total == 0:
            return 0.0
        return (self.blocks_total - self.blocks_grounded) / self.blocks_total

    @property
    def quote_verification_rate(self) -> float:
        if self.quotes_checked == 0:
            return 1.0
        return self.quotes_verified / self.quotes_checked

    def as_dict(self) -> dict[str, Any]:
        return {
            "blocks_total": self.blocks_total,
            "blocks_grounded": self.blocks_grounded,
            "references_total": self.references_total,
            "references_valid": self.references_valid,
            "quotes_checked": self.quotes_checked,
            "quotes_verified": self.quotes_verified,
            "citation_precision": round(self.citation_precision, 6),
            "citation_recall": round(self.citation_recall, 6),
            "unsupported_claim_rate": round(self.unsupported_claim_rate, 6),
            "quote_verification_rate": round(self.quote_verification_rate, 6),
        }


def _block_field(block: Any, name: str, default: Any) -> Any:
    if isinstance(block, dict):
        return block.get(name, default)
    return getattr(block, name, default)


def _chunk_content(chunk: Any) -> str:
    if isinstance(chunk, dict):
        return str(chunk.get("content") or "")
    return str(getattr(chunk, "content", "") or "")


def validate_blocks(
    blocks: Iterable[Any],
    chunks_by_id: dict[str, Any],
    *,
    valid_evidence_ids: set[str] | None = None,
) -> tuple[list[ValidatedBlock], CitationMetrics]:
    """Validate every block against the evidence actually shown to the model.

    ``blocks`` items may be :class:`AnswerBlock` instances or dicts carrying
    ``markdown`` / ``document_chunk_ids`` / ``evidence_call_ids`` / ``quotes``.
    ``chunks_by_id`` maps chunk id to a retrieved chunk object or a
    ``{"content": ...}`` dict. ``valid_evidence_ids`` (when supplied) is the
    set of current-turn tool-call ids that may ground a non-document block.
    """
    validated: list[ValidatedBlock] = []
    blocks_total = 0
    references_total = 0
    references_valid = 0
    quotes_checked = 0
    quotes_verified = 0
    allowed_evidence = valid_evidence_ids or set()

    for block in blocks:
        blocks_total += 1
        markdown = str(_block_field(block, "markdown", "") or "").strip()
        raw_ids = _block_field(block, "document_chunk_ids", []) or []
        refs = [str(chunk_id) for chunk_id in raw_ids]
        references_total += len(refs)
        valid_ids: list[str] = []
        seen: set[str] = set()
        for chunk_id in refs:
            if chunk_id in chunks_by_id and chunk_id not in seen:
                seen.add(chunk_id)
                valid_ids.append(chunk_id)
        references_valid += sum(1 for chunk_id in refs if chunk_id in chunks_by_id)

        raw_evidence = _block_field(block, "evidence_call_ids", []) or []
        evidence_refs = [str(value) for value in raw_evidence]
        valid_evidence: list[str] = []
        seen_evidence: set[str] = set()
        for call_id in evidence_refs:
            if call_id in allowed_evidence and call_id not in seen_evidence:
                seen_evidence.add(call_id)
                valid_evidence.append(call_id)
        references_total += len(evidence_refs)
        references_valid += sum(
            1 for call_id in evidence_refs if call_id in allowed_evidence
        )

        quotes = [
            str(quote)
            for quote in (_block_field(block, "quotes", []) or [])
            if str(quote).strip()
        ]
        quotes_checked += len(quotes)
        quote_verified: bool | None = None
        if quotes:
            verified_count = 0
            for quote in quotes:
                if any(
                    quote_matches_chunk(quote, _chunk_content(chunks_by_id[chunk_id]))
                    for chunk_id in valid_ids
                ):
                    verified_count += 1
            quotes_verified += verified_count
            quote_verified = verified_count > 0

        grounded = bool(markdown and (valid_ids or valid_evidence))
        if quotes and quote_verified is not True:
            grounded = False
        if not grounded:
            continue
        validated.append(ValidatedBlock(
            markdown=markdown,
            chunk_ids=tuple(valid_ids),
            quote_verified=quote_verified,
            evidence_call_ids=tuple(valid_evidence),
        ))

    metrics = CitationMetrics(
        blocks_total=blocks_total,
        blocks_grounded=len(validated),
        references_total=references_total,
        references_valid=references_valid,
        quotes_checked=quotes_checked,
        quotes_verified=quotes_verified,
    )
    return validated, metrics
