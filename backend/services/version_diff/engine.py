"""Deterministic document-version diff engine.

Source of truth is STRUCTURAL comparison over canonical document snapshots
(R2: derived/<version_id>/canonical_document.json). The LLM only interprets
the structured result — it never decides whether content changed.

Matching pipeline:
1. EXACT pass — normalized-text hash on (element_type, text) for text
   elements; content-hash match for tables.
2. SEMANTIC pass — remaining unmatched elements are paired by embedding
   cosine similarity (rename/rewrite/move detection) above SIM_THRESHOLD.
3. Leftovers are added (new version) / removed (old version). Matched pairs
   whose relative position changed are flagged as moved.

Table diffs: rows are keyed by their joined cell values; added/removed rows
fall out of the key sets, matched rows diff cell-by-cell.
"""

from __future__ import annotations

import hashlib
import json
import re
import logging
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger("app.services.version_diff")

_SIM_THRESHOLD = 0.75
_TEXT_EXCERPT = 600
_MAX_EMBED_ITEMS = 400  # cap the semantic pass per side
# Result payload version: bump when the diff algorithm or cache contract
# changes. Cached rows carrying another version are recomputed, never served.
DIFF_RESULT_VERSION = 2
# Semantic pass outcomes, persisted with the result so the cache can refuse
# to serve a degraded (exact-only) diff as if it were complete.
SEMANTIC_NOT_REQUESTED = "not_requested"
SEMANTIC_COMPLETE = "complete"
SEMANTIC_UNAVAILABLE = "unavailable"


def estimate_embedding_round_trips(text_count: int, per_call: int = _MAX_EMBED_ITEMS) -> int:
    """How many embedding provider calls the semantic pass needs (≤2)."""
    if text_count <= 0:
        return 0
    return max(1, min(2, (text_count + per_call - 1) // per_call))


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _excerpt(text: str) -> str:
    text = (text or "").strip()
    return text if len(text) <= _TEXT_EXCERPT else text[:_TEXT_EXCERPT] + "…"


def _element_fingerprint(element: dict) -> str:
    """Content identity for exact matching (ids are docling positions, not
    stable across versions)."""
    if element.get("table_data"):
        payload = json.dumps(_table_rows(element["table_data"]), ensure_ascii=False, sort_keys=True)
    else:
        payload = _norm(element.get("text", ""))
    return f'{element.get("element_type", "?")}:{hashlib.sha1(payload.encode()).hexdigest()[:16]}'


def _table_text_representation(table_data: dict) -> str:
    """Semantic-matching text for tables: headers + cell values. The CSV
    fallback path produces table elements with EMPTY text, so a content-hash
    fingerprint would be embedded — two versions of the same modified table
    would never match semantically and get misreported as removed+added
    instead of being granularly diffed."""
    rows = _table_rows(table_data)
    if not rows:
        return ""
    header = rows[0] if any(v.strip() for v in rows[0]) else []
    lines = [" | ".join(v for v in header if v.strip())] if header else []
    lines.extend(" | ".join(v for v in row if v.strip()) for row in rows[1:])
    return "\n".join(lines)[:2000]


def _semantic_text(element: dict) -> str:
    """Text used for semantic matching: element text, or the table's header +
    cell content for text-less table elements (CSV fallback)."""
    text = _norm(element.get("text", ""))
    if text:
        return text
    if element.get("table_data"):
        return _norm(_table_text_representation(element["table_data"]))
    return _element_fingerprint(element)


def _table_rows(table_data: dict) -> list[list[str]]:
    """Rebuild the row grid (same semantics as TabularChunker)."""
    cells = table_data.get("cells", [])
    rows_count = int(table_data.get("num_rows", 0) or 0)
    cols_count = int(table_data.get("num_cols", 0) or 0)
    if not cells or rows_count <= 0 or cols_count <= 0:
        return []
    grid = [["" for _ in range(cols_count)] for _ in range(rows_count)]
    for cell in cells:
        row, col = cell.get("row"), cell.get("column")
        if row is None or col is None:
            continue
        row, col = int(row), int(col)
        if 0 <= row < rows_count and 0 <= col < cols_count:
            grid[row][col] = str(cell.get("text", ""))
    return grid


def _row_key(row: list[str]) -> str:
    return hashlib.sha1(json.dumps([v.strip() for v in row]).encode()).hexdigest()[:16]


@dataclass
class VersionDiff:
    """Structured diff between two canonical versions."""

    from_version: str
    to_version: str
    added: list[dict] = field(default_factory=list)
    removed: list[dict] = field(default_factory=list)
    modified: list[dict] = field(default_factory=list)
    moved: list[dict] = field(default_factory=list)
    tables: list[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    # complete | unavailable | not_requested — degraded diffs are never
    # cached as complete (see service.compare_versions).
    semantic_status: str = SEMANTIC_NOT_REQUESTED

    def to_dict(self) -> dict:
        return {
            "from_version": self.from_version,
            "to_version": self.to_version,
            "diff_version": DIFF_RESULT_VERSION,
            "semantic_status": self.semantic_status,
            "summary": self.summary,
            "added": self.added,
            "removed": self.removed,
            "modified": self.modified,
            "moved": self.moved,
            "tables": self.tables,
        }


def diff_canonical_documents(
    old: dict,
    new: dict,
    *,
    from_version: str,
    to_version: str,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    scope: list[str] | None = None,
) -> VersionDiff:
    """Compare two canonical snapshots. `scope` (optional) filters elements to
    those whose text contains any of the given terms (case-insensitive).

    `embed_fn` receives ONE list of all semantic-pass texts (old side then
    new side, each capped) and must return one vector per input, in order.
    The engine issues at most two bounded batch calls for a diff.
    """
    old_elements = [e for e in (old.get("elements") or []) if isinstance(e, dict)]
    new_elements = [e for e in (new.get("elements") or []) if isinstance(e, dict)]

    if scope:
        terms = [_norm(t) for t in scope if _norm(t)]
        if terms:
            old_elements = [e for e in old_elements if any(t in _norm(e.get("text", "")) for t in terms)]
            new_elements = [e for e in new_elements if any(t in _norm(e.get("text", "")) for t in terms)]

    diff = VersionDiff(from_version=from_version, to_version=to_version)
    diff.semantic_status = _match_elements(old_elements, new_elements, diff, embed_fn)
    diff.summary = {
        "added": len(diff.added),
        "removed": len(diff.removed),
        "modified": len(diff.modified),
        "moved": len(diff.moved),
        "tables_changed": len(diff.tables),
    }
    return diff


def _propagated_embedding_errors() -> tuple[type[BaseException], ...]:
    """Failures that must abort the comparison instead of degrading it:
    caller cancellation and credit/accounting failures are not "semantic
    matching unavailable" — they are turn-level outcomes."""
    from services.ai.gateways.base import GatewayCancelled
    errors: list[type[BaseException]] = [GatewayCancelled]
    try:
        from services.ai.credits.service import AiCreditsExhaustedError

        errors.append(AiCreditsExhaustedError)
    except ImportError:  # optional dependency at worker/test boundaries
        logger.debug("Credit error type unavailable for diff propagation")
    try:
        from services.ai.gateway.policy import AiUsageAccountingError

        errors.append(AiUsageAccountingError)
    except ImportError:  # optional dependency at worker/test boundaries
        logger.debug("Accounting error type unavailable for diff propagation")
    return tuple(errors)


def _validated_vectors(vectors, expected: int) -> list[list[float]] | None:
    """Return the batch when it is usable, else None.

    Contract: exactly `expected` vectors, input order preserved, every vector
    non-empty and dimensionally consistent. A malformed batch must never be
    silently paired with the wrong text.
    """
    import math

    if not isinstance(vectors, (list, tuple)) or len(vectors) != expected:
        return None
    dimension = None
    out: list[list[float]] = []
    for vector in vectors:
        if not isinstance(vector, (list, tuple)) or not vector:
            return None
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            return None
        parsed: list[float] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            as_float = float(value)
            if not math.isfinite(as_float):
                return None
            parsed.append(as_float)
        out.append(parsed)
    return out


def _embed_semantic_texts(embed_fn, texts: list[str]) -> list[list[float]] | None:
    """Embed all semantic texts in at most two bounded provider calls.

    Cancellation/credit failures propagate. Any other provider failure — or a
    malformed/incomplete batch — marks semantic matching unavailable.
    """
    if not texts:
        return []
    propagate = _propagated_embedding_errors()
    chunks: list[list[str]] = []
    for start in range(0, len(texts), _MAX_EMBED_ITEMS):
        chunks.append(texts[start:start + _MAX_EMBED_ITEMS])
    if len(chunks) > 2:
        # Both sides are capped at _MAX_EMBED_ITEMS (800 total) — >2 chunks
        # can only come from a caller bypassing the caps.
        return None
    vectors: list[list[float]] = []
    try:
        for chunk in chunks:
            batch = embed_fn(chunk)
            validated = _validated_vectors(batch, len(chunk))
            if validated is None:
                logger.warning(
                    "Semantic match skipped: embedding batch contract violated "
                    "(%d inputs)", len(chunk),
                )
                return None
            vectors.extend(validated)
    except propagate:
        raise
    except Exception as exc:  # noqa: BLE001 — degrade to exact-only matching
        logger.warning("Semantic match skipped (embedding failed): %s", exc)
        return None
    return vectors


def _match_elements(old_elements, new_elements, diff: VersionDiff, embed_fn) -> str:
    """Match elements; returns the semantic-pass status."""
    # Pass 1: exact content match.
    old_index: dict[str, list[int]] = {}
    for old_pos, element in enumerate(old_elements):
        old_index.setdefault(_element_fingerprint(element), []).append(old_pos)
    matched_old: set[int] = set()   # positions into old_elements
    matched_new: set[int] = set()
    pairs: list[tuple[int, int, float]] = []  # (old_pos, new_pos, similarity)

    for new_pos, new_el in enumerate(new_elements):
        fp = _element_fingerprint(new_el)
        old_pos = next((i for i in old_index.get(fp, []) if i not in matched_old), None)
        if old_pos is None:
            continue
        matched_old.add(old_pos)
        matched_new.add(new_pos)
        pairs.append((old_pos, new_pos, 1.0))

    # Pass 2: semantic match on the leftovers (renamed/rewritten/moved).
    # TYPE COMPATIBILITY: tables only match tables; text elements only match
    # their own canonical type — a payment-terms TABLE must never be paired
    # with a payment-terms PARAGRAPH (that pairing would fall through to
    # text-diff handling and lose the table-level changes entirely).
    remaining_old = [i for i in range(len(old_elements)) if i not in matched_old]
    remaining_new = [i for i in range(len(new_elements)) if i not in matched_new]
    # Exact matching already accounted for every element: the diff is
    # complete for the semantic contract even though no embedding was
    # needed (and it is cacheable as complete).
    semantic_status = SEMANTIC_COMPLETE if embed_fn else SEMANTIC_NOT_REQUESTED
    if embed_fn and remaining_old and remaining_new:

        def _match_type(element: dict) -> str:
            return "table" if element.get("table_data") else str(element.get("element_type", "?"))

        # Embed UNIQUE element texts PER SIDE (capped per side, not per pair —
        # the pair cap stranded all but the first few old elements of large
        # documents, misclassifying them as added/removed). Repeated texts are
        # deduplicated; elements past the cap fall to added/removed (bounded
        # cost per diff).
        old_texts: list[str] = []
        old_vec_index: dict[int, int] = {}
        seen: dict[str, int] = {}
        for oi in remaining_old:
            t = _semantic_text(old_elements[oi])
            idx = seen.get(t)
            if idx is None:
                idx = len(old_texts)
                seen[t] = idx
                old_texts.append(t)
            old_vec_index[oi] = idx
        new_texts: list[str] = []
        new_vec_index: dict[int, int] = {}
        seen_new: dict[str, int] = {}
        for ni in remaining_new:
            t = _semantic_text(new_elements[ni])
            idx = seen_new.get(t)
            if idx is None:
                idx = len(new_texts)
                seen_new[t] = idx
                new_texts.append(t)
            new_vec_index[ni] = idx
        if len(old_texts) > _MAX_EMBED_ITEMS or len(new_texts) > _MAX_EMBED_ITEMS:
            logger.warning(
                "Version diff: %d/%d unique texts exceed the semantic cap (%d) — "
                "excess unmatched elements fall to added/removed",
                len(old_texts), len(new_texts), _MAX_EMBED_ITEMS,
            )
        old_texts = old_texts[: _MAX_EMBED_ITEMS]
        new_texts = new_texts[: _MAX_EMBED_ITEMS]
        # drop index entries beyond the caps
        old_vec_index = {k: v for k, v in old_vec_index.items() if v < len(old_texts)}
        new_vec_index = {k: v for k, v in new_vec_index.items() if v < len(new_texts)}
        combined = old_texts + new_texts
        all_vectors = _embed_semantic_texts(embed_fn, combined)
        if all_vectors is not None:
            semantic_status = SEMANTIC_COMPLETE
            split = len(old_texts)
            old_vecs = all_vectors[:split]
            new_vecs = all_vectors[split:]
            scored = []
            for oi in remaining_old:
                if oi not in old_vec_index:
                    continue
                old_vec = old_vecs[old_vec_index[oi]]
                for ni in remaining_new:
                    if ni not in new_vec_index:
                        continue
                    if _match_type(old_elements[oi]) != _match_type(new_elements[ni]):
                        continue
                    sim = _cosine(old_vec, new_vecs[new_vec_index[ni]])
                    if sim >= _SIM_THRESHOLD:
                        scored.append((sim, oi, ni))
            scored.sort(reverse=True)
            used_old: set[int] = set()
            used_new: set[int] = set()
            for sim, old_pos, new_pos in scored:
                if old_pos in used_old or new_pos in used_new:
                    continue
                used_old.add(old_pos)
                used_new.add(new_pos)
                matched_old.add(old_pos)
                matched_new.add(new_pos)
                pairs.append((old_pos, new_pos, sim))
        else:
            semantic_status = SEMANTIC_UNAVAILABLE

    # Removed (old only) / added (new only). Unmatched tables are reported
    # too (a whole table appearing/disappearing is a real change).
    for i, element in enumerate(old_elements):
        if i not in matched_old:
            entry = _entry(element, from_version=diff.from_version)
            if element.get("table_data"):
                rows = _table_rows(element["table_data"])
                entry["type"] = "table"
                entry["table"] = {"rows_removed": rows[:20], "total_rows_removed": len(rows)}
            diff.removed.append(entry)
    for i, element in enumerate(new_elements):
        if i not in matched_new:
            entry = _entry(element, from_version=diff.to_version)
            if element.get("table_data"):
                rows = _table_rows(element["table_data"])
                entry["type"] = "table"
                entry["table"] = {"rows_added": rows[:20], "total_rows_added": len(rows)}
            diff.added.append(entry)

    # Modified / moved / table diffs for matched pairs.
    for old_pos, new_pos, sim in pairs:
        old_el, new_el = old_elements[old_pos], new_elements[new_pos]
        if old_el.get("table_data") and new_el.get("table_data"):
            table_diff = _diff_tables(old_el["table_data"], new_el["table_data"])
            if table_diff:
                table_diff["element_id"] = new_el.get("element_id")
                table_diff["label"] = new_el.get("label") or old_el.get("label")
                table_diff["page"] = (new_el.get("page_numbers") or [None])[0]
                diff.tables.append(table_diff)
            continue
        old_text, new_text = old_el.get("text", ""), new_el.get("text", "")
        changed = sim < 1.0 or _norm(old_text) != _norm(new_text)
        if not changed:
            # identical content — detect pure moves
            if _position_changed(old_el, old_elements, new_el, new_elements):
                diff.moved.append({
                    "element_id": new_el.get("element_id"),
                    "type": new_el.get("element_type"),
                    "text_excerpt": _excerpt(old_text),
                    "from": _position_ref(old_el, old_elements),
                    "to": _position_ref(new_el, new_elements),
                    "page": (new_el.get("page_numbers") or [None])[0],
                })
            continue
        entry = {
            "element_id": new_el.get("element_id"),
            "matched_element_id": old_el.get("element_id"),
            "type": new_el.get("element_type"),
            "old_text": _excerpt(old_text),
            "new_text": _excerpt(new_text),
            "similarity": round(min(sim, 1.0), 4),
            "page": (new_el.get("page_numbers") or [None])[0],
        }
        if _position_changed(old_el, old_elements, new_el, new_elements):
            entry["moved_from"] = _position_ref(old_el, old_elements)
        diff.modified.append(entry)
    return semantic_status


def _entry(element: dict, from_version: str) -> dict:
    return {
        "element_id": element.get("element_id"),
        "type": element.get("element_type"),
        "text_excerpt": _excerpt(element.get("text", "")),
        "page": (element.get("page_numbers") or [None])[0],
        "version": from_version,
    }


def _position_ref(element: dict, elements: list[dict]) -> str:
    """Human-readable anchor: the nearest preceding heading (or index)."""
    order = element.get("order", 0)
    heading = ""
    for candidate in elements:
        if candidate.get("order", 0) >= order:
            break
        if candidate.get("element_type") == "heading" and candidate.get("text"):
            heading = candidate["text"].strip()
    return heading or f"position {order}"


def _position_changed(old_el, old_elements, new_el, new_elements) -> bool:
    return _position_ref(old_el, old_elements) != _position_ref(new_el, new_elements)


def _diff_tables(old_table: dict, new_table: dict) -> dict | None:
    old_rows = _table_rows(old_table)
    new_rows = _table_rows(new_table)
    if not old_rows or not new_rows:
        return None

    old_keys = {_row_key(r): (i, r) for i, r in enumerate(old_rows)}
    new_keys = {_row_key(r): (i, r) for i, r in enumerate(new_rows)}

    added_rows = [r for k, (_, r) in new_keys.items() if k not in old_keys]
    removed_rows = [r for k, (_, r) in old_keys.items() if k not in new_keys]

    def _cell_entry(before: str, after: str, col: int, row_ref: list[str]) -> dict:
        return {
            "col": col,
            "before": before,
            "after": after,
            # Context for scoped filtering + the LLM's explanation: the row's
            # first cell (its label) and the column header (first row).
            "row_label": (row_ref[0] if row_ref else "") or None,
            "column_header": (new_rows[0][col] if new_rows and len(new_rows[0]) > col else "") or None,
        }

    changed_cells = []
    for key in new_keys:
        if key not in old_keys:
            continue
        _, old_row = old_keys[key]
        _, new_row = new_keys[key]
        for col, (before, after) in enumerate(zip(old_row, new_row)):
            if _norm(before) != _norm(after):
                changed_cells.append(_cell_entry(before, after, col, new_row))

    # Reconciliation: a row whose edit changed its key looks like add+remove.
    # Pair leftover added/removed rows by cell overlap; matched pairs become
    # cell-level changes instead.
    still_added: list[list[str]] = []
    still_removed: list[list[str]] = []
    used_removed: set[int] = set()
    for added in added_rows:
        best_key, best_score = None, 0.0
        added_cells = {_norm(v) for v in added if v.strip()}
        for ri, removed in enumerate(removed_rows):
            if ri in used_removed:
                continue
            removed_cells = {_norm(v) for v in removed if v.strip()}
            union = added_cells | removed_cells
            score = len(added_cells & removed_cells) / len(union) if union else 0.0
            if score > best_score:
                best_key, best_score = ri, score
        if best_key is not None and best_score >= 0.3:
            used_removed.add(best_key)
            removed = removed_rows[best_key]
            for col, (before, after) in enumerate(zip(removed, added)):
                if _norm(before) != _norm(after):
                    changed_cells.append(_cell_entry(before, after, col, added))
        else:
            still_added.append(added)
    still_removed = [r for ri, r in enumerate(removed_rows) if ri not in used_removed]

    result = {
        "rows_added": still_added[:20],
        "rows_removed": still_removed[:20],
        "cells_changed": changed_cells[:40],
        "total_rows_added": len(still_added),
        "total_rows_removed": len(still_removed),
        "total_cells_changed": len(changed_cells),
    }
    if not (still_added or still_removed or changed_cells):
        return None
    return result


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    if not na or not nb:
        return 0.0
    return dot / (na * nb)


def filter_diff_result(result: dict, scope: list[str]) -> dict:
    """Apply a scope filter (section/clause/topic terms) to an ALREADY-COMPUTED
    full diff. Table entries match when any of their cells (added/removed/
    changed) contains a scope term — not just element text (review finding:
    scoped table comparisons)."""
    terms = [_norm(t) for t in (scope or []) if _norm(t)]
    if not terms:
        return result

    def _table_text(table: dict) -> str:
        parts: list[str] = []
        parts.extend(str(cell) for row in (table.get("rows_added") or []) for cell in row)
        parts.extend(str(cell) for row in (table.get("rows_removed") or []) for cell in row)
        for cell in (table.get("cells_changed") or []):
            parts.append(str(cell.get("before", "")))
            parts.append(str(cell.get("after", "")))
            parts.append(str(cell.get("row_label") or ""))
            parts.append(str(cell.get("column_header") or ""))
        return " ".join(parts)

    def _entry_matches(entry: dict) -> bool:
        text = " ".join([
            entry.get("text_excerpt", "") or "",
            entry.get("old_text", "") or "",
            entry.get("new_text", "") or "",
            _table_text(entry.get("table") or {}),
        ])
        return any(t in _norm(text) for t in terms)

    out = {**result}
    out["added"] = [e for e in result.get("added", []) if _entry_matches(e)]
    out["removed"] = [e for e in result.get("removed", []) if _entry_matches(e)]
    out["modified"] = [e for e in result.get("modified", []) if _entry_matches(e)]
    out["moved"] = [e for e in result.get("moved", []) if _entry_matches(e)]
    out["tables"] = [t for t in result.get("tables", []) if _entry_matches({"table": t})]
    out["summary"] = {
        "added": len(out["added"]),
        "removed": len(out["removed"]),
        "modified": len(out["modified"]),
        "moved": len(out["moved"]),
        "tables_changed": len(out["tables"]),
    }
    return out
