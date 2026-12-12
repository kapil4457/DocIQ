"""Typed contracts for structured model I/O.

The chat pipeline asks the model for JSON-shaped decisions (turn routing)
and JSON-shaped final answers. Both cross a strict boundary defined here:

  * ``TurnDecision`` — one routing judgment: standalone question, intent,
    source of truth, confidence and subquestions. Routing judgment belongs
    to the model; dispatch on the typed result is deterministic code.
  * ``AnswerDraft`` — one final answer: an explicit status plus ordered
    blocks, each carrying validated document chunk / evidence call
    references. Grounding is declared by reference, never parsed out of
    prose markers.

Every payload is parsed exactly once as standard JSON and validated by a
strict Pydantic model (``extra="forbid"``, enum/length/count bounds).
There is deliberately no brace slicing, code-fence stripping or repair
path: malformed or truncated model output is rejected, never fixed into
an executable decision.
"""

from __future__ import annotations

import copy
import json
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class StructuredOutputError(ValueError):
    """A model response did not satisfy its requested JSON schema.

    Raised instead of repairing/fence-stripping output. The failure detail
    is bounded and safe to log; callers fail open on their own terms.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(f"structured output rejected: {reason}")
        self.reason = reason


class _StrictModel(BaseModel):
    """Base for every model-facing contract: unknown keys are rejected."""

    model_config = ConfigDict(extra="forbid")


# --- turn routing (S1) ----------------------------------------------------------


# Persisted intent labels for chat rows (historical values — the typed
# decisions above map onto these for storage and UI compatibility).
INTENT_DOCUMENT_QA = "document_qa"
INTENT_VERSION_COMPARISON = "version_comparison"
INTENT_SMALL_TALK = "small_talk"
# Back-compat alias: legacy rows and older code paths still reference it.
INTENT_CHIT_CHAT = INTENT_SMALL_TALK


def persisted_intent_label(intent: str) -> str:
    """Map a typed routing intent onto the label persisted on chat rows.

    Social and capability turns were always recorded as chit-chat;
    inventory and self-profile questions were always recorded as
    document_qa. The typed router decisions keep those storage labels
    stable.
    """
    if intent in ("small_talk", "capability"):
        return INTENT_CHIT_CHAT
    return INTENT_DOCUMENT_QA


class SubQueryPlan(_StrictModel):
    """One self-contained part of a compound question."""

    question: str = Field(min_length=1, max_length=2000)
    intent: Literal["document_qa", "version_comparison"] = "document_qa"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class TurnDecision(_StrictModel):
    """One turn's routing judgment, produced by the unified router.

    ``intent`` is the typed disposition the orchestrator dispatches on:

    * ``small_talk`` — greetings, thanks and social chat; answered
      conversationally, never from parametric knowledge.
    * ``capability`` — questions about the assistant itself ("what can
      you do?"); answered from runtime metadata.
    * ``inventory`` — the caller asks which documents exist; answered by
      a code-rendered list.
    * ``self_profile`` — the caller asks about their own record; answered
      from the scoped profile view.
    * ``document_qa`` — everything else; retrieval evidence is required.

    ``source`` picks the knowledge source (documents / mcp / hybrid /
    runtime / uncertain). ``subqueries`` carries the decomposed parts of
    a compound question (empty for simple ones); ``clarification`` is an
    optional model note that the turn needs user input before it can be
    answered. ``router`` records the provenance of the decision
    (``unified`` or ``unified_fallback``) and is never sent to the model.
    """

    standalone_question: str = Field(min_length=1, max_length=2000)
    intent: Literal[
        "small_talk", "capability", "inventory", "self_profile", "document_qa"
    ]
    source: Literal["documents", "mcp", "hybrid", "runtime", "uncertain"] = "documents"
    confidence: float = Field(ge=0.0, le=1.0)
    subqueries: list[SubQueryPlan] = Field(default_factory=list, max_length=5)
    clarification: str | None = Field(default=None, max_length=2000)
    # Provenance, server-side only (excluded from the wire schema below).
    router: str = Field(default="unified", exclude=True)

    def model_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"router"})


def turn_decision_schema() -> dict[str, Any]:
    """Wire JSON Schema for the router's structured output.

    Built from the model's own schema so field bounds cannot drift from
    the validator; ``router`` is provenance and never leaves the server.
    """
    schema = TurnDecision.model_json_schema()
    properties = schema.get("properties") or {}
    properties.pop("router", None)
    if properties:
        schema["required"] = [name for name in schema.get("required", [])
                               if name != "router"]
        if not schema["required"]:
            schema.pop("required")
    schema["additionalProperties"] = False
    return _inline_local_defs(schema)


# --- final answers (S3) ---------------------------------------------------------


class AnswerStatus(str, Enum):
    """Outcome of one answer, declared by the model, never parsed from
    phrasing. ``not_found`` renders the canned no-coverage reply;
    ``needs_info`` carries exactly one clarifying question."""

    ANSWERED = "answered"
    PARTIAL = "partial"
    NOT_FOUND = "not_found"
    NEEDS_INFO = "needs_info"


class AnswerBlock(_StrictModel):
    """One ordered answer block.

    ``document_chunk_ids`` and ``evidence_call_ids`` are REFERENCES, not
    prose: they are validated against the chunks actually retrieved and
    the tools actually executed this turn before anything is rendered.
    A block the model cannot ground must not be invented here — it
    either cites real evidence or the whole draft reports
    ``not_found``/``needs_info``.
    """

    markdown: str = Field(min_length=1, max_length=100_000)
    document_chunk_ids: list[str] = Field(default_factory=list, max_length=50)
    evidence_call_ids: list[str] = Field(default_factory=list, max_length=50)
    # Optional verbatim spans from the cited sources. When present they are
    # deterministically verified against the chunk text (normalized
    # whitespace/case); a block whose quotes do not occur in any cited chunk
    # is ungrounded and is dropped.
    quotes: list[str] = Field(default_factory=list, max_length=10)


class AnswerDraft(_StrictModel):
    """One final answer: an explicit status plus ordered blocks.

    ``clarification`` is only legal for ``needs_info`` — the single
    clarifying question shown to the user — and mandatory for it.
    ``not_found`` carries no blocks: the canned no-coverage reply is
    rendered in code, never from model prose.
    """

    status: AnswerStatus
    blocks: list[AnswerBlock] = Field(default_factory=list, max_length=20)
    clarification: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def _status_coherence(self) -> "AnswerDraft":
        if self.clarification and self.status is not AnswerStatus.NEEDS_INFO:
            raise ValueError("clarification is only allowed for needs_info")
        if self.status is AnswerStatus.NEEDS_INFO and not (self.clarification or "").strip():
            raise ValueError("needs_info requires a clarification question")
        if self.status is AnswerStatus.NOT_FOUND and self.blocks:
            raise ValueError("not_found carries no answer blocks")
        return self

    def visible_markdown(self) -> str:
        return "\n\n".join(block.markdown for block in self.blocks).strip()

    def cited_chunk_ids(self) -> set[str]:
        cited: set[str] = set()
        for block in self.blocks:
            cited.update(block.document_chunk_ids)
        return cited

    def cited_evidence_ids(self) -> set[str]:
        cited: set[str] = set()
        for block in self.blocks:
            cited.update(block.evidence_call_ids)
        return cited


def answer_draft_schema(*, allow_clarification: bool = True) -> dict[str, Any]:
    """Wire JSON Schema for a final structured answer.

    ``allow_clarification=False`` is used by synthesis calls, which merge
    already-grounded parts and never ask the user anything new.
    """
    schema = AnswerDraft.model_json_schema()
    if not allow_clarification:
        (schema.get("properties") or {}).pop("clarification", None)
        schema["required"] = [name for name in schema.get("required", [])
                              if name != "clarification"]
        if not schema["required"]:
            schema.pop("required")
    schema["additionalProperties"] = False
    return _inline_local_defs(schema)


def _inline_local_defs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve local ``#/$defs/...`` references into self-contained schemas.

    Providers differ in their ``$ref`` support, and a schema that references
    a ``$defs`` block it no longer carries is invalid. The contract models
    are small and acyclic, so inlining is safe and keeps the wire schema
    valid everywhere.
    """
    defs = schema.pop("$defs", {})

    def resolve(node: Any, seen: frozenset[str] = frozenset()) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                name = ref.rsplit("/", 1)[-1]
                target = defs.get(name)
                if target is None or name in seen:
                    return node
                merged = copy.deepcopy(target)
                merged.update({
                    key: value for key, value in node.items() if key != "$ref"
                })
                return resolve(merged, seen | {name})
            return {key: resolve(value, seen) for key, value in node.items()}
        if isinstance(node, list):
            return [resolve(value, seen) for value in node]
        return node

    return resolve(schema)


# --- strict parsing helpers ------------------------------------------------------


def parse_json_payload(text: str | None) -> dict[str, Any]:
    """Parse one model response as a complete JSON object — exactly once.

    No code-fence stripping, no brace slicing, no repair: a response that
    is not pure JSON (or not an object) is rejected.
    """
    if not text or not text.strip():
        raise StructuredOutputError("empty response")
    try:
        parsed = json.loads(text)
    except ValueError:
        raise StructuredOutputError("response is not valid JSON") from None
    if not isinstance(parsed, dict):
        raise StructuredOutputError("response is not a JSON object")
    return parsed


def validate_payload(payload: dict[str, Any], model_cls: type[BaseModel]) -> Any:
    """Validate one parsed payload against a strict contract model."""
    try:
        return model_cls.model_validate(payload)
    except ValidationError as exc:
        first = exc.errors()[0]
        location = ".".join(str(part) for part in first.get("loc", ())) or "payload"
        raise StructuredOutputError(
            f"{location}: {first.get('msg', 'invalid payload')}"
        ) from None


def parse_structured(
    payload: str | dict[str, Any] | None, model_cls: type[BaseModel]
) -> Any:
    """Parse + validate one structured model response in one step.

    Accepts the raw response text (parsed exactly once here — no fence
    stripping, no repair) or an already-parsed payload dict such as
    ``GenerationResult.structured``.
    """
    if isinstance(payload, dict):
        return validate_payload(payload, model_cls)
    return validate_payload(parse_json_payload(payload), model_cls)


def clamp_confidence(value: Any, default: float = 0.5) -> float:
    """Coerce a model-supplied confidence into [0.0, 1.0]."""
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return default
    if confidence != confidence:  # NaN
        return default
    return min(max(confidence, 0.0), 1.0)
