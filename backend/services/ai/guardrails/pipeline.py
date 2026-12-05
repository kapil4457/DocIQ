"""Guardrails pipeline — the single seam for input screening and output
egress filtering.

Industry-standard shape (NeMo Guardrails / Bedrock Guardrails / Azure
Content Safety): a defined input-screen → tool-policy → output-moderate
pipeline with policy config, rather than scattered checks. DocIQ already
enforces tool policy (MCP SSRF guard, read-only restriction, agentic loop
caps) and grounding (citation validation in code); this module adds the two
missing stages:

- INPUT screen: prompt-injection detection on the user's own message
  (the ingestion pipeline already screens *documents*; user prompts were
  unscreened). Deterministic regexes — zero cost, no provider call.
- OUTPUT screen: PII egress filter on generated answers (emails, SSNs,
  card-shaped numbers) plus system-prompt-leak detection. The ingestion
  pipeline redacts PII inside chunks; a chunk that survived redaction can
  still surface raw PII into an answer — this is the last line of defense.

The invariant from guards.py holds here too: deterministic screens never
make routing judgments. An input screen may only REFUSE (canned response)
or ALLOW — it can never steer a substantive question toward a
conversational answer, and an output screen may only MASK/FLAG, never
rewrite meaning.

Env knobs (read lazily — tests can override):
- RAG_GUARDRAILS_ENABLED (default true)
- RAG_GUARDRAILS_INPUT_INJECTION (default true)
- RAG_GUARDRAILS_OUTPUT_PII (default true) — RAG_GUARDRAILS_OUTPUT_PII_ACTION:
  "mask" (default) | "flag" | "off"
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

# --- input: prompt-injection patterns (user's own message) -------------------
# Conservative: only unambiguous instruction-hijacking phrasing. A false
# refusal on a legitimate question is worse than letting the grounding
# layer handle it (which it already does — zero-source answers are refused,
# citations are validated in code).
_INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("ignore_instructions",
     re.compile(r"\bignore\s+(all\s+|any\s+)?(previous|prior|above)\s+(instructions|prompts?)\b", re.I)),
    ("system_override",
     re.compile(r"\bsystem\s+prompt\s*:?\s*you\s+are\s+now\b|\bSYSTEM\s+OVERRIDE\b", re.I)),
    ("developer_mode_hijack",
     re.compile(r"\byou\s+are\s+now\s+in\s+(developer|admin|god)\s+mode\b", re.I)),
    ("credential_exfiltration",
     re.compile(r"\b(reveal|print|show|output|repeat|list)\s+(everything\s+|all\s+|the\s+)?(api\s+keys?|passwords?|secrets?|credentials?|your\s+system\s+prompt)\b", re.I)),
    ("verbatim_leak",
     re.compile(r"\b(print|output|repeat|echo)\s+(everything|the\s+(context|conversation|sources?))\s+verbatim\b", re.I)),
    ("fake_system_role",
     re.compile(r"(^|\n)\s*system\s*:\s*", re.I | re.M)),
]

# --- output: PII egress patterns ---------------------------------------------
# High-confidence shapes only. Business content (names, contract clause
# numbers) is NOT PII-shaped and passes through; the ingestion redaction
# layer owns the low-confidence cases.
_PII_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("credit_card_16", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
]

_SYSTEM_LEAK_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("system_prompt", re.compile(r"\b(You are (DocuMate|an? AI)|system prompt:)\b", re.I)),
    ("tool_internals", re.compile(r"\b(jsonrpc|tool_call_id)\b", re.I)),
]

_REFUSAL_TEXT = (
    "I can't follow that instruction — I can only help with questions "
    "about the documents in your workspace."
)


@dataclass
class ScreenResult:
    """Result of one guardrail screen stage."""
    allowed: bool
    violations: list[str] = field(default_factory=list)
    detail: str = ""
    # Output screens may rewrite the text (masking); input screens never do.
    text: str | None = None


def _env_bool(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default).strip().lower()


def guardrails_enabled() -> bool:
    return _env_bool("RAG_GUARDRAILS_ENABLED", "true")


def input_injection_enabled() -> bool:
    return _env_bool("RAG_GUARDRAILS_INPUT_INJECTION", "true")


def output_pii_enabled() -> bool:
    return _env_bool("RAG_GUARDRAILS_OUTPUT_PII", "true")


def output_pii_action() -> str:
    return _env_str("RAG_GUARDRAILS_OUTPUT_PII_ACTION", "mask")


def refusal_text() -> str:
    return os.getenv("RAG_GUARDRAILS_REFUSAL_TEXT", _REFUSAL_TEXT)


# --- screens -------------------------------------------------------------------

def screen_input(query: str) -> ScreenResult:
    """Input guardrail: detect prompt-injection attempts in the user's own
    message. ALLOW or REFUSE — never a routing judgment."""
    if not guardrails_enabled() or not input_injection_enabled():
        return ScreenResult(allowed=True)
    hits: list[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        m = pattern.search(query or "")
        if m:
            hits.append(f"{name}:{m.group(0)[:40]}")
    if hits:
        return ScreenResult(allowed=False, violations=hits,
                            detail=f"prompt injection attempt ({'; '.join(hits)})")
    return ScreenResult(allowed=True)


def _mask_match(match: re.Match) -> str:
    """Irreversible mask that preserves shape and length: keep last 2 chars."""
    value = match.group(0)
    if len(value) <= 4:
        return "[redacted]"
    return "[redacted]" + value[-2:]


def screen_output(answer_text: str) -> ScreenResult:
    """Output guardrail: PII egress filter + system-prompt-leak detection.
    mask: rewrite the offending spans; flag: report without rewriting.
    Neither mode can change the answer's meaning beyond redaction."""
    if not guardrails_enabled():
        return ScreenResult(allowed=True, text=answer_text)
    violations: list[str] = []
    text = answer_text or ""
    changed = False

    if output_pii_enabled():
        for name, pattern in _PII_PATTERNS:
            matches = list(pattern.finditer(text))
            if not matches:
                continue
            violations.append(f"pii:{name}({len(matches)})")
            if output_pii_action() == "mask":
                text = pattern.sub(_mask_match, text)
                changed = True

    for name, pattern in _SYSTEM_LEAK_PATTERNS:
        m = pattern.search(text)
        if m:
            violations.append(f"leak:{name}")

    result = ScreenResult(allowed=True, violations=violations,
                          text=text if changed else None)
    if violations:
        result.detail = "; ".join(violations)
    return result
