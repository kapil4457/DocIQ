"""Deterministic routing guards — the single source of truth for the
code-side chit-chat safety net.

Division of responsibility (invariant):
- ROUTING JUDGMENT belongs to the model (the unified router in pipeline
  mode, the agent loop's own decision in agentic mode).
- These guards are TRIPWIRES, not routers: they verify the model's
  conversational decisions (a "conversational" answer to a substantive
  question would leak parametric knowledge — the one unsafe direction) and
  provide fast paths for zero-risk cases (greetings, capability questions)
  that must work with every AI provider down.

Direction rule: every guard may only pull a message TOWARD retrieval;
pulling a substantive question toward a conversational answer is forbidden.
"""

from __future__ import annotations

import re

# Interrogatives/content-request markers that make a message substantive.
_INTERROGATIVE_RE = re.compile(
    r"\b(what|why|when|where|who|whom|whose|which|how much|how many|"
    r"can|could|should|would|will|does|do|did|is|are|was|were|"
    r"define|explain|describe|summar\w*|tell me|give me|show me|all about|"
    r"list|compare|"
    r"review|analyse|analyze|extract|find|identify|locate|check|verify|"
    r"audit|classify|rewrite|translate)\b",
    re.IGNORECASE,
)

# Small-talk questions that ARE legitimately conversational even though they
# contain question words ("how are you?", "what's up?").
_SMALL_TALK_QUESTION_RE = re.compile(
    r"^(how are you|how('s| is) it going|how do you do|what('s| is) up|"
    r"who are you|what('s| is) your name|"
    r"how are things|how('s| is) your day)\b.*[!.? ]*$",
    re.IGNORECASE,
)

# Assistant-capability questions ("what can you do?", "what can you help me
# with??", "why ? what can you help me with ?? list it all"). Meta-questions
# about the assistant itself: never answerable from documents, never a
# parametric leak risk. Anchored: leading filler ("why ?", "ok", "hey", ...)
# and a short tail ("list it all", "please") are tolerated, but a
# document-topic tail ("how can you help me understand clause 4.2") does NOT
# match — it falls through to retrieval (safe direction).
_CAPABILITY_RE = re.compile(
    r"^(?:(?:why|how come|ok(?:ay)?|so|well|hmm+|umm*|hey|hi|hello|excuse me|sorry)\b[\s?.,!]+)?"
    r"(?:what can you (?:do|help(?: me)?(?: with)?)"
    r"|what (?:all\s+)?(?:can\s+)?(?:u|you)\s+(?:do|help)"
    r"|what (?:about )?(?:the )?tools? (?:do you have access to|you have access to|can you access|you can use|are available to you)"
    r"|which (?:tools?|integrations?) (?:can you access|can you use|are available to you)"
    r"|what (?:about )?(?:the )?integrations? (?:do you have access to|you have access to|can you access|you can use|are available to you)"
    r"|how can you help(?: me)?(?: with(?: anything)?)?"
    r"|what do you do"
    r"|what are you (?:for|able to do|capable of)"
    r"|what(?:'s| is) your (?:purpose|function|job)"
    r"|list(?: all)? (?:your capabilities|what you can do)"
    r"|what capabilities do you have"
    r"|what do you offer"
    r"|what can i ask you(?: about)?)"
    r"(?:[?.!,\s]*(?:please|exactly|precisely|in detail|list (?:it|them) all(?: out)?|all of it|tell me(?: everything| all)?))?"
    r"[?.!\s]*$",
    re.IGNORECASE,
)

# Pure acknowledgments ("thanks!", "got it") that are conversational even
# when a clarifying question is pending: the user is NOT answering the
# question, so the turn stays conversational instead of being forced through
# retrieval (which would produce a not-found reply to "thanks").
_ACKNOWLEDGMENT_RE = re.compile(
    r"^(thanks|thank you|ok|okay|sure|got it|alright|cool|great|nice|perfect|"
    r"sounds good|understood|will do|noted|yep|yup|nah|no thanks|"
    r"anything else|anything more|what else|is that all)\W*$",
    re.IGNORECASE,
)

# Backward-compatible aliases (tests / external callers).
CAPABILITY_RE = _CAPABILITY_RE
SMALL_TALK_QUESTION_RE = _SMALL_TALK_QUESTION_RE
INTERROGATIVE_RE = _INTERROGATIVE_RE
ACKNOWLEDGMENT_RE = _ACKNOWLEDGMENT_RE


def is_capability_question(query: str) -> bool:
    return bool(_CAPABILITY_RE.match(_normalize_loose_typing(query or "").strip()))


# Fuzzy meta-question catch-all (regex cannot be typo-proof): a SHORT message
# that talks about the assistant's help/capabilities and contains NO document
# vocabulary is treated as capability-shaped regardless of exact wording
# ("what all can you help me wih ?"). The failure mode of a false positive is
# a conversational deflection inviting the user to ask about their documents —
# never parametric content. Document vocabulary keeps real questions routed
# to search (safe direction).
_META_HINT_RE = re.compile(
    r"\b(help(?:ful)?|capabilit\w*|assist\w*|what do you do|what are you|"
    r"your (?:job|purpose|role here)|what can)\b",
    re.IGNORECASE,
)
# Vague follow-ups: short questions whose every word is function vocabulary
# or a demonstrative pronoun ("so u can tell me anything about these ?",
# "what about it?", "can you show more?"). No concrete topic noun → nothing
# to retrieve; answering conversationally (deflect to a concrete question)
# is always safe. A message naming ANY topic ("tell me all about travel
# expenses") never matches and flows to retrieval.
_FOLLOWUP_ALLOWED_WORDS = frozenset({
    "so", "and", "or", "can", "could", "do", "did", "will", "would", "u",
    "you", "i", "me", "my", "tell", "say", "show", "give", "know", "help",
    "what", "which", "anything", "else", "more", "all", "about", "these",
    "those", "this", "that", "them", "they", "it", "is", "are", "there",
    "then", "ok", "okay", "now", "hey",
})
# A vague follow-up must contain an actual indefinite reference. "me"/"my"
# do NOT qualify: "what do you know about me?" is a specific question about
# the user's profile (answered from scoped_users), not a vague reference.
_FOLLOWUP_INDICATOR_WORDS = frozenset({
    "these", "those", "this", "that", "them", "they", "it", "anything",
    "else", "more",
})


def is_vague_followup(query: str) -> bool:
    text = (query or "").strip()
    if not text or "?" not in text:
        return False
    tokens = re.findall(r"[A-Za-z']+", text)
    if not tokens or len(tokens) > 12:
        return False
    lowered = [token.lower() for token in tokens]
    return (
        all(token in _FOLLOWUP_ALLOWED_WORDS for token in lowered)
        and any(token in _FOLLOWUP_INDICATOR_WORDS for token in lowered)
    )
_DOC_VOCAB_RE = re.compile(
    r"\b(clause|policy|policies|agreement|contract|payroll|payslip|invoice|"
    r"reimbursement|terminat\w*|notice|benefit\w*|asset|procurement|vendor|"
    r"deadline|renewal|employee|onboarding|handbook|guide\b|pdf|docx|"
    r"spreadsheet|report|budget|fiscal|quarter|section\s*\d|\d+\.\d+|"
    r"my documents?|the documents?|uploaded|workspace)\b",
    re.IGNORECASE,
)


def is_short_meta_question(query: str) -> bool:
    text = (query or "").strip()
    if not text or len(text.split()) > 10:
        return False
    return bool(_META_HINT_RE.search(text)) and not _DOC_VOCAB_RE.search(text)


# Inventory questions ("list all the documents", "what documents do I have?")
# — a CLOSED intent answered provider-free by the deterministic inventory
# short-circuit (code-rendered list), in both RAG modes. Anchored: a
# document-topic tail ("what documents mention clause 4.2") does NOT match —
# it falls through to retrieval (safe direction).
_INVENTORY_RE = re.compile(
    r"^(?:please\s+|hey\s+|hi\s+|hello\s+|ok(?:ay)?\s+)?"
    r"(?:can (?:u|you)\s+|could (?:u|you)\s+)?"
    r"(?:list|show|enumerate|give me|what(?:'s| is| are)?|how many)\s+"
    r"(?:all\s+|the\s+|my\s+)?(?:available\s+|uploaded\s+)?"
    r"(?:documents?|files?)\b"
    r"(?:\s+(?:in|across|from)\s+(?:the\s+)?(?:workspace|database|organization|knowledge base))?"
    r"(?:\s+(?:do (?:i|you|we) have|i have|are there|are available|you have access to|can (?:i|you) access))?"
    r"[\s?.!]*$"
    r"|"
    r"^(?:list|show|enumerate)\s+(?:(?:them|all of them|it)\s+)?all\b[\s?.!]*$"
    r"|"
    r"^(?:list|show|enumerate)\s+(?:them|everything)\b[\s?.!]*$",
    re.IGNORECASE,
)

# Self-info questions ("who am i?", "what do you know about me?", "give me
# all my info") — answered provider-free from the caller's scoped profile
# row. Anchored: a content tail ("what is my notice period") never matches.
_SELF_INFO_RE = re.compile(
    r"^(?:so\s+|and\s+|hey\s+|hi\s+|ok(?:ay)?\s+|please\s+)?"
    r"(?:can (?:u|you)\s+|could (?:u|you)\s+|do you\s+)?"
    r"(?:tell me\s+|give me\s+|show me\s+|list\s+)?"
    r"(?:what do you know about me|who am i|about me|"
    r"my (?:profile|info|information|details|role)|all my info|"
    r"everything about me|what(?:'s| is) my (?:name|role))"
    r"[\s?.!]*$",
    re.IGNORECASE,
)


def is_inventory_question(query: str) -> bool:
    return bool(_INVENTORY_RE.match(_normalize_loose_typing(query or "").strip()))


def is_self_info_question(query: str) -> bool:
    return bool(_SELF_INFO_RE.match(_normalize_loose_typing(query or "").strip()))


def is_short_nonquestion(query: str) -> bool:
    """True for a very short message (≤5 tokens) that carries NO question
    mark and NO interrogative/content-request vocabulary ("Yo gnnng!",
    "sup dawg"). Such a message cannot be a document question — answering it
    through retrieval produces the canned not-found reply, which reads as
    broken. Treated conversationally instead (safe: the chit-chat prompt
    forbids answering any substantive content, and by construction there is
    none — anything substantive is ≥6 words or carries a question signal)."""
    text = (query or "").strip()
    tokens = re.findall(r"\S+", text)
    if not tokens or len(tokens) > 5:
        return False
    if "?" in text or _INTERROGATIVE_RE.search(text):
        return False
    return True


def is_pure_acknowledgment(query: str) -> bool:
    return bool(_ACKNOWLEDGMENT_RE.match((query or "").strip()))


def is_small_talk_question(query: str) -> bool:
    return bool(_SMALL_TALK_QUESTION_RE.match((query or "").strip()))


# Short greeting-vocabulary messages ("wad up ?", "hey how are things") —
# typo'd or filler-prefixed greetings the anchored whitelists miss. A ≤4-word
# message built from greeting/small-talk vocabulary is never a realistic
# document question, so it is safe to treat conversationally.
_GREETINGISH_TOKEN_RE = re.compile(
    r"^(?:hi|hello|hey|heya|hiya|hola|yo|sup|wad|wassup|what's|what|"
    r"up|thanks|thank|you|thankyou|namaste|greetings|good|morning|"
    r"afternoon|evening|day|there|amigos|how|are|things|it|going"
    r"|doing|been)[\s.!?,]*$",
    re.IGNORECASE,
)


def is_greetingish_short(query: str) -> bool:
    """True for short (≤4-word) messages built ONLY from greeting/small-talk
    vocabulary ("wad up ?", "hey how are things", "good morning"). A message
    carrying any non-greeting word ("hey explain this clause") never matches,
    so real questions keep flowing to search (safe direction)."""
    text = (query or "").strip()
    tokens = re.findall(r"[A-Za-z']+", text)
    if not tokens or len(tokens) > 4:
        return False
    return all(_GREETINGISH_TOKEN_RE.fullmatch(token) for token in tokens)


def contains_substantive_question(query: str) -> bool:
    text = (query or "").strip()
    if not text:
        return False
    if _SMALL_TALK_QUESTION_RE.match(text):
        return False
    if is_greetingish_short(text):
        return False
    # Assistant-capability questions are meta-questions about the assistant,
    # never document content — they are answered by the deterministic
    # capability short-circuit, not by retrieval.
    if is_capability_question(text) or is_short_meta_question(text):
        return False
    # Vague follow-ups ("so u can tell me anything about these ?") carry no
    # retrievable topic — they are answered conversationally.
    if is_vague_followup(text):
        return False
    return "?" in text or bool(_INTERROGATIVE_RE.search(text))


def _normalize_loose_typing(query: str) -> str:
    """Normalize the two most common typing shortcuts before deterministic
    matching ("what can u help me with" → "...you..."). Word-boundary only,
    so embedded words are untouched."""
    return re.sub(r"\bu\b", "you", re.sub(r"\bur\b", "your", query, flags=re.IGNORECASE), flags=re.IGNORECASE)


# Vocabulary that indicates the user is asking about DocuSama/Dox itself
# (its capabilities, tools, integrations, configuration) rather than about
# document content. Used as a tripwire on get_runtime_context tool calls:
# the tool is only executable when the user's message plausibly concerns the
# assistant's own runtime — a content question that pulls the model into the
# runtime tool is rejected and pulled toward the evidence tools.
_RUNTIME_QUESTION_RE = re.compile(
    r"\b(?:docusama|dox|yourself"
    r"|your (?:tools?|integrations?|capabilities|config\w*|mcp)"
    r"|the (?:tools?|integrations?|capabilities) you"
    r"|what (?:tools?|integrations?|capabilities)(?:\b|\s)"
    r"|what (?:all\s+|mcp\s+)*(?:tools?|integrations?|mcp servers?|capabilities)"
    r"|what (?:model|version|llm) (?:are you|do you use|runs?)"
    r"|which model (?:are you|do you)"
    r"|which (?:tools?|integrations?|mcp servers?)"
    r"|(?:any|the|which|what) (?:mcp servers?|integrations?)"
    r"|(?:mcp servers?|integrations?) (?:connected|available|configured)"
    r"|external (?:mcp\s+)?integrations?"
    r"|external (?:sources?|systems?|services?)"
    r"|what sources?"
    r"|available (?:tools?|integrations?|mcp)"
    r"|configured (?:tools?|integrations?|servers?)"
    r"|tool (?:policy|restrictions|limits))"
    r"\b",
    re.IGNORECASE,
)


# Bare-noun queries ("MCP ?", "integrations?", "tools?") — a one-word message
# naming the assistant's own surface is always a runtime question.
_BARE_RUNTIME_RE = re.compile(
    r"^\s*(?:mcp|integrations?|tools?|connectors?|capabilities)\s*[?.!]*$",
    re.IGNORECASE,
)


def mentions_runtime_capabilities(query: str | None) -> bool:
    if not query:
        return False
    text = _normalize_loose_typing(query.strip())
    return bool(
        is_capability_question(text)
        or _RUNTIME_QUESTION_RE.search(text)
        or _BARE_RUNTIME_RE.match(text)
    )
