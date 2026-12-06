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
    r"define|explain|describe|summar\w*|tell me about|list|compare)\b",
    re.IGNORECASE,
)

# Small-talk questions that ARE legitimately conversational even though they
# contain question words ("how are you?", "what's up?").
_SMALL_TALK_QUESTION_RE = re.compile(
    r"^(how are you|how('s| is) it going|how do you do|what('s| is) up|"
    r"who are you|what('s| is) your name|what can you do|what do you do|"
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
    r"sounds good|understood|will do|noted|yep|yup|nah|no thanks)\W*$",
    re.IGNORECASE,
)

# Backward-compatible aliases (tests / external callers).
CAPABILITY_RE = _CAPABILITY_RE
SMALL_TALK_QUESTION_RE = _SMALL_TALK_QUESTION_RE
INTERROGATIVE_RE = _INTERROGATIVE_RE
ACKNOWLEDGMENT_RE = _ACKNOWLEDGMENT_RE


def is_capability_question(query: str) -> bool:
    return bool(_CAPABILITY_RE.match((query or "").strip()))


def is_pure_acknowledgment(query: str) -> bool:
    return bool(_ACKNOWLEDGMENT_RE.match((query or "").strip()))


def is_small_talk_question(query: str) -> bool:
    return bool(_SMALL_TALK_QUESTION_RE.match((query or "").strip()))


# Short greeting-vocabulary messages ("wad up ?", "hey how are things") —
# typo'd or filler-prefixed greetings the anchored whitelists miss. A ≤4-word
# message built from greeting/small-talk vocabulary is never a realistic
# document question, so it is safe to treat conversationally.
_GREETINGISH_TOKEN_RE = re.compile(
    r"\b(hi|hello|hey|heya|hiya|hola|yo|sup|wad|wassup|wat.?s\s*up|what.?s\s*up|"
    r"thanks|thank\s*you|thankyou|namaste|greetings|"
    r"good\s*(?:morning|afternoon|evening|day))\b",
    re.IGNORECASE,
)


def is_greetingish_short(query: str) -> bool:
    """True for short (≤4-word) messages built from greeting/small-talk
    vocabulary — catches typo'd greetings the anchored whitelists miss.
    Longer messages never match, so real questions keep flowing to search."""
    text = (query or "").strip()
    if not text or len(text.split()) > 4:
        return False
    return bool(_GREETINGISH_TOKEN_RE.search(text))


def contains_substantive_question(query: str) -> bool:
    """True when the message asks anything beyond greeting/small talk.

    Deterministic (no model call): question mark, a whitelisted small-talk
    pattern miss, or any interrogative/content-request word. Used ONLY as a
    safety net against conversational answers to real questions — a false
    positive sends the message through retrieval (safe direction); a false
    negative would leak parametric knowledge into a conversational reply
    (unsafe).
    """
    text = (query or "").strip()
    if not text:
        return False
    if _CAPABILITY_RE.match(text):
        return False
    if _SMALL_TALK_QUESTION_RE.match(text):
        return False
    if is_greetingish_short(text):
        return False
    return "?" in text or bool(_INTERROGATIVE_RE.search(text))
