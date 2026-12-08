"""Frozen behavior fixtures for the deterministic routing/citation regexes.

backend/AUDIT_AND_PLAN.md §3A lists 26 runtime regex operations (25 sites,
the nested pair at guards.py:271 counting twice) whose routing/citation duty
is slated to move to typed structured outputs (S1-S5). These fixtures freeze
their CURRENT behavior exactly, so a future structured-output migration has
a golden corpus to shadow-compare against and cannot silently change a
route.

Every value below was verified against the live code (not inferred). Fixtures
marked ``FROZEN DEFECT`` document behavior the audit classifies as a defect;
they are intentionally frozen as-is here — the desired behavior lives in
test_known_defect_regressions.py as xfail targets that turn green when the
fix lands.

This file is characterization, not endorsement: when a site migrates to
structured outputs, update the corresponding fixture in the SAME commit as
the migration (the shadow-parity step), never before.

DB-free, provider-free.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from services.ai.classifiers import base as clf  # noqa: E402
from services.ai.rag import guards as g  # noqa: E402
from services.ai.rag import answer as ans  # noqa: E402
from services.ai.rag.agent import (  # noqa: E402
    AgenticRagService,
    _clean_about,
    _evidence_result_state,
    _answer_refs_runtime,
    _parse_tool_args,
    _repair_truncated_json,
)
import services.mcp_gateway as mcp_gateway  # noqa: E402


def _tc(arguments) -> dict:
    return {"function": {"name": "submit_answer", "arguments": arguments}}


class TestGuardsIntentFixtures(unittest.TestCase):
    """guards.py — 16 operations (AUDIT §3A rows 1-15)."""

    # guards.py:22-30 — interrogative/content-request markers.
    def test_interrogative_re(self):
        self.assertTrue(g._INTERROGATIVE_RE.search("What is the notice period?"))
        self.assertTrue(g._INTERROGATIVE_RE.search("Summarize the deployment notes."))
        self.assertFalse(g._INTERROGATIVE_RE.search("notice period"))  # no question signal

    # guards.py:34-39 — small-talk question whitelist.
    def test_small_talk_question_re(self):
        self.assertTrue(g.is_small_talk_question("how are you?"))
        self.assertTrue(g.is_small_talk_question("what's up"))
        self.assertFalse(g.is_small_talk_question("what is the notice period"))

    # guards.py:48-66 — capability questions.
    def test_capability_re(self):
        self.assertTrue(g.is_capability_question("what can you do?"))
        self.assertTrue(g.is_capability_question(
            "why ? what can you help me with ?? list it all"))
        # Document-topic tail falls through to retrieval (safe direction).
        self.assertFalse(g.is_capability_question(
            "how can you help me understand clause 4.2"))

    # guards.py:72-77 — pure acknowledgments.
    def test_acknowledgment_re(self):
        self.assertTrue(g.is_pure_acknowledgment("thanks!"))
        self.assertTrue(g.is_pure_acknowledgment("got it"))
        self.assertFalse(g.is_pure_acknowledgment("notice period"))

    # guards.py:97-101 — fuzzy capability hint.
    def test_short_meta_question(self):
        self.assertTrue(g.is_short_meta_question("what all can you help me wih ?"))
        self.assertFalse(g.is_short_meta_question("tell me all about travel expenses"))

    # guards.py:128 — vague-followup tokenization.
    def test_vague_followup(self):
        self.assertTrue(g.is_vague_followup("so u can tell me anything about these ?"))
        self.assertTrue(g.is_vague_followup("what about it?"))
        self.assertFalse(g.is_vague_followup("tell me all about travel expenses?"))
        # "me" does not qualify as an indefinite reference.
        self.assertFalse(g.is_vague_followup("what do you know about me?"))

    # guards.py:136-143 — domain/document vocabulary.
    def test_doc_vocab_re(self):
        self.assertTrue(bool(g._DOC_VOCAB_RE.search("what is the notice period")))
        # FROZEN DEFECT (F17 evidence): corpus vocabulary misses "401k", so
        # the fuzzy meta guard can treat it as capability-shaped.
        self.assertFalse(bool(g._DOC_VOCAB_RE.search("what is the 401k match")))

    # guards.py:158-172 — inventory intent.
    def test_inventory_re(self):
        self.assertTrue(g.is_inventory_question("list all documents"))
        self.assertTrue(g.is_inventory_question("what documents do I have?"))
        self.assertTrue(g.is_inventory_question("how many documents are available?"))
        self.assertFalse(g.is_inventory_question("what documents mention clause 4.2"))
        # FROZEN DEFECT (shape limit): only ONE quantifier word is consumed,
        # so the common "list all the documents" phrasing misses.
        self.assertFalse(g.is_inventory_question("list all the documents"))

    # guards.py:177-186 — self-profile intent.
    def test_self_info_re(self):
        self.assertTrue(g.is_self_info_question("who am i?"))
        self.assertFalse(g.is_self_info_question("what is my notice period"))

    # guards.py:206 — short-nonquestion token count.
    def test_short_nonquestion(self):
        self.assertTrue(g.is_short_nonquestion("Yo gnnng!"))
        self.assertFalse(g.is_short_nonquestion("what is the notice period?"))
        self.assertFalse(g.is_short_nonquestion("explain the clause four two"))  # >5 tokens
        # FROZEN DEFECT (F17): two-token noun searches and pending
        # clarification answers are diverted to chit-chat.
        self.assertTrue(g.is_short_nonquestion("notice period"))
        self.assertTrue(g.is_short_nonquestion("401k"))
        self.assertTrue(g.is_short_nonquestion("Q1 2024"))

    # guards.py:226-232 + :241 — greeting-ish tokenization.
    def test_greetingish_short(self):
        self.assertTrue(g.is_greetingish_short("wad up ?"))
        self.assertTrue(g.is_greetingish_short("hey how are things"))
        self.assertFalse(g.is_greetingish_short("hey explain this clause"))

    # guards.py:271 (two operations) — loose-typing normalization.
    def test_normalize_loose_typing(self):
        self.assertEqual(
            g._normalize_loose_typing("what can u help me with"),
            "what can you help me with",
        )
        self.assertEqual(
            g._normalize_loose_typing("what about ur tools"),
            "what about your tools",
        )

    # guards.py:280-299 — runtime-capability detection.
    def test_runtime_question_re(self):
        self.assertTrue(g.mentions_runtime_capabilities(
            "are there any mcp servers connected?"))
        self.assertTrue(g.mentions_runtime_capabilities("what sources?"))
        self.assertFalse(g.mentions_runtime_capabilities("what is the notice period"))

    # guards.py:304-307 — bare runtime nouns.
    def test_bare_runtime_re(self):
        self.assertTrue(g.mentions_runtime_capabilities("mcp ?"))
        self.assertTrue(g.mentions_runtime_capabilities("tools?"))


class TestClassifierGreetingFixtures(unittest.TestCase):
    """classifiers/base.py — 2 operations (AUDIT §3A rows 16-17)."""

    # classifiers/base.py:52-58 — pure greeting matcher.
    def test_greeting_matches(self):
        self.assertTrue(clf.is_greeting("hi"))
        self.assertTrue(clf.is_greeting("hey"))
        self.assertTrue(clf.is_greeting("namaste"))
        self.assertTrue(clf.is_greeting("thanks"))
        self.assertTrue(clf.is_greeting("thank you"))
        self.assertTrue(clf.is_greeting("thankyou"))
        self.assertFalse(clf.is_greeting("hi, what is 401k?"))
        self.assertFalse(clf.is_greeting("hi " + "x" * 45))  # >40 chars rejected

    # classifiers/base.py:69 — repeated-character collapse BEFORE matching.
    def test_greeting_collapse(self):
        self.assertTrue(clf.is_greeting("hiiiii"))
        self.assertTrue(clf.is_greeting("heyyyy!!"))
        # FROZEN DEFECT (collapse eats legitimate doubles): "hello" contains
        # "ll", so it collapses to "helo" and NEVER matches; likewise
        # "greetings" ("ee") and "good day" ("oo"). The legacy classifier's
        # greeting path is broken for the most common greetings.
        self.assertFalse(clf.is_greeting("hello"))
        self.assertFalse(clf.is_greeting("hello!"))
        self.assertFalse(clf.is_greeting("hello there"))
        self.assertFalse(clf.is_greeting("hellooooo there"))
        self.assertFalse(clf.is_greeting("greetings"))
        self.assertFalse(clf.is_greeting("good day"))
        self.assertFalse(clf.is_greeting("good morning"))


class TestMcpLexicalSelectionFixture(unittest.TestCase):
    """mcp_gateway.py:80 — lexical query/tool token matching (AUDIT §3A row 18)."""

    def test_query_tokens_with_aliases_and_stopwords(self):
        # "pr" expands to its alias set; stopwords are dropped.
        self.assertEqual(
            mcp_gateway._query_tokens("show me open pr status"),
            {"open", "pr", "pull", "request", "status"},
        )
        # Generic request tokens survive; everything else is a stopword.
        self.assertEqual(mcp_gateway._query_tokens("can you help me with this?"),
                         {"help", "you"})


class TestAgentRegexFixtures(unittest.TestCase):
    """agent.py — 3 operations (AUDIT §3A rows 19-21) plus the rendered-string
    evidence-state sniffing the audit lists under "non-regex brittle parsing"
    (§3, agent.py:174-199)."""

    # agent.py:81 — model [n] citation parsing (via _strip_and_validate).
    def test_agent_citation_parse(self):
        pool = SimpleNamespace(valid_nos=lambda: {1, 2, 3})
        text, nos = AgenticRagService._strip_and_validate(
            None, "Answer [1] and [2, 3], maybe [99].", pool
        )
        self.assertEqual(nos, {1, 2, 3})          # out-of-pool [99] dropped
        self.assertNotIn("[", text)              # markers stripped from visible text

    # agent.py:117-120 — corpus "about" boilerplate removal.
    def test_clean_about(self):
        self.assertEqual(
            _clean_about("Document control: This document is generated for the training corpus"),
            "",
        )
        self.assertEqual(_clean_about("An overview of Q3 payroll policy"),
                         "An overview of Q3 payroll policy")
        self.assertEqual(len(_clean_about("word " * 40)), 100)  # word-boundary truncation

    # agent.py:1687 — server-name split feeding the runtime vocabulary; the
    # consumer contract is _answer_refs_runtime's substring grounding check.
    def test_answer_refs_runtime(self):
        self.assertTrue(_answer_refs_runtime(
            "The acme wiki mentions X", {"acme", "wiki"}))
        self.assertFalse(_answer_refs_runtime("nothing here", {"acme", "wiki"}))

    # agent.py:201-328 — partial JSON decoding/repair, frozen as-is. The
    # desired rejection behavior is an xfail in the defect regression suite.
    def test_truncated_json_repair_current_behavior(self):
        # FROZEN DEFECT (F7): truncated (finish_reason=length) arguments are
        # closed into executable dicts and reported well_formed=True.
        self.assertEqual(
            _parse_tool_args(_tc('{"query": "notice perio')),
            ({"query": "notice perio"}, True),
        )
        self.assertEqual(
            _parse_tool_args(_tc('{"query": "x", "ids": [1, 2')),
            ({"query": "x", "ids": [1, 2]}, True),
        )
        # Mid-value truncation cannot be repaired (well_formed=False).
        self.assertEqual(_parse_tool_args(_tc('{"query":')), ({}, False))
        # Non-dict JSON is rejected.
        self.assertEqual(_parse_tool_args(_tc('"just a string"')), ({}, False))
        # Unrepairable garbage returns None.
        self.assertIsNone(_repair_truncated_json("this is not json at all"))
        self.assertEqual(_repair_truncated_json('{"a": {"b": [1, {"c": "x"'),
                         {"a": {"b": [1, {"c": "x"}]}})

    # agent.py:174-199 — evidence status inferred from rendered strings.
    def test_evidence_result_state_sniffing(self):
        self.assertEqual(_evidence_result_state("search_documents", "Error: search failed"),
                         ("failed", False))
        self.assertEqual(_evidence_result_state("query_data", "0 rows returned"),
                         ("empty", False))
        self.assertEqual(_evidence_result_state("search_documents", "3 new source(s) found: ..."),
                         ("success", True))
        # FROZEN DEFECT: any occurrence of the exact token '"error"' — even
        # a null error field in an otherwise SUCCESSFUL JSON result — is
        # classified as a failure by the string sniffer.
        self.assertEqual(
            _evidence_result_state("query_data",
                                    '{"error": null, "columns": ["region"], "rows": 1}'),
            ("failed", False),
        )


class TestAnswerRegexFixtures(unittest.TestCase):
    """answer.py — 4 operations (AUDIT §3A rows 22-25)."""

    # answer.py:229 — pipeline [n] citation parsing.
    def test_extract_citations(self):
        text, cited, complete = ans._extract_citations("A [1] and [2, 3], also [99].", 4)
        self.assertEqual(cited, {1, 2, 3})   # [99] beyond source_count silently dropped
        self.assertTrue(complete)
        # FROZEN DEFECT (grounding gate, AUDIT §5B): no markers → ALL sources
        # auto-attributed with citations_complete=False.
        text, cited, complete = ans._extract_citations("no markers here", 4)
        self.assertEqual(cited, {1, 2, 3, 4})
        self.assertFalse(complete)
        # Zero sources → empty and complete.
        self.assertEqual(ans._extract_citations("no markers here", 0), ("no markers here", set(), True))

    # answer.py:234 — [NEEDS_INFO] marker extraction.
    def test_split_needs_info(self):
        self.assertEqual(
            ans._split_needs_info("Partial [1].\n[NEEDS_INFO] Which region?"),
            ("Partial [1].", "Which region?"),
        )
        self.assertEqual(ans._split_needs_info("plain answer"), ("plain answer", None))

    # answer.py:266-272 — not-found prose detection.
    def test_is_pure_not_found(self):
        self.assertTrue(ans._is_pure_not_found(
            "The provided sources do not contain this information."))
        # A cited partial answer is content, not a not-found statement.
        self.assertFalse(ans._is_pure_not_found(
            "The agreement does not specify a deadline, but the notice period is 30 days [2]."))
        # Long answers are never replaced.
        self.assertFalse(ans._is_pure_not_found(
            "The sources do not contain this information. " + "pad " * 100))

    # answer.py:286-292 — greeting-prefix decoration of canned replies.
    def test_with_greeting(self):
        self.assertEqual(
            ans.with_greeting("Hola amigos!! what is 401k ?", "CANNED"),
            "Hi there! CANNED",
        )
        self.assertEqual(ans.with_greeting("what is 401k?", "CANNED"), "CANNED")


if __name__ == "__main__":
    unittest.main()
