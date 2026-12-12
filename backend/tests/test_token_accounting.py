"""Token/credit accounting must be script-aware and cheap.

- CJK text is billed roughly one token per character (chars/4 under-counts
  it ~4x); a deployment can install an exact model tokenizer.
- Pre-call credit estimates work from a character COUNT (no prompt-sized
  temporary string).
- Monthly usage is aggregated IN SQL, with only legacy (pre cost_micros)
  rows loaded for repricing.
"""

from __future__ import annotations

import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai import tokens  # noqa: E402
from services.ai.credits import pricing, service as credits  # noqa: E402


class TestTokenEstimation(unittest.TestCase):
    def tearDown(self):
        tokens.configure_model_token_counter(None)

    def test_cjk_is_not_underestimated_by_chars_over_four(self):
        text = "薪" * 100
        self.assertGreaterEqual(tokens.estimate_tokens(text), 50)
        self.assertGreaterEqual(tokens.estimate_tokens(text), len(text) // 2)

    def test_latin_density_stays_around_four_chars_per_token(self):
        self.assertEqual(tokens.estimate_tokens("abcd" * 25), 25)

    def test_installed_model_counter_takes_precedence(self):
        tokens.configure_model_token_counter(lambda text, model: 123)
        self.assertEqual(tokens.estimate_tokens("anything", model="m"), 123)

    def test_failing_model_counter_falls_back_to_the_heuristic(self):
        def broken(text, model):
            raise RuntimeError("tokenizer unavailable")

        tokens.configure_model_token_counter(broken)
        self.assertGreater(tokens.estimate_tokens("abcd" * 25), 0)

    def test_char_count_estimate_allocates_nothing(self):
        self.assertEqual(tokens.estimate_tokens_for_chars(400), 100)
        self.assertEqual(tokens.estimate_tokens_for_chars(0), 0)
        self.assertEqual(tokens.estimate_tokens_for_chars(None), 0)

    def test_price_estimate_uses_the_character_count(self):
        captured = {}

        def fake_cost(provider, model, prompt_tokens, max_tokens):
            captured.update(
                provider=provider, model=model,
                prompt_tokens=prompt_tokens, max_tokens=max_tokens,
            )
            return 7

        with patch.object(pricing, "cost_micros", fake_cost):
            self.assertEqual(
                pricing.estimate_cost_micros("p", "m", 400, 50), 7)
        self.assertEqual(captured["prompt_tokens"], 100)
        self.assertEqual(captured["max_tokens"], 50)


class _Scalar:
    def __init__(self, value):
        self.value = value

    def scalar_one(self):
        return self.value

    def all(self):
        return []


class _UsageDb:
    def __init__(self):
        self.statements: list[str] = []

    def execute(self, stmt, *args, **kwargs):
        from sqlalchemy.dialects import postgresql

        self.statements.append(
            str(stmt.compile(dialect=postgresql.dialect()))
        )
        return _Scalar(250)


class TestMonthlyUsageAggregation(unittest.TestCase):
    def test_usage_sum_runs_in_sql_and_legacy_rows_are_null_only(self):
        db = _UsageDb()
        total = credits.used_micros(
            db,
            organization_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            period="2026-12",
        )
        self.assertEqual(total, 250)
        self.assertEqual(len(db.statements), 2)
        summed = db.statements[0].lower()
        self.assertIn("sum(", summed)
        self.assertIn("cost_micros", summed)
        self.assertIn("cost_micros is null", db.statements[1].lower())


if __name__ == "__main__":
    unittest.main()
