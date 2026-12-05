"""Model gateway + AI credits tests.

Unit (DB-free): task-based model selection, retry/fallback chains,
PolicyGateway usage recording.
Integration (RUN_DB_TESTS=1): credit allocation, balance, enforcement
(exhausted → refusal), ledger writes, org rollup.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.gateways.base import BaseGateway, GatewayError, GenerationResult
from services.ai.gateway.selection import ModelChoice, default_for_task, resolve_chain
from services.ai.gateway import resilience


class _FakeGateway(BaseGateway):
    provider_name = "fake"

    def __init__(self, fail_times: int = 0, text: str = "ok"):
        self.fail_times = fail_times
        self.calls = 0
        self.text = text

    def complete(self, *, system, messages, max_tokens, temperature, timeout,
                 model, tools=None, tool_choice=None, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise GatewayError("provider 429")
        return GenerationResult(text=self.text, model=model, prompt_tokens=10,
                                completion_tokens=5, provider=self.provider_name)

    def embed_query(self, text, model, timeout, dimensions=None):
        return [0.0] * 8


class TestModelSelection(unittest.TestCase):
    def setUp(self):
        os.environ.pop("RAG_MODEL_LIGHT", None)
        os.environ.pop("RAG_MODEL_ROUTING", None)
        os.environ.pop("RAG_FALLBACK_GENERATION", None)
        os.environ["RAG_RESPONSE_MODEL"] = "primary/model-a"

    def tearDown(self):
        for k in ("RAG_RESPONSE_MODEL", "RAG_MODEL_LIGHT", "RAG_MODEL_ROUTING",
                  "RAG_FALLBACK_GENERATION", "RAG_FALLBACK_LIGHT"):
            os.environ.pop(k, None)

    def test_tasks_fall_back_to_response_model(self):
        self.assertEqual(default_for_task("generation"), "primary/model-a")
        self.assertEqual(default_for_task("light"), "primary/model-a")

    def test_light_task_uses_its_own_model(self):
        os.environ["RAG_MODEL_LIGHT"] = "google/gemma-3-27b-it"
        self.assertEqual(default_for_task("light"), "google/gemma-3-27b-it")
        # generation unaffected
        self.assertEqual(default_for_task("generation"), "primary/model-a")

    def test_fallback_chain_parses(self):
        os.environ["RAG_FALLBACK_LIGHT"] = "openai:gpt-4.1-mini,google/gemma-3-27b-it"
        chain = resolve_chain("light")
        self.assertEqual(len(chain), 3)
        self.assertEqual(chain[0].model, "primary/model-a")
        self.assertEqual(chain[1].provider, "openai")
        self.assertEqual(chain[2].provider, os.getenv("AI_GATEWAY_PROVIDER", ""))  # empty → primary

    def test_fallback_none_disables_chain(self):
        os.environ["RAG_FALLBACK_LIGHT"] = "none"
        self.assertEqual(len(resolve_chain("light")), 1)


class TestResilience(unittest.TestCase):
    def setUp(self):
        os.environ["RAG_GATEWAY_MAX_RETRIES"] = "1"
        os.environ["RAG_GATEWAY_RETRY_BASE_S"] = "0.01"
        os.environ["RAG_FALLBACK_LIGHT"] = "openai:backup-model"
        os.environ["RAG_RESPONSE_MODEL"] = "primary/model-a"

    def tearDown(self):
        for k in ("RAG_GATEWAY_MAX_RETRIES", "RAG_GATEWAY_RETRY_BASE_S",
                  "RAG_FALLBACK_LIGHT", "RAG_RESPONSE_MODEL"):
            os.environ.pop(k, None)

    def _runner(self, providers: dict):
        def build(provider):
            return providers[provider or "primary"]
        def call(gateway, model):
            return gateway.complete(system="s", messages=[], max_tokens=1,
                                    temperature=0, timeout=1, model=model)
        return build, call

    def test_retry_same_candidate_then_success(self):
        g = _FakeGateway(fail_times=1)
        build, call = self._runner({"primary": g})
        result = resilience.complete_with_resilience(
            task="light", build_gateway=build, complete_call=call)
        self.assertEqual(result.text, "ok")
        self.assertEqual(g.calls, 2)  # one retry

    def test_fallback_to_next_candidate(self):
        primary = _FakeGateway(fail_times=99)
        backup = _FakeGateway(text="from-backup")
        build, call = self._runner({"primary": primary, "openai": backup})
        result = resilience.complete_with_resilience(
            task="light", build_gateway=build, complete_call=call)
        self.assertEqual(result.text, "from-backup")
        self.assertGreater(primary.calls, 0)

    def test_all_candidates_fail_raises(self):
        build, call = self._runner({
            "primary": _FakeGateway(fail_times=99),
            "openai": _FakeGateway(fail_times=99),
        })
        with self.assertRaises(GatewayError) as ctx:
            resilience.complete_with_resilience(
                task="light", build_gateway=build, complete_call=call)
        self.assertIn("All model candidates failed", str(ctx.exception))


class TestPolicyGatewayUsage(unittest.TestCase):
    def test_usage_recorded_per_call(self):
        from services.ai.gateway.policy import PolicyGateway
        from services.ai.gateway import context as ai_context

        recorded = []
        class _FakeCredits:
            @staticmethod
            def assert_can_consume(db, **kw):
                recorded.append(("check", kw["user_id"]))
            @staticmethod
            def assert_can_afford(db, **kw):
                recorded.append(("afford", kw["user_id"], kw["estimated_cents"]))
            @staticmethod
            def record_usage(db, **kw):
                recorded.append(("usage", kw["task"], kw["prompt_tokens"], kw["completion_tokens"]))

        inner = _FakeGateway()
        sessions = []

        class _FakeSession:
            def close(self):
                pass
        def session_factory():
            sessions.append(1)
            return _FakeSession()

        pg = PolicyGateway(inner, build_for_provider=lambda p: (_ for _ in ()).throw(GatewayError("no")),
                           db_session_factory=session_factory)
        ai_context.set_ai_request_context(ai_context.AiRequestContext(
            organization_id=object(), user_id="u1"))
        try:
            with patch("services.ai.gateway.policy.credits", _FakeCredits):
                result = pg.complete(system="s", messages=[], max_tokens=1,
                                     temperature=0, timeout=1, model=None,
                                     task="light")
            self.assertEqual(result.text, "ok")
            self.assertTrue(any(r[0] == "afford" and r[1] == "u1" for r in recorded))
            self.assertIn(("usage", "light", 10, 5), recorded)
        finally:
            ai_context.clear_ai_request_context()


# --- credits integration (real Postgres) -----------------------------------------

if os.getenv("RUN_DB_TESTS") == "1":

    import uuid as _uuid  # noqa: E402

    from database.db_engine import init_db, SessionLocal  # noqa: E402
    from database.models.organization import Organization  # noqa: E402
    from database.models.user import User  # noqa: E402
    from database.models.workspace import Workspace  # noqa: E402
    from services.ai.credits import service as credits  # noqa: E402

    init_db()

    # Deterministic pricing stub: 1 micro-dollar per token (prompt or completion).
    # Patch the SERVICE's imported binding, not the pricing module — service.py
    # binds cost_micros at import time.
    import services.ai.credits.service as _svc
    _svc.cost_micros = lambda provider, model, p, c: int(p) + int(c)

    class _Org:
        def __init__(self, db):
            org = Organization(id=_uuid.uuid4(), name=f"org-{_uuid.uuid4().hex[:6]}",
                               supportEmail=f"s-{_uuid.uuid4().hex[:6]}@test.local")
            org.createdBy, org.modifiedBy = org.id, org.id
            db.add(org); db.flush()
            self.id = org.id
            self.user_ids = []
            for i in range(2):
                uid = _uuid.uuid4()
                db.add(User(id=uid, name=f"u{i}-{uid.hex[:6]}",
                            email=f"{uid.hex[:10]}@test.local", password="x",
                            organizationId=org.id, role="participant",
                            createdBy=uid, modifiedBy=uid))
                self.user_ids.append(uid)
            ws = Workspace(id=_uuid.uuid4(), name="ws", organizationId=org.id,
                           userId=self.user_ids[0],
                           createdBy=self.user_ids[0], modifiedBy=self.user_ids[0])
            db.add(ws)
            db.commit()

    class TestCreditsIntegration(unittest.TestCase):
        def setUp(self):
            self.db = SessionLocal()
            self.org = _Org(self.db)
            self.user = self.org.user_ids[0]
            self.other = self.org.user_ids[1]

        def tearDown(self):
            self.db.rollback()
            self.db.close()

        def test_no_allocation_means_unlimited(self):
            self.assertIsNone(credits.remaining_micros(
                self.db, organization_id=self.org.id, user_id=self.user))
            credits.assert_can_consume(
                self.db, organization_id=self.org.id, user_id=self.user)  # no raise

        def test_allocation_budget_and_ledger(self):
            credits.set_allocation(
                self.db, organization_id=self.org.id, user_id=self.user,
                monthly_cents=100, actor_id=self.user)
            credits.record_usage(
                self.db, organization_id=self.org.id, user_id=self.user,
                task="generation", provider="nebius", model="m",
                prompt_tokens=30, completion_tokens=10)
            remaining = credits.remaining_micros(
                self.db, organization_id=self.org.id, user_id=self.user)
            self.assertEqual(remaining, 1_000_000 - 40)
            self.assertNotEqual(credits.remaining_micros(
                self.db, organization_id=self.org.id, user_id=self.other), 60)

        def test_exhausted_user_is_refused(self):
            credits.set_allocation(
                self.db, organization_id=self.org.id, user_id=self.other,
                monthly_cents=1, actor_id=self.user)  # 10 000 micros
            credits.record_usage(
                self.db, organization_id=self.org.id, user_id=self.other,
                task="generation", provider="nebius", model="m",
                prompt_tokens=8000, completion_tokens=4000)  # 12 000 micros
            with self.assertRaises(credits.AiCreditsExhaustedError):
                credits.assert_can_consume(
                    self.db, organization_id=self.org.id, user_id=self.other)

        def test_org_summary_is_charging_basis(self):
            credits.set_allocation(
                self.db, organization_id=self.org.id, user_id=self.user,
                monthly_cents=1000, actor_id=self.user)
            credits.record_usage(
                self.db, organization_id=self.org.id, user_id=self.user,
                task="generation", provider="nebius", model="m",
                prompt_tokens=100, completion_tokens=50)
            summary = credits.monthly_org_summary(
                self.db, organization_id=self.org.id)
            self.assertEqual(summary["seats"], 2)
            self.assertEqual(summary["activeUsers"], 1)
            self.assertEqual(summary["usage"][0]["totalTokens"], 150)
            self.assertEqual(summary["totalCostMicros"], 150)

        def test_over_budget_shows_negative_remaining(self):
            # admin sets $0.01 after $0.12 was spent → remaining -11 000 micros
            credits.set_allocation(
                self.db, organization_id=self.org.id, user_id=self.user,
                monthly_cents=1, actor_id=self.user)  # 10 000 micros
            credits.record_usage(
                self.db, organization_id=self.org.id, user_id=self.user,
                task="generation", provider="nebius", model="m",
                prompt_tokens=8000, completion_tokens=4000)  # 12 000 micros
            remaining = credits.remaining_micros(
                self.db, organization_id=self.org.id, user_id=self.user)
            self.assertEqual(remaining, 10_000 - 12_000)
            from core.exception_handler import AppError
            with self.assertRaises(credits.AiCreditsExhaustedError):
                credits.assert_can_consume(
                    self.db, organization_id=self.org.id, user_id=self.user)

        def test_two_category_split(self):
            # ingestion rows (task='ingestion') vs response rows split cleanly
            credits.set_allocation(
                self.db, organization_id=self.org.id, user_id=self.user,
                monthly_cents=10_000, actor_id=self.user)
            credits.record_usage(
                self.db, organization_id=self.org.id, user_id=self.user,
                task="ingestion", provider="nebius", model="m",
                prompt_tokens=400, completion_tokens=0)
            credits.record_usage(
                self.db, organization_id=self.org.id, user_id=self.user,
                task="generation", provider="nebius", model="m",
                prompt_tokens=100, completion_tokens=50)
            split = credits.used_micros_by_category(
                self.db, user_id=self.user)
            self.assertEqual(split["ingestion"], 400)
            self.assertEqual(split["response"], 150)
            summary = credits.monthly_org_summary(
                self.db, organization_id=self.org.id)
            self.assertEqual(summary["ingestionCostMicros"], 400)
            self.assertEqual(summary["responseCostMicros"], 150)
            self.assertEqual(summary["totalCostMicros"], 550)
            ts = credits.monthly_spend_timeseries(
                self.db, organization_id=self.org.id, months=6)
            current = [p for p in ts if p["period"] == credits.current_period()][0]
            self.assertEqual(current["ingestionMicros"], 400)
            self.assertEqual(current["responseMicros"], 150)

        def test_allocation_history_is_recorded(self):
            # every allocation change appends an audit row: who, when, what, prev
            credits.set_allocation(
                self.db, organization_id=self.org.id, user_id=self.user,
                monthly_cents=1000, actor_id=self.user, note="initial grant")
            credits.set_allocation(
                self.db, organization_id=self.org.id, user_id=self.user,
                monthly_cents=500, actor_id=self.other, note="budget cut")
            history = credits.allocation_history(
                self.db, organization_id=self.org.id, user_id=self.user)
            self.assertEqual(len(history), 2)
            newest, oldest = history[0], history[1]
            self.assertEqual(newest["monthlyCents"], 500)
            self.assertEqual(newest["previousCents"], 1000)
            self.assertEqual(newest["note"], "budget cut")
            self.assertTrue(newest["changedByName"].startswith("u1-"))  # actor = self.other
            self.assertEqual(oldest["monthlyCents"], 1000)
            self.assertIsNone(oldest["previousCents"])  # first grant

        def test_estimate_gate_blocks_expensive_call(self):
            # budget 1 cent (10 000 micros) vs 12 000 micros already spent →
            # remaining -2 000; even a cheap estimate must refuse
            credits.set_allocation(
                self.db, organization_id=self.org.id, user_id=self.other,
                monthly_cents=1, actor_id=self.user)
            credits.record_usage(
                self.db, organization_id=self.org.id, user_id=self.other,
                task="generation", provider="nebius", model="m",
                prompt_tokens=8000, completion_tokens=4000)  # 12 000 micros
            with self.assertRaises(credits.AiCreditsExhaustedError):
                credits.assert_can_afford(
                    self.db, organization_id=self.org.id, user_id=self.other,
                    estimated_micros=500)

        def test_non_member_cannot_be_allocated(self):
            from core.exception_handler import AppError
            outsider = _uuid.uuid4()
            with self.assertRaises(AppError):
                credits.set_allocation(
                    self.db, organization_id=self.org.id, user_id=outsider,
                    monthly_cents=100, actor_id=self.user)


class TestThreeLayerFallback(unittest.TestCase):
    """Every generation task resolves through a 3-layer chain by default."""

    def setUp(self):
        os.environ["RAG_RESPONSE_MODEL"] = "primary/model-a"
        os.environ.pop("RAG_MODEL_LIGHT", None)
        os.environ.pop("RAG_FALLBACK_LIGHT", None)
        os.environ.pop("RAG_FALLBACK_GENERATION", None)

    def tearDown(self):
        for k in ("RAG_RESPONSE_MODEL", "RAG_MODEL_LIGHT",
                  "RAG_FALLBACK_LIGHT", "RAG_FALLBACK_GENERATION"):
            os.environ.pop(k, None)

    def test_default_chain_has_three_layers(self):
        for task in ("generation", "routing", "light"):
            chain = resolve_chain(task)
            self.assertEqual(len(chain), 3, f"{task} chain: {chain}")
            self.assertNotEqual(chain[0].model, chain[1].model)
            self.assertNotEqual(chain[1].model, chain[2].model)

    def test_embedding_never_falls_back(self):
        # dimension invariant: a different embedding model would silently
        # change the vector space of the index/query
        self.assertEqual(len(resolve_chain("embedding")), 1)

    def test_env_chain_wins_over_default(self):
        os.environ["RAG_FALLBACK_LIGHT"] = "openai:gpt-4.1-mini"
        chain = resolve_chain("light")
        self.assertEqual([c.provider for c in chain], ["", "openai"])
        self.assertEqual(len(chain), 2)  # exactly the env chain, no padding

    def test_duplicate_models_deduped(self):
        os.environ["RAG_FALLBACK_LIGHT"] = "primary/model-a"
        self.assertEqual(len(resolve_chain("light")), 1)
