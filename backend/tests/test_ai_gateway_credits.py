"""Model gateway + AI credits tests.

Unit (DB-free): database-configured model selection, retry/fallback chains,
PolicyGateway usage recording.
Integration (RUN_DB_TESTS=1): credit allocation, balance, enforcement
(exhausted → refusal), ledger writes, org rollup.
"""

from __future__ import annotations

import os
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.ai.gateways.base import (
    BaseGateway,
    GatewayCancelled,
    GatewayError,
    GenerationResult,
)
from services.ai.gateway.selection import ModelChoice
from services.ai.gateway import resilience
from services.ai.gateway.policy import PolicyGateway


class _FakeGateway(BaseGateway):
    provider_name = "fake"

    def __init__(self, fail_times: int = 0, text: str = "ok"):
        self.fail_times = fail_times
        self.calls = 0
        self.text = text
        self.models = []
        self.embedding_models = []

    def complete(self, *, system, messages, max_tokens, temperature, timeout,
                 model, tools=None, tool_choice=None, **kwargs):
        self.calls += 1
        self.models.append(model)
        if self.calls <= self.fail_times:
            raise GatewayError("provider 429")
        return GenerationResult(text=self.text, model=model, prompt_tokens=10,
                                completion_tokens=5, provider=self.provider_name)

    def embed_query(self, text, model, timeout, dimensions=None, cancel_event=None):
        self.embedding_models.append(model)
        return [0.0] * 8


class TestDatabaseModelSelection(unittest.TestCase):
    def setUp(self):
        self.inner = _FakeGateway()
        self.gateway = PolicyGateway(
            self.inner, build_for_provider=lambda provider: self.inner,
            db_session_factory=lambda: None,
        )

    def test_completion_uses_database_chain_when_model_is_unset(self):
        chain = [{"gateway": "db-gateway", "provider": "db-gateway", "model": "db-chat"}]
        with patch("services.ai.gateway.model_config.resolve_for_org", return_value=chain), \
                patch("services.ai.gateway.policy._ensure_gateway_active", return_value=True):
            result = self.gateway.complete(
                system="", messages=[], max_tokens=8, temperature=0,
                timeout=1, model=None, task="generation",
            )
        self.assertEqual(result.model, "db-chat")
        self.assertEqual(self.inner.models, ["db-chat"])

    def test_mock_mode_uses_scripted_candidate_without_database_catalog(self):
        with patch("services.ai.config.get_ai_config") as get_config, \
                patch("services.ai.gateway.model_config.resolve_for_org",
                      side_effect=AssertionError("mock mode must not query model catalog")):
            get_config.return_value.gateway_mode = "mock"
            result = self.gateway.complete(
                system="", messages=[], max_tokens=8, temperature=0,
                timeout=1, model=None, task="light",
            )

        self.assertEqual(result.model, "mock_scripted")
        self.assertEqual(self.inner.models, ["mock_scripted"])

    def test_routing_task_does_not_retry_same_candidate(self):
        # Routing is fail-open and latency-bound: a transient failure must
        # advance the chain immediately, never burn same-model retries.
        resilience.reset_circuit_breakers()
        self.inner.fail_times = 99
        chain = [{"gateway": "db-gateway", "provider": "db-gateway", "model": "db-chat"}]
        with patch.dict(os.environ, {
            "RAG_GATEWAY_MAX_RETRIES": "2", "RAG_GATEWAY_RETRY_BASE_S": "0.01",
        }), patch("services.ai.gateway.model_config.resolve_for_org",
                  return_value=chain), \
                patch("services.ai.gateway.policy._ensure_gateway_active", return_value=True):
            with self.assertRaises(GatewayError):
                self.gateway.complete(
                    system="", messages=[], max_tokens=8, temperature=0,
                    timeout=1, model=None, task="routing",
                )
        self.assertEqual(self.inner.calls, 1)
        resilience.reset_circuit_breakers()

    def test_generation_task_still_retries_same_candidate(self):
        resilience.reset_circuit_breakers()
        self.inner.fail_times = 1
        chain = [{"gateway": "db-gateway", "provider": "db-gateway", "model": "db-chat"}]
        with patch.dict(os.environ, {
            "RAG_GATEWAY_MAX_RETRIES": "2", "RAG_GATEWAY_RETRY_BASE_S": "0.01",
        }), patch("services.ai.gateway.model_config.resolve_for_org",
                  return_value=chain), \
                patch("services.ai.gateway.policy._ensure_gateway_active", return_value=True):
            result = self.gateway.complete(
                system="", messages=[], max_tokens=8, temperature=0,
                timeout=1, model=None, task="generation",
            )
        self.assertEqual(result.model, "db-chat")
        self.assertEqual(self.inner.calls, 2)  # one same-model retry
        resilience.reset_circuit_breakers()

    def test_embedding_uses_code_config_when_model_is_unset(self):
        with patch("services.ai.config.get_ai_config") as get_config:
            get_config.return_value.embedding_model = "code-embedding"
            result = self.gateway.embed_query("query", model=None, timeout=1)
        self.assertEqual(len(result), 8)
        self.assertEqual(self.inner.embedding_models, ["code-embedding"])


class TestResilience(unittest.TestCase):
    def setUp(self):
        os.environ["RAG_GATEWAY_MAX_RETRIES"] = "1"
        os.environ["RAG_GATEWAY_RETRY_BASE_S"] = "0.01"
        # Breakers are process-wide; unittest discovery (CI) has no pytest
        # conftest isolation, so reset explicitly around every test here.
        resilience.reset_circuit_breakers()

    def tearDown(self):
        for k in ("RAG_GATEWAY_MAX_RETRIES", "RAG_GATEWAY_RETRY_BASE_S"):
            os.environ.pop(k, None)
        resilience.reset_circuit_breakers()

    def _runner(self, providers: dict):
        def build(candidate):
            if isinstance(candidate, dict):
                provider = candidate.get("provider") or ""
                return providers[provider or "primary"]
            return providers[candidate.provider or "primary"]
        def call(candidate, model):
            gateway = build(candidate)
            return gateway.complete(system="s", messages=[], max_tokens=1,
                                    temperature=0, timeout=1, model=model)
        return build, call

    def test_empty_chain_does_not_select_a_code_defined_model(self):
        build, call = self._runner({})
        with self.assertRaisesRegex(GatewayError, "database-configured model candidates"):
            resilience.complete_with_resilience(
                task="generation", build_gateway=build, complete_call=call, chain=[]
            )

    def test_retry_same_candidate_then_success(self):
        g = _FakeGateway(fail_times=1)
        build, call = self._runner({"primary": g})
        result = resilience.complete_with_resilience(
            task="light", build_gateway=build, complete_call=call,
            chain=[ModelChoice(provider="primary", model="primary/model", task="light")])
        self.assertEqual(result.text, "ok")
        self.assertEqual(g.calls, 2)  # one retry

    def test_fallback_to_next_candidate(self):
        primary = _FakeGateway(fail_times=99)
        backup = _FakeGateway(text="from-backup")
        build, call = self._runner({"primary": primary, "backup": backup})
        chain = [
            ModelChoice(provider="primary", model="primary/model-a", task="light"),
            ModelChoice(provider="backup", model="backup-model", task="light"),
        ]
        result = resilience.complete_with_resilience(
            task="light", build_gateway=build, complete_call=call, chain=chain)
        self.assertEqual(result.text, "from-backup")
        self.assertGreater(primary.calls, 0)

    def test_cancellation_does_not_retry_or_fallback(self):
        calls = []
        fallbacks = []
        cancelled = GatewayCancelled("client disconnected")

        def call(_candidate, model):
            calls.append(model)
            raise cancelled

        chain = [
            ModelChoice(provider="primary", model="primary/model", task="generation"),
            ModelChoice(provider="backup", model="backup/model", task="generation"),
        ]
        with self.assertRaises(GatewayCancelled) as raised:
            resilience.complete_with_resilience(
                task="generation",
                build_gateway=lambda _candidate: object(),
                complete_call=call,
                chain=chain,
                retries_override=3,
                on_fallback=lambda source, target: fallbacks.append((source, target)),
            )

        self.assertIs(raised.exception, cancelled)
        self.assertEqual(calls, ["primary/model"])
        self.assertEqual(fallbacks, [])

    def test_all_candidates_fail_raises(self):
        build, call = self._runner({
            "primary": _FakeGateway(fail_times=99),
        })
        with self.assertRaises(GatewayError) as ctx:
            resilience.complete_with_resilience(
                task="light", build_gateway=build, complete_call=call,
                chain=[ModelChoice(provider="primary", model="primary/model", task="light")])
        self.assertIn("All model candidates failed", str(ctx.exception))

    def test_deadline_prevents_fallback_attempts(self):
        build, call = self._runner({"primary": _FakeGateway(), "backup": _FakeGateway()})
        chain = [
            ModelChoice(provider="primary", model="primary/model-a", task="light"),
            ModelChoice(provider="backup", model="backup/model", task="light"),
        ]
        calls = []

        def unexpected_call(candidate, model):
            calls.append(model)
            return call(candidate, model)

        with self.assertRaises(GatewayError):
            resilience.complete_with_resilience(
                task="light", build_gateway=build, complete_call=unexpected_call,
                chain=chain, deadline=time.monotonic() - 1,
            )
        self.assertEqual(calls, [])

    def test_permanent_failure_advances_the_chain_without_retrying(self):
        class _Permanent(_FakeGateway):
            def complete(self, **kwargs):
                self.calls += 1
                raise GatewayError("invalid request", status_code=400)

        primary = _Permanent()
        backup = _FakeGateway(text="from-backup")
        build, call = self._runner({"primary": primary, "backup": backup})
        chain = [
            ModelChoice(provider="primary", model="primary/model", task="generation"),
            ModelChoice(provider="backup", model="backup/model", task="generation"),
        ]
        result = resilience.complete_with_resilience(
            task="generation", build_gateway=build, complete_call=call,
            chain=chain, retries_override=2,
        )
        self.assertEqual(result.text, "from-backup")
        # A 400 is a caller error: retrying the same candidate cannot help.
        self.assertEqual(primary.calls, 1)

    def test_retry_after_is_honored_as_a_backoff_floor(self):
        class _Throttled(_FakeGateway):
            def complete(self, **kwargs):
                self.calls += 1
                raise GatewayError(
                    "rate limited this request", status_code=429, retry_after=2.0,
                )

        gateway = _Throttled()
        build, call = self._runner({"primary": gateway})
        with patch.object(resilience.time, "sleep") as sleep:
            with self.assertRaises(GatewayError):
                resilience.complete_with_resilience(
                    task="light", build_gateway=build, complete_call=call,
                    chain=[ModelChoice(
                        provider="primary", model="primary/model", task="light")],
                    retries_override=1,
                )
        sleep.assert_called_once()
        self.assertGreaterEqual(sleep.call_args.args[0], 1.0)

    def test_repeated_transient_failures_open_the_provider_circuit(self):
        gateway = _FakeGateway(fail_times=99)
        build, call = self._runner({"circuit-provider": gateway})
        chain = [ModelChoice(
            provider="circuit-provider", model="m", task="light")]
        with patch.dict(os.environ, {
            "RAG_GATEWAY_CIRCUIT_THRESHOLD": "2",
            "RAG_GATEWAY_CIRCUIT_COOLDOWN_S": "60",
        }):
            with self.assertRaises(GatewayError):
                resilience.complete_with_resilience(
                    task="light", build_gateway=build, complete_call=call,
                    chain=chain, retries_override=1,
                )
            self.assertEqual(
                resilience.circuit_state("circuit-provider"), "open"
            )
            calls_before = gateway.calls
            with self.assertRaisesRegex(GatewayError, "circuit open"):
                resilience.complete_with_resilience(
                    task="light", build_gateway=build, complete_call=call,
                    chain=chain, retries_override=1,
                )
            self.assertEqual(gateway.calls, calls_before)

    def test_deadline_covers_retry_backoff_and_fallbacks(self):
        primary = _FakeGateway(fail_times=10)
        backup = _FakeGateway(text="backup")
        build, call = self._runner({"primary": primary, "backup": backup})
        chain = [
            ModelChoice(provider="primary", model="primary/model-a", task="generation"),
            ModelChoice(provider="backup", model="backup/model", task="generation"),
        ]
        with patch.object(resilience, "retry_base_seconds", return_value=1.0):
            with self.assertRaises(GatewayError):
                resilience.complete_with_resilience(
                    task="generation", build_gateway=build, complete_call=call,
                    chain=chain, retries_override=1, deadline=time.monotonic() + 0.02,
                )
        self.assertEqual(primary.calls, 1)
        self.assertEqual(backup.calls, 0)


class TestProviderErrorMetadata(unittest.TestCase):
    def test_output_cap_errors_are_permanent(self):
        for message in (
            "Generation hit the output cap before producing content - "
            "raise the output cap for this task or select a model that emits a response.",
            "nebius truncated the structured response at the output cap; "
            "raise the cap or simplify the schema",
        ):
            exc = GatewayError(message)
            self.assertFalse(exc.retryable, message)
            self.assertEqual(resilience.classify_error(exc), "permanent")

    def test_retry_after_header_is_parsed(self):
        from services.ai.gateways.openai_compat import _parse_retry_after

        self.assertEqual(_parse_retry_after({"Retry-After": "3"}), 3.0)
        self.assertEqual(_parse_retry_after({"Retry-After": "0"}), 0.0)
        self.assertIsNone(_parse_retry_after({"Retry-After": "soon"}))
        self.assertIsNone(_parse_retry_after({}))

    def test_provider_http_error_carries_status_and_retry_hint(self):
        from services.ai.gateways.openai_compat import _response_error

        class _Response:
            status_code = 429
            headers = {"Retry-After": "2"}
            text = "rate limited"

            def json(self):
                return {"usage": {"prompt_tokens": 7, "completion_tokens": 0}}

        error = _response_error(_Response(), "provider")
        self.assertEqual(error.status_code, 429)
        self.assertEqual(error.retry_after, 2.0)
        self.assertTrue(error.retryable)
        self.assertFalse(error.permanent)

    def test_caller_error_is_classified_permanent(self):
        error = GatewayError("bad arguments", status_code=400)
        self.assertFalse(error.retryable)
        self.assertTrue(error.permanent)


class TestGatewayResolutionCache(unittest.TestCase):
    def test_gateway_state_is_cached_and_invalidated(self):
        from services.ai.gateway import policy

        calls = {"n": 0}

        class _Rows:
            def first(self):
                return (True, True)

        class _Session:
            def execute(self, stmt):
                calls["n"] += 1
                return _Rows()

            def close(self):
                pass

        policy._gateway_state_cache.clear()
        with patch("database.db_engine.SessionLocal", lambda: _Session()):
            self.assertEqual(
                policy._gateway_row_state("cached-gw"), (True, True))
            self.assertEqual(
                policy._gateway_row_state("cached-gw"), (True, True))
            # One DB read for repeated resolution inside the TTL.
            self.assertEqual(calls["n"], 1)

            policy.invalidate_gateway_resolution("cached-gw")
            self.assertEqual(
                policy._gateway_row_state("cached-gw"), (True, True))
            self.assertEqual(calls["n"], 2)


class TestPolicyGatewayUsage(unittest.TestCase):
    def setUp(self):
        resilience.reset_circuit_breakers()

    def tearDown(self):
        resilience.reset_circuit_breakers()

    def test_usage_recorded_per_call(self):
        from services.ai.gateway.policy import PolicyGateway
        from services.ai.gateway import context as ai_context

        recorded = []
        class _FakeCredits:
            @staticmethod
            def reserve_budget(db, **kw):
                recorded.append(("reserve", kw["user_id"], kw["estimated_micros"]))
                return None

            @staticmethod
            def record_usage(db, **kw):
                recorded.append(("usage", kw["task"], kw["prompt_tokens"], kw["completion_tokens"]))
                return True

            @staticmethod
            def release_reservation(db, reservation_id):
                recorded.append(("release", reservation_id))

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
        import uuid as _uuid
        ai_context.set_ai_request_context(ai_context.AiRequestContext(
            organization_id=_uuid.uuid4(), user_id="u1"))
        try:
            with patch("services.ai.gateway.policy.credits", _FakeCredits), \
                 patch("services.ai.gateway.model_config.resolve_for_org",
                       return_value=[ModelChoice(provider="", model="test-model", task="light")]), \
                 patch("services.ai.credits.pricing.estimate_cost_micros", return_value=7):
                result = pg.complete(system="s", messages=[], max_tokens=1,
                                     temperature=0, timeout=1, model=None,
                                     task="light")
            self.assertEqual(result.text, "ok")
            self.assertTrue(any(r[0] == "reserve" and r[1] == "u1" for r in recorded))
            self.assertIn(("usage", "light", 10, 5), recorded)
            self.assertEqual(inner.models, ["test-model"])
        finally:
            ai_context.clear_ai_request_context()

    def test_failed_attempt_is_ledgered_before_fallback(self):
        from services.ai.gateway.policy import PolicyGateway
        from services.ai.gateway import context as ai_context

        events = []
        reservations = []

        class _Credits:
            @staticmethod
            def reserve_budget(db, **kwargs):
                reservation_id = f"reservation-{len(reservations) + 1}"
                reservations.append(reservation_id)
                return reservation_id

            @staticmethod
            def record_usage(db, **kwargs):
                events.append(kwargs)
                return True

        class _ProviderUsageFailure(_FakeGateway):
            def complete(self, **kwargs):
                self.calls += 1
                self.models.append(kwargs.get("model"))
                raise GatewayError(
                    "provider failed after usage",
                    prompt_tokens=3,
                    completion_tokens=2,
                )

        primary = _ProviderUsageFailure()
        backup = _FakeGateway()
        gateway = PolicyGateway(
            _FakeGateway(),
            build_for_provider=lambda provider: {
                "primary": primary, "backup": backup,
            }[provider],
            db_session_factory=lambda: type("Session", (), {"close": lambda self: None})(),
        )
        import uuid as _uuid
        ai_context.set_ai_request_context(ai_context.AiRequestContext(
            organization_id=_uuid.uuid4(), user_id=_uuid.uuid4()))
        chain = [
            ModelChoice(provider="primary", model="model-a", task="light"),
            ModelChoice(provider="backup", model="model-b", task="light"),
        ]
        try:
            with patch("services.ai.gateway.policy.credits", _Credits), \
                 patch("services.ai.gateway.model_config.resolve_for_org", return_value=chain), \
                 patch("services.ai.credits.pricing.estimate_cost_micros", return_value=1):
                result = gateway.complete(
                    system="s", messages=[], max_tokens=1, temperature=0,
                    timeout=1, model=None, task="light")
            self.assertEqual(result.text, "ok")
            self.assertTrue(any(
                row["model"] == "model-a" and row["failed"]
                and row["prompt_tokens"] == 3 and row["completion_tokens"] == 2
                and row["metadata_json"]["usage_available"] is True
                for row in events
            ))
            self.assertTrue(any(
                row["model"] == "model-b" and not row["failed"]
                for row in events
            ))
            self.assertEqual(len(reservations), 2)
            self.assertEqual(
                {row["reservation_id"] for row in events},
                set(reservations),
            )
        finally:
            ai_context.clear_ai_request_context()

    def test_successful_response_is_not_returned_when_usage_cannot_be_saved(self):
        from services.ai.gateway.policy import AiUsageAccountingError, PolicyGateway
        from services.ai.gateway import context as ai_context

        import uuid as _uuid
        reservation_id = _uuid.uuid4()
        writes = []
        releases = []

        class _Credits:
            @staticmethod
            def reserve_budget(db, **kwargs):
                return reservation_id

            @staticmethod
            def record_usage(db, **kwargs):
                writes.append(kwargs)
                return False

            @staticmethod
            def release_reservation(db, value):
                releases.append(value)

        gateway = PolicyGateway(
            _FakeGateway(),
            build_for_provider=lambda provider: _FakeGateway(),
            db_session_factory=lambda: type("Session", (), {"close": lambda self: None})(),
        )
        ai_context.set_ai_request_context(ai_context.AiRequestContext(
            organization_id=_uuid.uuid4(), user_id=_uuid.uuid4()))
        try:
            with patch("services.ai.gateway.policy.credits", _Credits), \
                 patch("services.ai.credits.pricing.estimate_cost_micros", return_value=1):
                with self.assertRaises(AiUsageAccountingError):
                    gateway.complete(
                        system="s", messages=[], max_tokens=1, temperature=0,
                        timeout=1, model="model-a", task="light")
            self.assertEqual(len(writes), 3)
            self.assertEqual(releases, [])
        finally:
            ai_context.clear_ai_request_context()

    def test_embedding_is_reserved_before_provider_call(self):
        from services.ai.gateway.policy import PolicyGateway
        from services.ai.gateway import context as ai_context

        events = []
        class _Credits:
            @staticmethod
            def reserve_budget(db, **kw):
                events.append("reserve")
                return None

            @staticmethod
            def record_usage(db, **kw):
                events.append("record")
                return True

            @staticmethod
            def release_reservation(db, reservation_id):
                events.append("release")

        class _EmbeddingGateway(_FakeGateway):
            def embed_query(self, text, model, timeout, dimensions=None):
                events.append("embed")
                return [0.0] * 8

        gateway = PolicyGateway(
            _EmbeddingGateway(),
            build_for_provider=lambda provider: _FakeGateway(),
            db_session_factory=lambda: type("Session", (), {"close": lambda self: None})(),
        )
        import uuid as _uuid
        ai_context.set_ai_request_context(ai_context.AiRequestContext(
            organization_id=_uuid.uuid4(), user_id=_uuid.uuid4()))
        try:
            with patch("services.ai.gateway.policy.credits", _Credits), \
                 patch("services.ai.credits.pricing.estimate_cost_micros", return_value=1):
                gateway.embed_query("query text", model="embedding-model", timeout=1)
            self.assertEqual(events, ["reserve", "embed", "record"])
        finally:
            ai_context.clear_ai_request_context()

    def test_embedding_retries_are_reserved_and_ledgered_per_attempt(self):
        from services.ai.gateway.policy import PolicyGateway
        from services.ai.gateway import context as ai_context

        events = []
        reservations = []

        class _Credits:
            @staticmethod
            def reserve_budget(db, **kwargs):
                reservation_id = f"embedding-reservation-{len(reservations) + 1}"
                reservations.append(reservation_id)
                return reservation_id

            @staticmethod
            def record_usage(db, **kwargs):
                events.append(kwargs)
                return True

        class _FlakyEmbeddingGateway(_FakeGateway):
            def embed_query(self, text, model, timeout, dimensions=None):
                self.embedding_models.append(model)
                if len(self.embedding_models) == 1:
                    raise GatewayError(
                        "temporary embedding failure",
                        prompt_tokens=7,
                        completion_tokens=1,
                    )
                return [0.0] * 8

        gateway = PolicyGateway(
            _FlakyEmbeddingGateway(),
            build_for_provider=lambda provider: _FakeGateway(),
            db_session_factory=lambda: type("Session", (), {"close": lambda self: None})(),
        )
        import uuid as _uuid
        ai_context.set_ai_request_context(ai_context.AiRequestContext(
            organization_id=_uuid.uuid4(), user_id=_uuid.uuid4()))
        try:
            with patch("services.ai.gateway.policy.credits", _Credits), \
                 patch("services.ai.gateway.policy.max_retries", return_value=1), \
                 patch("services.ai.gateway.policy.retry_base_seconds", return_value=0), \
                 patch("services.ai.credits.pricing.estimate_cost_micros", return_value=1):
                gateway.embed_query("query text", model="embedding-model", timeout=1)
            self.assertEqual(len(reservations), 2)
            self.assertEqual(len(events), 2)
            self.assertEqual(events[0]["prompt_tokens"], 7)
            self.assertEqual(events[0]["completion_tokens"], 1)
            self.assertTrue(events[0]["failed"])
            self.assertFalse(events[1]["failed"])
            self.assertEqual(
                [event["reservation_id"] for event in events],
                reservations,
            )
        finally:
            ai_context.clear_ai_request_context()

    def test_price_per_token_uses_shared_database_price_lookup(self):
        from services.ai.credits.pricing import price_per_token

        with patch("services.ai.credits.pricing._price_per_m",
                   return_value=(0.25, 0.75)):
            self.assertEqual(
                price_per_token("gateway", "model"),
                (0.25 / 1_000_000, 0.75 / 1_000_000),
            )

    def test_exhausted_budget_blocks_embedding_provider_call(self):
        from services.ai.gateway.policy import PolicyGateway
        from services.ai.gateway import context as ai_context
        from services.ai.credits.service import AiCreditsExhaustedError

        calls = []

        class _Credits:
            @staticmethod
            def reserve_budget(db, **kw):
                raise AiCreditsExhaustedError("exhausted")

        class _EmbeddingGateway(_FakeGateway):
            def embed_query(self, text, model, timeout, dimensions=None):
                calls.append(text)
                return [0.0] * 8

        gateway = PolicyGateway(
            _EmbeddingGateway(),
            build_for_provider=lambda provider: _FakeGateway(),
            db_session_factory=lambda: type("Session", (), {"close": lambda self: None})(),
        )
        import uuid as _uuid
        ai_context.set_ai_request_context(ai_context.AiRequestContext(
            organization_id=_uuid.uuid4(), user_id=_uuid.uuid4()))
        try:
            with patch("services.ai.gateway.policy.credits", _Credits), \
                 patch("services.ai.credits.pricing.estimate_cost_micros", return_value=1):
                with self.assertRaises(AiCreditsExhaustedError):
                    gateway.embed_query("query text", model="embedding-model", timeout=1)
            self.assertEqual(calls, [])
        finally:
            ai_context.clear_ai_request_context()

    def test_seeded_default_gateway_uses_database_adapter(self):
        from services.ai.gateway.policy import PolicyGateway
        inner = _FakeGateway()
        inner.provider_name = "nebius"
        gateway = PolicyGateway(
            inner, build_for_provider=lambda provider: _FakeGateway(),
            db_session_factory=lambda: None,
        )
        with patch("services.ai.gateway.policy._ensure_gateway_active"), \
             patch("services.ai.gateway.policy._db_gateway_cached") as db_gateway:
            self.assertIs(
                gateway._gateway_for({"gateway": "nebius", "provider": "nebius", "model": "m"}),
                inner,
            )
        db_gateway.assert_not_called()

    def test_default_gateway_uses_database_adapter_with_any_provider_name(self):
        from services.ai.gateway.policy import PolicyGateway
        inner = _FakeGateway()
        inner.provider_name = "openai"
        gateway = PolicyGateway(
            inner, build_for_provider=lambda provider: _FakeGateway(),
            db_session_factory=lambda: None,
        )
        with patch("services.ai.gateway.policy._ensure_gateway_active", return_value=True), \
             patch("services.ai.gateway.policy._db_gateway_cached") as db_gateway:
            self.assertIs(
                gateway._gateway_for(
                    {"gateway": "nebius", "provider": "nebius", "model": "m"}),
                inner,
            )
        db_gateway.assert_not_called()

    def test_disabled_seeded_gateway_is_rejected(self):
        from services.ai.gateway.policy import PolicyGateway
        from services.ai.gateways.base import GatewayError

        inner = _FakeGateway()
        inner.provider_name = "nebius"
        gateway = PolicyGateway(
            inner, build_for_provider=lambda provider: _FakeGateway(),
            db_session_factory=lambda: None,
        )
        with patch("services.ai.gateway.policy._ensure_gateway_active",
                   side_effect=GatewayError("inactive")):
            with self.assertRaises(GatewayError):
                gateway._gateway_for(
                    {"gateway": "nebius", "provider": "nebius", "model": "m"})

    def test_org_chain_can_fallback_across_database_gateways(self):
        from services.ai.gateway.policy import PolicyGateway

        primary = _FakeGateway(fail_times=10)
        backup = _FakeGateway(text="backup")
        chain = [
            {"gateway": "org-primary", "provider": "org-primary", "model": "model-a"},
            {"gateway": "org-backup", "provider": "org-backup", "model": "model-b"},
        ]
        gateway = PolicyGateway(
            _FakeGateway(), build_for_provider=lambda provider: _FakeGateway(),
            db_session_factory=lambda: None,
        )
        with patch("services.ai.gateway.model_config.resolve_for_org", return_value=chain), \
             patch("services.ai.gateway.policy._ensure_gateway_active", return_value=False), \
             patch("services.ai.gateway.policy._db_gateway_cached",
                   side_effect={"org-primary": primary, "org-backup": backup}.get):
            result = gateway.complete(
                system="s", messages=[], max_tokens=1, temperature=0,
                timeout=1, model=None, task="light")
        self.assertEqual(result.text, "backup")
        self.assertEqual(primary.calls, 1)
        self.assertEqual(backup.models, ["model-b"])


# --- credits integration (real Postgres) -----------------------------------------

if os.getenv("RUN_DB_TESTS") == "1":

    import uuid as _uuid  # noqa: E402

    from database.db_engine import init_db, SessionLocal  # noqa: E402
    from database.models.organization import Organization  # noqa: E402
    from database.models.user import User  # noqa: E402
    from database.models.workspace import Workspace  # noqa: E402
    from database.models.ai_credit import AiCreditReservation, AiCreditUsage  # noqa: E402
    from database.models.ai_model_config import (  # noqa: E402
        AiGatewayRegistry, AiModelCatalog, AiModelPrice, AiOrgModelConfig,
    )
    from services.ai.credits import service as credits  # noqa: E402
    from services.ai.credits import pricing  # noqa: E402
    from services.ai.gateway import model_config  # noqa: E402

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

        def test_reservations_prevent_concurrent_overallocation(self):
            credits.set_allocation(
                self.db, organization_id=self.org.id, user_id=self.user,
                monthly_cents=1, actor_id=self.user)
            barrier = Barrier(2)

            def reserve():
                db = SessionLocal()
                try:
                    barrier.wait(timeout=10)
                    try:
                        return credits.reserve_budget(
                            db, organization_id=self.org.id, user_id=self.user,
                            estimated_micros=6000)
                    except credits.AiCreditsExhaustedError:
                        return None
                finally:
                    db.close()

            with ThreadPoolExecutor(max_workers=2) as pool:
                reservations = list(pool.map(lambda _: reserve(), range(2)))

            self.assertEqual(sum(r is not None for r in reservations), 1)
            self.assertEqual(
                credits.remaining_micros(
                    self.db, organization_id=self.org.id, user_id=self.user),
                4000,
            )

        def test_existing_reservation_reduces_remaining_budget(self):
            credits.set_allocation(
                self.db, organization_id=self.org.id, user_id=self.user,
                monthly_cents=1, actor_id=self.user)
            reservation_id = credits.reserve_budget(
                self.db, organization_id=self.org.id, user_id=self.user,
                estimated_micros=6000)
            self.assertIsNotNone(reservation_id)
            self.assertEqual(
                credits.remaining_micros(
                    self.db, organization_id=self.org.id, user_id=self.user),
                4000,
            )
            with self.assertRaises(credits.AiCreditsExhaustedError):
                credits.reserve_budget(
                    self.db, organization_id=self.org.id, user_id=self.user,
                    estimated_micros=5000)

            credits.record_usage(
                self.db, organization_id=self.org.id, user_id=self.user,
                task="embedding", provider="nebius", model="m",
                prompt_tokens=300, completion_tokens=0,
                reservation_id=reservation_id)
            self.assertIsNone(self.db.get(AiCreditReservation, reservation_id))
            self.assertEqual(
                credits.remaining_micros(
                    self.db, organization_id=self.org.id, user_id=self.user),
                9700,
            )

        def test_failed_boolean_persists_in_usage_ledger(self):
            credits.record_usage(
                self.db, organization_id=self.org.id, user_id=self.user,
                task="generation", provider="nebius", model="m",
                prompt_tokens=10, completion_tokens=0, failed=True)
            usage = self.db.query(AiCreditUsage).filter(
                AiCreditUsage.user_id == self.user,
            ).one()
            self.assertIs(usage.failed, True)

        def test_usage_id_makes_ledger_retry_idempotent(self):
            usage_id = _uuid.uuid4()
            usage_args = {
                "organization_id": self.org.id,
                "user_id": self.user,
                "task": "generation",
                "provider": "nebius",
                "model": "m",
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "usage_id": usage_id,
            }
            self.assertTrue(credits.record_usage(self.db, **usage_args))
            self.assertTrue(credits.record_usage(self.db, **usage_args))
            rows = self.db.query(AiCreditUsage).filter(
                AiCreditUsage.id == usage_id,
            ).all()
            self.assertEqual(len(rows), 1)

        def test_previous_period_spend_does_not_reduce_current_budget(self):
            credits.set_allocation(
                self.db, organization_id=self.org.id, user_id=self.user,
                monthly_cents=1, actor_id=self.user)
            self.db.add(AiCreditUsage(
                organization_id=self.org.id,
                user_id=self.user,
                period="2000-01",
                task="generation",
                provider="nebius",
                model="m",
                prompt_tokens=9000,
                completion_tokens=0,
                cost_micros=9000,
                failed=False,
                createdBy=self.user,
                modifiedBy=self.user,
            ))
            self.db.commit()
            self.assertEqual(
                credits.remaining_micros(
                    self.db, organization_id=self.org.id, user_id=self.user),
                10_000,
            )

        def test_database_catalog_price_uses_gateway_name(self):
            gateway_name = f"pricing-{_uuid.uuid4().hex[:8]}"
            gateway = AiGatewayRegistry(
                name=gateway_name, display_name=gateway_name,
                createdBy=self.user, modifiedBy=self.user)
            self.db.add(gateway)
            self.db.flush()
            model_name = f"test-model-{_uuid.uuid4().hex[:8]}"
            self.db.add(AiModelCatalog(
                gateway_id=gateway.id, model=model_name, display_name=model_name,
                modality="chat", allowed=True, active=True,
                input_per_m=0.25, output_per_m=0.75))
            self.db.commit()

            pricing._db_price_cache = None
            try:
                self.assertEqual(
                    pricing._price_per_m(gateway_name, model_name),
                    (0.25, 0.75),
                )
            finally:
                pricing._db_price_cache = None

        def test_model_configuration_can_be_updated_with_price_history(self):
            gateway = AiGatewayRegistry(
                name=f"model-update-{_uuid.uuid4().hex[:8]}",
                display_name="Model update",
                createdBy=self.user,
                modifiedBy=self.user,
            )
            self.db.add(gateway)
            self.db.flush()
            model = model_config.upsert_model(
                self.db, actor_id=self.user, gateway_id=gateway.id,
                model="before-model", display_name="Before model", modality="chat",
                input_per_m=0.1, output_per_m=0.2, allowed=True)
            pricing._db_price_cache = (time.monotonic(), {"stale": {}})

            updated = model_config.update_model(
                self.db, actor_id=self.user, gateway_id=gateway.id,
                model_id=model.id, model="after-model", display_name="After model",
                modality="chat", input_per_m=0.25, output_per_m=0.5,
                allowed=False, active=False)

            self.assertEqual(updated.id, model.id)
            self.assertEqual(updated.model, "after-model")
            self.assertEqual(updated.display_name, "After model")
            self.assertFalse(updated.allowed)
            self.assertFalse(updated.active)
            self.assertEqual(float(updated.input_per_m), 0.25)
            self.assertEqual(float(updated.output_per_m), 0.5)
            self.assertEqual(
                model_config.list_models(self.db, gateway_id=gateway.id),
                [],
            )
            inactive = model_config.list_models(
                self.db, gateway_id=gateway.id, include_inactive=True)
            self.assertEqual([entry["id"] for entry in inactive], [str(model.id)])
            self.assertEqual(
                self.db.query(AiModelPrice).filter(
                    AiModelPrice.model_id == model.id,
                ).count(),
                2,
            )
            self.assertIsNone(pricing._db_price_cache)

        def test_model_delete_requires_org_chains_to_be_removed_first(self):
            from core.exception_handler import BadRequestError

            gateway = AiGatewayRegistry(
                name=f"model-delete-{_uuid.uuid4().hex[:8]}",
                display_name="Model delete",
                createdBy=self.user,
                modifiedBy=self.user,
            )
            self.db.add(gateway)
            self.db.flush()
            model = model_config.upsert_model(
                self.db, actor_id=self.user, gateway_id=gateway.id,
                model="deletable-model", display_name="Deletable model",
                modality="chat", input_per_m=0.1, output_per_m=0.2, allowed=True)
            self.db.add(AiOrgModelConfig(
                organization_id=self.org.id,
                task="generation",
                primary_model_id=model.id,
                fallback1_model_id=None,
                fallback2_model_id=None,
                createdBy=self.user,
                modifiedBy=self.user,
            ))
            self.db.commit()

            with self.assertRaises(BadRequestError):
                model_config.delete_model(
                    self.db, gateway_id=gateway.id, model_id=model.id)
            self.assertIsNotNone(self.db.get(AiModelCatalog, model.id))

            model_config.delete_org_model_config(
                self.db, organization_id=self.org.id, task="generation")
            self.assertTrue(model_config.delete_model(
                self.db, gateway_id=gateway.id, model_id=model.id))
            self.assertIsNone(self.db.get(AiModelCatalog, model.id))
            self.assertEqual(
                self.db.query(AiModelPrice).filter(
                    AiModelPrice.model_id == model.id,
                ).count(),
                0,
            )

        def test_org_model_chain_resolves_gateway_and_model(self):
            gateway_name = f"chain-{_uuid.uuid4().hex[:8]}"
            gateway = AiGatewayRegistry(
                name=gateway_name, display_name=gateway_name,
                createdBy=self.user, modifiedBy=self.user)
            self.db.add(gateway)
            self.db.flush()
            model_name = f"org-model-{_uuid.uuid4().hex[:8]}"
            model = AiModelCatalog(
                gateway_id=gateway.id, model=model_name, display_name=model_name,
                modality="chat", allowed=True, active=True,
                input_per_m=0.1, output_per_m=0.2)
            self.db.add(model)
            self.db.flush()
            self.db.add(AiOrgModelConfig(
                organization_id=self.org.id,
                task="generation",
                primary_model_id=model.id,
                fallback1_model_id=None,
                fallback2_model_id=None,
                createdBy=self.user,
                modifiedBy=self.user,
            ))
            self.db.commit()
            model_config._invalidate(self.org.id)

            chain = model_config.resolve_for_org(self.org.id, "generation")
            self.assertEqual(chain[0]["gateway"], gateway_name)
            self.assertEqual(chain[0]["model"], model_name)

        def test_org_model_chain_skips_inactive_gateway(self):
            disabled_gateway = AiGatewayRegistry(
                name=f"disabled-{_uuid.uuid4().hex[:8]}",
                display_name="Disabled",
                active=False,
                createdBy=self.user,
                modifiedBy=self.user,
            )
            active_gateway = AiGatewayRegistry(
                name=f"active-{_uuid.uuid4().hex[:8]}",
                display_name="Active",
                active=True,
                createdBy=self.user,
                modifiedBy=self.user,
            )
            self.db.add_all([disabled_gateway, active_gateway])
            self.db.flush()
            disabled_model = AiModelCatalog(
                gateway_id=disabled_gateway.id, model="disabled-model",
                display_name="Disabled model", modality="chat", allowed=True,
                active=True)
            active_model = AiModelCatalog(
                gateway_id=active_gateway.id, model="active-model",
                display_name="Active model", modality="chat", allowed=True,
                active=True)
            self.db.add_all([disabled_model, active_model])
            self.db.flush()
            self.db.add(AiOrgModelConfig(
                organization_id=self.org.id,
                task="generation",
                primary_model_id=disabled_model.id,
                fallback1_model_id=active_model.id,
                fallback2_model_id=None,
                createdBy=self.user,
                modifiedBy=self.user,
            ))
            self.db.commit()
            model_config._invalidate(self.org.id)

            chain = model_config.resolve_for_org(self.org.id, "generation")
            self.assertEqual(
                [(candidate["gateway"], candidate["model"]) for candidate in chain],
                [(active_gateway.name, active_model.model)],
            )


if __name__ == '__main__':
    unittest.main()
