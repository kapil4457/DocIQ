"""Enterprise operations: telemetry/redaction, envelope encryption,
distributed leases, rollout flags, versioned migrations, publisher
configuration and readiness checks. All DB-free or in-memory SQLite.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("JWT_SECRET_KEY", "unit-test-secret")

from utils import telemetry  # noqa: E402


class TestRedaction(unittest.TestCase):
    def setUp(self):
        telemetry.reset_metrics_for_tests()

    def tearDown(self):
        telemetry.reset_metrics_for_tests()

    def test_sensitive_keys_dropped_from_span_attributes(self):
        attrs = telemetry.safe_attributes({
            "http.method": "POST",
            "authorization": "Bearer secret-token",
            "request_body": "user prompt text",
            "mcp_arguments": {"q": "find my salary"},
            "provider_url": "https://internal.example/secret?key=1",
            "error": "boom with body",
            "token_count": 42,
            "error_type": "GatewayError",
            "duration_ms": 12.5,
        })
        self.assertEqual(attrs["http.method"], "POST")
        self.assertEqual(attrs["token_count"], 42)
        self.assertEqual(attrs["error_type"], "GatewayError")
        for key in ("authorization", "request_body", "mcp_arguments", "provider_url", "error"):
            self.assertNotIn(key, attrs)

    def test_redact_mapping_masks_sensitive_values_recursively(self):
        out = telemetry.redact_mapping({
            "userId": "u-1",
            "password": "hunter2",
            "nested": {"api_key": "sk-1234", "count": 3},
            "error": "provider said ...",
            "headers": {"Authorization": "Bearer x"},
        })
        self.assertEqual(out["userId"], "u-1")
        self.assertEqual(out["password"], "[REDACTED]")
        self.assertEqual(out["nested"]["api_key"], "[REDACTED]")
        self.assertEqual(out["nested"]["count"], 3)
        self.assertEqual(out["error"], "[REDACTED]")
        self.assertEqual(out["headers"], "[REDACTED]")

    def test_long_values_are_bounded(self):
        out = telemetry.redact_value("note", "x" * 5000)
        self.assertLessEqual(len(out), 512)

    def test_json_formatter_includes_correlation_and_redacts(self):
        import logging

        from utils.logger import JSONFormatter

        formatter = JSONFormatter()
        with telemetry.correlation_context(request_id="req-1", turn_id="turn-9"):
            record = logging.LogRecord(
                "app.test", logging.INFO, __file__, 1, "hello", (), None,
            )
            record.extra_data = {"password": "p@ss", "userId": "u-1", "duration_ms": 3}
            rendered = formatter.format(record)
        payload = json.loads(rendered)
        self.assertEqual(payload["request_id"], "req-1")
        self.assertEqual(payload["turn_id"], "turn-9")
        self.assertEqual(payload["extra"]["password"], "[REDACTED]")
        self.assertEqual(payload["extra"]["userId"], "u-1")


class TestMetricsAndSpans(unittest.TestCase):
    def setUp(self):
        telemetry.reset_metrics_for_tests()

    def tearDown(self):
        telemetry.reset_metrics_for_tests()

    def test_counters_histograms_and_gauges(self):
        telemetry.incr("demo.calls", status="ok", tool="search_documents")
        telemetry.incr("demo.calls", status="ok", tool="search_documents")
        telemetry.observe("demo.duration_ms", 12.0, tool="search_documents")
        telemetry.set_gauge("workers.active", 2)
        telemetry.set_gauge("workers.active", 5)
        self.assertEqual(
            telemetry.counter_value("demo.calls", status="ok", tool="search_documents"), 2.0
        )
        self.assertEqual(
            telemetry.histogram_values("demo.duration_ms", tool="search_documents"), [12.0]
        )
        snapshot = telemetry.metrics_snapshot()
        self.assertEqual(snapshot["gauges"]["workers.active"], 5.0)

    def test_span_records_safe_attributes_and_error_type_only(self):
        exporter = telemetry.install_in_memory_exporter()
        with self.assertRaises(RuntimeError):
            with telemetry.span("demo.fail", {"tool.name": "search", "arguments": {"q": "secret"}}):
                raise RuntimeError("provider body with http://internal and Bearer tok")
        spans = exporter.get_finished_spans()
        self.assertTrue(spans)
        span = spans[-1]
        attrs = dict(span.attributes or {})
        self.assertNotIn("arguments", attrs)
        self.assertIn("duration_ms", attrs)
        self.assertEqual(attrs.get("error.type"), "RuntimeError")
        rendered = json.dumps(attrs, default=str)
        self.assertNotIn("secret", rendered)
        self.assertNotIn("Bearer", rendered)

    def test_record_helpers(self):
        telemetry.record_request(method="POST", route="/chat", status_code=200, duration_ms=5)
        telemetry.record_request(method="POST", route="/chat", status_code=500, duration_ms=9)
        telemetry.record_model_call(task="generation", provider="p1", model="m1",
                                    status="success", duration_ms=11)
        telemetry.record_tool_call(tool="search_documents", status="success", duration_ms=3)
        telemetry.record_cache(result="hit")
        telemetry.record_circuit(provider="p1", state="open")
        self.assertEqual(telemetry.counter_value("http.errors", method="POST", route="/chat", status=500), 1.0)
        self.assertEqual(telemetry.counter_value("cache.lookups", result="hit"), 1.0)
        self.assertEqual(telemetry.metrics_snapshot()["gauges"]["circuit.state.p1"], 1.0)


class TestTelemetryMiddleware(unittest.TestCase):
    def setUp(self):
        telemetry.reset_metrics_for_tests()

    def tearDown(self):
        telemetry.reset_metrics_for_tests()

    def _client(self):
        from fastapi import FastAPI
        from starlette.testclient import TestClient

        from utils.telemetry import TelemetryMiddleware

        app = FastAPI()
        app.add_middleware(TelemetryMiddleware)

        @app.get("/ping")
        def ping():
            return {"ok": True}

        return TestClient(app, raise_server_exceptions=False)

    def test_request_id_generated_and_echoed(self):
        client = self._client()
        response = client.get("/ping")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers.get("x-request-id"))
        supplied = client.get("/ping", headers={"X-Request-ID": "trace-me-1"})
        self.assertEqual(supplied.headers.get("x-request-id"), "trace-me-1")
        self.assertGreaterEqual(
            telemetry.counter_value("http.requests", method="GET", route="/ping", status=200), 2.0
        )


class TestSecretBox(unittest.TestCase):
    def test_envelope_round_trip_and_randomised_ciphertext(self):
        from core.secret_box import decrypt_secret, encrypt_secret, mask_secret

        stored1 = encrypt_secret("sk-live-1234567890")
        stored2 = encrypt_secret("sk-live-1234567890")
        self.assertTrue(stored1.startswith("enc:v2:"))
        self.assertNotIn("sk-live", stored1)
        self.assertNotEqual(stored1, stored2)  # fresh DEK per value
        self.assertEqual(decrypt_secret(stored1), "sk-live-1234567890")
        self.assertEqual(mask_secret(stored1), "••••7890")

    def test_kek_rotation_ring(self):
        from core.secret_box import decrypt_secret, encrypt_secret

        key_v1 = base64.urlsafe_b64encode(b"a" * 32).decode()
        key_v2 = base64.urlsafe_b64encode(b"b" * 32).decode()
        ring = json.dumps({"v1": key_v1, "v2": key_v2})
        with patch.dict(os.environ, {
            "CREDENTIAL_ENCRYPTION_KEYS": ring,
            "CREDENTIAL_ENCRYPTION_ACTIVE_KID": "v1",
        }):
            old_value = encrypt_secret("old-secret")
        with patch.dict(os.environ, {
            "CREDENTIAL_ENCRYPTION_KEYS": ring,
            "CREDENTIAL_ENCRYPTION_ACTIVE_KID": "v2",
        }):
            new_value = encrypt_secret("new-secret")
            self.assertEqual(decrypt_secret(old_value), "old-secret")
            self.assertEqual(decrypt_secret(new_value), "new-secret")
            self.assertIn(":v1:", old_value)
            self.assertIn(":v2:", new_value)

    def test_legacy_fernet_values_still_decrypt(self):
        from core.secret_box import decrypt_secret
        from services.mcp_service import _fernet

        legacy = "enc:v1:" + _fernet().encrypt("legacy-token".encode()).decode()
        self.assertEqual(decrypt_secret(legacy), "legacy-token")

    def test_plaintext_passthrough_and_unknown_kid(self):
        from core.secret_box import decrypt_secret
        from services.mcp_service import _decrypt_header_value

        self.assertEqual(decrypt_secret("plain"), "plain")
        self.assertEqual(_decrypt_header_value("enc:v2:nope:a:b:c:d"), "")

    def test_gateway_dict_masks_key(self):
        from services.ai.gateway.model_config import _gateway_dict
        from services.mcp_service import _encrypt_header_value

        row = SimpleNamespace(
            id=uuid.uuid4(), name="gw", display_name="GW", base_url="https://x",
            is_default=True, active=True,
            api_key_encrypted=_encrypt_header_value("sk-secret-9999"),
        )
        rendered = _gateway_dict(row)
        self.assertTrue(rendered["hasApiKey"])
        self.assertEqual(rendered["apiKeyMasked"], "••••9999")


class TestFeatureFlags(unittest.TestCase):
    _FLAG_ENV_KEYS = [
        "FEATURE_SCOPE_V2", "FEATURE_TURN_CONTEXT_V2", "FEATURE_TOOLS_V2",
        "FEATURE_STRUCTURED_OUTPUTS_V2", "FEATURE_CACHE_V2",
        "FEATURE_BATCHED_EXECUTION_V2",
    ]

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in self._FLAG_ENV_KEYS}
        for suffix in ("_KILL_SWITCH", "_CANARY_PERCENT", "_SHADOW"):
            for key in self._FLAG_ENV_KEYS:
                env_key = key + suffix
                self._saved[env_key] = os.environ.get(env_key)
                os.environ.pop(env_key, None)
        for key in self._FLAG_ENV_KEYS:
            os.environ.pop(key, None)

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_defaults_enabled_in_rollout_order(self):
        from services.feature_flags import ROLLOUT_ORDER, is_enabled, rollout_state

        for name in ROLLOUT_ORDER:
            self.assertTrue(is_enabled(name), name)
        state = rollout_state()
        self.assertEqual(state["order"], list(ROLLOUT_ORDER))
        self.assertTrue(state["flags"]["cache_v2"]["enabled"])

    def test_kill_switch_wins_over_explicit_and_canary(self):
        from services.feature_flags import is_enabled

        with patch.dict(os.environ, {
            "FEATURE_CACHE_V2": "true",
            "FEATURE_CACHE_V2_CANARY_PERCENT": "100",
            "FEATURE_CACHE_V2_KILL_SWITCH": "true",
        }):
            self.assertFalse(is_enabled("cache_v2", tenant_id="tenant-1"))

    def test_canary_bucketing_is_deterministic(self):
        from services.feature_flags import bucket_for, is_enabled

        with patch.dict(os.environ, {"FEATURE_TOOLS_V2_CANARY_PERCENT": "0"}):
            self.assertFalse(is_enabled("tools_v2", tenant_id="tenant-9"))
        with patch.dict(os.environ, {"FEATURE_TOOLS_V2_CANARY_PERCENT": "100"}):
            self.assertTrue(is_enabled("tools_v2", tenant_id="tenant-9"))
        first = bucket_for("tools_v2", "tenant-9")
        self.assertEqual(first, bucket_for("tools_v2", "tenant-9"))
        self.assertGreaterEqual(first, 0)
        self.assertLess(first, 100)

    def test_unknown_flag_fails_closed(self):
        from services.feature_flags import is_enabled

        self.assertFalse(is_enabled("not_a_real_flag"))

    def test_rollout_order_validation_and_rollback_plan(self):
        from services.feature_flags import ROLLOUT_ORDER, rollback_plan, validate_rollout_order

        self.assertEqual(validate_rollout_order(set(ROLLOUT_ORDER)), [])
        violations = validate_rollout_order({"cache_v2"})
        self.assertTrue(violations)
        self.assertEqual(rollback_plan("tools_v2"), list(reversed(ROLLOUT_ORDER[2:])))


class _FakeRedis:
    def __init__(self):
        self.zsets: dict[str, dict[str, float]] = {}
        self.expires: dict[str, int] = {}

    def zremrangebyscore(self, key, _min, max_score):
        bucket = self.zsets.get(key, {})
        expired = [m for m, score in bucket.items() if score <= float(max_score)]
        for member in expired:
            del bucket[member]
        return len(expired)

    def zcard(self, key):
        return len(self.zsets.get(key, {}))

    def zadd(self, key, mapping):
        self.zsets.setdefault(key, {}).update(mapping)
        return len(mapping)

    def zrem(self, key, member):
        bucket = self.zsets.get(key, {})
        if member in bucket:
            del bucket[member]
            return 1
        return 0

    def expire(self, key, seconds):
        self.expires[key] = seconds
        return True


class TestDistributedLeases(unittest.TestCase):
    def test_memory_lease_limit_release_and_ttl_expiry(self):
        from utils.distributed_limits import InMemoryLeaseStore

        store = InMemoryLeaseStore()
        first = store.acquire("k", limit=1, ttl_seconds=0.05)
        self.assertIsNotNone(first)
        self.assertIsNone(store.acquire("k", limit=1, ttl_seconds=5))
        self.assertTrue(store.release(first))
        self.assertFalse(store.release(first))  # double release is a no-op
        second = store.acquire("k", limit=1, ttl_seconds=0.05)
        self.assertIsNotNone(second)
        time.sleep(0.07)
        third = store.acquire("k", limit=1, ttl_seconds=5)
        self.assertIsNotNone(third)  # expired lease no longer blocks
        self.assertEqual(store.cleanup(), 0)
        self.assertEqual(store.active_count("k"), 1)

    def test_redis_store_limit_and_keyed_release(self):
        from utils.distributed_limits import RedisLeaseStore

        store = RedisLeaseStore(_FakeRedis())
        token = store.acquire("streams:user:1", limit=1, ttl_seconds=60)
        self.assertIsNotNone(token)
        self.assertIsNone(store.acquire("streams:user:1", limit=1, ttl_seconds=60))
        self.assertEqual(store.active_count("streams:user:1"), 1)
        self.assertTrue(store.release_keyed("streams:user:1", token))
        self.assertIsNotNone(store.acquire("streams:user:1", limit=1, ttl_seconds=60))

    def test_stream_slots_distributed_path(self):
        from middlewares import stream_concurrency as sc
        from utils.distributed_limits import reset_lease_store_for_tests

        reset_lease_store_for_tests()
        with patch.dict(os.environ, {
            "RATE_LIMIT_MAX_CONCURRENT_STREAMS": "1",
            "DISTRIBUTED_LIMITS_ENABLED": "true",
        }), patch.object(sc, "request_key", return_value="user:u-dist"):
            request = SimpleNamespace(headers={})
            handle = sc.acquire_stream_slot(request)
            self.assertTrue(handle.startswith("lease:"))
            with self.assertRaises(Exception) as ctx:
                sc.acquire_stream_slot(request)
            self.assertEqual(getattr(ctx.exception, "status_code", None), 429)
            sc.release_stream_slot(handle)
            sc.release_stream_slot(handle)  # idempotent
            self.assertTrue(sc.acquire_stream_slot(request))
        reset_lease_store_for_tests()

    def test_local_registry_cleanup_evicts_idle(self):
        from middlewares import stream_concurrency as sc

        sc._semaphores.clear()
        with patch.dict(os.environ, {"RATE_LIMIT_MAX_CONCURRENT_STREAMS": "2"}), \
                patch.object(sc, "request_key", return_value="user:u-clean"):
            request = SimpleNamespace(headers={})
            key = sc.acquire_stream_slot(request)
            sc.release_stream_slot(key)
        removed = sc.cleanup_stream_registry()
        self.assertGreaterEqual(removed, 1)
        self.assertNotIn("user:u-clean", sc._semaphores)


class _FakeMigrationConn:
    def __init__(self):
        self.applied: dict[int, tuple[str, str]] = {}
        self.executed: list[str] = []

    def execute(self, statement, params=None):
        text = str(statement)
        self.executed.append(text)
        outer = self

        class _Result:
            def all(self_inner):
                return [(v, n, c) for v, (n, c) in sorted(outer.applied.items())]

            def first(self_inner):
                if "information_schema" in text or "schema_migration_history" in text:
                    return (1,)
                return None

            def scalar(self_inner):
                return 3

        if "INSERT INTO schema_versions" in text and params:
            self.applied[int(params["v"])] = (params["n"], params["c"])
        if "DELETE FROM schema_versions" in text and params:
            self.applied.pop(int(params["v"]), None)
        return _Result()


class TestVersionedMigrations(unittest.TestCase):
    def test_versions_are_strictly_ordered_and_unique(self):
        from database.db_engine import VERSIONED_MIGRATIONS, latest_version, rollback_plan

        versions = [m.version for m in VERSIONED_MIGRATIONS]
        self.assertEqual(versions, sorted(versions))
        self.assertEqual(len(versions), len(set(versions)))
        self.assertEqual(latest_version(), versions[-1])
        checksums = [m.checksum() for m in VERSIONED_MIGRATIONS]
        self.assertEqual(len(checksums), len(set(checksums)))
        self.assertEqual([m.version for m in rollback_plan(1)], [4, 3, 2])

    def test_run_is_idempotent_and_detects_tampering(self):
        from database.db_engine import pending_migrations, run_versioned_migrations

        conn = _FakeMigrationConn()
        first = run_versioned_migrations(conn)
        self.assertEqual(first, [1, 2, 3, 4])
        self.assertEqual(pending_migrations(conn), [])
        self.assertEqual(run_versioned_migrations(conn), [])
        # Tamper with recorded history: the next run must refuse.
        conn.applied[4] = (conn.applied[4][0], "deadbeef" * 4)
        with self.assertRaises(RuntimeError):
            run_versioned_migrations(conn)

    def test_rollback_walks_reversible_then_refuses_irreversible(self):
        from database.db_engine import run_rollback, run_versioned_migrations

        conn = _FakeMigrationConn()
        run_versioned_migrations(conn)
        rolled = run_rollback(conn, 2)
        self.assertEqual(rolled, [4, 3])
        with self.assertRaises(RuntimeError) as ctx:
            run_rollback(conn, 0)
        self.assertIn("irreversible", str(ctx.exception))

    def test_backup_manifest_and_missing_pg_dump(self):
        from database.db_engine import backup_manifest, create_backup

        manifest = backup_manifest(_FakeMigrationConn())
        self.assertIn("applied_versions", manifest)
        self.assertEqual(manifest["table_counts"]["users"], 3)
        with patch("shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                create_backup("backup.sql")

    def test_pool_policy_defaults_and_env_overrides(self):
        from database.db_engine import pool_size, pool_timeout_seconds, statement_timeout_ms

        with patch.dict(os.environ, {
            "DB_POOL_SIZE": "9", "DB_POOL_TIMEOUT": "7", "DB_STATEMENT_TIMEOUT_MS": "1234",
        }):
            self.assertEqual(pool_size(), 9)
            self.assertEqual(pool_timeout_seconds(), 7)
            self.assertEqual(statement_timeout_ms(), 1234)
        with patch.dict(os.environ, {"DB_POOL_SIZE": "not-a-number"}):
            self.assertEqual(pool_size(), 5)


class TestPublisherFactory(unittest.TestCase):
    def test_dev_fallback_to_noop_when_unconfigured(self):
        from events.factory import create_event_publisher, validate_publisher_config
        from events.strategies import NoopEventPublisher

        with patch.dict(os.environ, {
            "EVENT_PUBLISHER_TYPE": "http", "APP_ENV": "development",
        }, clear=False):
            os.environ.pop("EVENT_WEBHOOK_URL", None)
            os.environ.pop("EVENT_PUBLISHER_STRICT", None)
            self.assertIsInstance(create_event_publisher(), NoopEventPublisher)
            healthy, _detail = validate_publisher_config()
            self.assertFalse(healthy)

    def test_production_fails_closed_when_misconfigured(self):
        from events.factory import create_event_publisher
        from events.publisher import EventPublisherConfigError

        with patch.dict(os.environ, {
            "EVENT_PUBLISHER_TYPE": "http", "APP_ENV": "production",
        }):
            os.environ.pop("EVENT_WEBHOOK_URL", None)
            with self.assertRaises(EventPublisherConfigError):
                create_event_publisher()
        with patch.dict(os.environ, {
            "EVENT_PUBLISHER_TYPE": "carrier-pigeon", "APP_ENV": "production",
        }):
            with self.assertRaises(EventPublisherConfigError):
                create_event_publisher()

    def test_noop_is_healthy_and_http_configured_is_healthy(self):
        from events.factory import publisher_health, validate_publisher_config

        with patch.dict(os.environ, {"EVENT_PUBLISHER_TYPE": "noop"}):
            self.assertTrue(validate_publisher_config()[0])
        with patch.dict(os.environ, {
            "EVENT_PUBLISHER_TYPE": "http",
            "EVENT_WEBHOOK_URL": "https://events.example.com/hook",
        }):
            healthy, detail = validate_publisher_config()
            self.assertTrue(healthy)
            self.assertNotIn("https://", detail)  # health detail carries no URLs/secrets
            self.assertEqual(publisher_health()["publisherType"], "http")


class TestReadinessChecks(unittest.TestCase):
    def test_publisher_and_rollout_checks(self):
        from services.base_service import check_event_publisher, check_rollout_flags

        with patch.dict(os.environ, {"EVENT_PUBLISHER_TYPE": "noop"}):
            healthy, detail = check_event_publisher()
            self.assertTrue(healthy)
            self.assertIn("noop", detail)
        healthy, detail = check_rollout_flags()
        self.assertTrue(healthy, detail)


class TestDbSpansAndAlerts(unittest.TestCase):
    def setUp(self):
        telemetry.reset_metrics_for_tests()

    def tearDown(self):
        telemetry.reset_metrics_for_tests()

    def test_engine_instrumentation_emits_db_span_and_metric(self):
        from sqlalchemy import create_engine, text

        exporter = telemetry.install_in_memory_exporter()
        engine = create_engine("sqlite://")
        telemetry.instrument_engine(engine)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        names = [s.name for s in exporter.get_finished_spans()]
        self.assertIn("db.select", names)
        self.assertEqual(
            telemetry.counter_value("db.queries", operation="SELECT", status="ok"), 1.0
        )

    def test_alert_snapshot_thresholds(self):
        with patch.dict(os.environ, {"ALERT_ERROR_COUNT_THRESHOLD": "3"}):
            telemetry.incr("http.errors", status=500)
            self.assertEqual(telemetry.alert_snapshot(), [])
            telemetry.incr("http.errors", status=500)
            telemetry.incr("http.errors", status=500)
            alerts = telemetry.alert_snapshot()
            self.assertTrue(any(a["name"] == "http.errors.threshold" for a in alerts))
            telemetry.record_circuit(provider="slow-provider", state="open")
            alerts = telemetry.alert_snapshot()
            self.assertTrue(any(a["name"] == "circuit.open" for a in alerts))


if __name__ == "__main__":
    unittest.main()
