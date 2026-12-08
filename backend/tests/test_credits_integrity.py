"""AI credit integrity tests.

Unit part (DB-free): migration-structure guards — the legacy cost_cents
source is preserved until verified conversion (the old boot-time drop ran
BEFORE the one-time conversion and lost legacy costs), and the ledger
carries identity-snapshot columns.

Integration part (RUN_DB_TESTS=1, real Postgres):
- legacy cent rows convert exactly (×10 000) and drop only after conversion;
- settlement is serialized against reservations by the allocation lock;
- hard-deleted users keep their historical spend in every aggregate.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.db_engine import ONE_TIME_MIGRATIONS, _apply_column_migrations  # noqa: E402
import services.ai.credits.service as credits  # noqa: E402


class TestMigrationStructureGuards(unittest.TestCase):
    """DB-free: the migration-order repair cannot silently regress."""

    def test_boot_time_column_migrations_never_drop_cost_cents(self):
        source = Path(_apply_column_migrations.__code__.co_filename).read_text(
            encoding="utf-8-sig"
        )
        start = source.index("def _apply_column_migrations")
        end = source.index("ONE_TIME_MIGRATIONS")
        body = source[start:end]
        self.assertNotIn(
            "DROP COLUMN IF EXISTS cost_cents",
            body,
            "cost_cents must only be dropped by the one-time VERIFIED "
            "conversion migration — never by boot-time column migrations "
            "(the drop ran before the conversion and lost legacy "
            "costs)",
        )

    def test_verified_drop_migration_exists_and_converts_first(self):
        by_name = dict(ONE_TIME_MIGRATIONS)
        ddl = by_name.get("ai_credit_usage_cents_to_micros_verified_drop")
        self.assertIsNotNone(ddl, "verified conversion+drop entry must exist")
        # Conversion happens INSIDE the same statement as the drop — atomic.
        self.assertLess(ddl.index("UPDATE ai_credit_usage"), ddl.index("DROP COLUMN"))
        self.assertIn("cost_micros = 0", ddl)

    def test_semantic_cache_invalidated_once(self):
        by_name = dict(ONE_TIME_MIGRATIONS)
        self.assertIn("clear_user_ambiguous_semantic_cache", by_name)
        self.assertEqual(
            by_name["clear_user_ambiguous_semantic_cache"], "DELETE FROM semantic_cache"
        )

    def test_gateway_single_default_migration_declares_unique_index(self):
        by_name = dict(ONE_TIME_MIGRATIONS)
        ddl = by_name.get("ai_gateway_registry_single_default")
        self.assertIsNotNone(ddl)
        self.assertIn("CREATE UNIQUE INDEX", ddl)
        self.assertIn("WHERE is_default = TRUE", ddl)


if os.getenv("RUN_DB_TESTS") == "1":

    import threading
    import uuid as _uuid

    from sqlalchemy import text  # noqa: E402

    from database.db_engine import SessionLocal, engine, init_db  # noqa: E402
    from database.models.ai_credit import AiCreditAllocation  # noqa: E402
    from database.models.organization import Organization  # noqa: E402
    from database.models.user import User  # noqa: E402

    init_db()

    PERIOD = credits.current_period()

    def _mk_org_user(db, *, name="Spendy Member", monthly_cents=1000):
        org = Organization(
            id=_uuid.uuid4(), name=f"org-{_uuid.uuid4().hex[:6]}",
            supportEmail="billing@test.local",
        )
        org.createdBy = org.id
        org.modifiedBy = org.id
        db.add(org)
        db.flush()
        uid = _uuid.uuid4()
        db.add(User(id=uid, name=name, email=f"{uid.hex[:10]}@test.local",
                    password="x", organizationId=org.id, role="participant",
                    createdBy=uid, modifiedBy=uid))
        db.flush()
        db.add(AiCreditAllocation(
            organization_id=org.id, user_id=uid, monthly_credits=monthly_cents,
            createdBy=uid, modifiedBy=uid,
        ))
        db.commit()
        return org, uid

    class TestCreditMigrationIntegration(unittest.TestCase):
        def test_legacy_cents_convert_exactly_and_drop_only_after(self):
            """The migration-order gate: legacy credit upgrade preserves
            exact totals. Transactional DDL lets us stage a legacy column +
            row, run the REAL migration DDL, and roll everything back."""
            ddl = dict(ONE_TIME_MIGRATIONS)["ai_credit_usage_cents_to_micros_verified_drop"]
            org_id, user_id = _uuid.uuid4(), _uuid.uuid4()
            now = "2026-12-08 12:00:00+00"

            conn = engine.connect()
            trans = conn.begin()
            try:
                conn.execute(text(
                    "ALTER TABLE ai_credit_usage ADD COLUMN IF NOT EXISTS cost_cents BIGINT"
                ))
                for cents, micros in ((7, 0), (0, 0), (13, 999)):
                    conn.execute(text(
                        'INSERT INTO ai_credit_usage '
                        '("id", organization_id, user_id, period, task, provider, model, '
                        ' prompt_tokens, completion_tokens, cost_micros, failed, '
                        ' "createdBy", "modifiedBy", "createdAt", "modifiedAt", cost_cents) '
                        "VALUES (:rid, :org, :usr, :period, 'generation', "
                        "'test', 'test-model', 1, 1, :micros, FALSE, :usr, :usr, :now, :now, :cents)"
                    ), {"rid": str(_uuid.uuid4()), "org": str(org_id), "usr": str(user_id),
                        "period": PERIOD, "micros": micros, "cents": cents, "now": now})
                # Run the real one-time migration DDL.
                conn.execute(text(ddl))
                # Exact conversion: cents × 10 000, pre-existing micros kept.
                rows = conn.execute(text(
                    "SELECT cost_micros FROM ai_credit_usage "
                    "WHERE user_id = :usr ORDER BY cost_micros ASC"
                ), {"usr": str(user_id)}).scalars().all()
                self.assertEqual(sorted(rows), [0, 999, 70000])
                # The legacy source column is gone — dropped in the same
                # statement that converted it.
                exists = conn.execute(text(
                    "SELECT 1 FROM information_schema.columns "
                    "WHERE table_name='ai_credit_usage' AND column_name='cost_cents'"
                )).first()
                self.assertIsNone(exists)
            finally:
                trans.rollback()
                conn.close()

    class TestSettlementSerialization(unittest.TestCase):
        def setUp(self):
            self.db = SessionLocal()
            self.org, self.uid = _mk_org_user(self.db)

        def tearDown(self):
            self.db.rollback()
            self.db.close()

        def test_settlement_takes_the_allocation_lock(self):
            """The settlement gate: settlement serializes with reservations — both
            take the same allocation row lock, so the reserved/used split
            can never be read mid-settlement (double-subtract). Proven by
            lock behavior: while another session holds the allocation lock,
            a settlement cannot proceed."""
            from sqlalchemy import select

            holder = SessionLocal()
            blocked = SessionLocal()
            try:
                holder.execute(
                    select(AiCreditAllocation).where(
                        AiCreditAllocation.organization_id == self.org.id,
                        AiCreditAllocation.user_id == self.uid,
                    ).with_for_update()
                )
                # Fail fast instead of queueing behind the lock.
                blocked.execute(text("SET LOCAL lock_timeout = '150ms'"))
                result = credits.record_usage(
                    blocked,
                    organization_id=self.org.id, user_id=self.uid,
                    task="generation", provider="test", model="test-model",
                    prompt_tokens=10, completion_tokens=10,
                )
                # The write is reported failed — NEVER silently settled out
                # from under the lock holder.
                self.assertFalse(result)

                holder.rollback()  # release the lock
                blocked.rollback()
                result = credits.record_usage(
                    blocked,
                    organization_id=self.org.id, user_id=self.uid,
                    task="generation", provider="test", model="test-model",
                    prompt_tokens=10, completion_tokens=10,
                )
                self.assertTrue(result)
            finally:
                blocked.rollback()
                blocked.close()
                holder.rollback()
                holder.close()

        def test_concurrent_reserve_settle_never_double_counts(self):
            """N workers each reserve → settle; the final balance equals the
            serial result exactly (no double-subtracted reservations)."""
            workers = 6
            actual = credits.cost_micros("test", "test-model", 10, 10)
            failures = []

            def _worker():
                db = SessionLocal()
                try:
                    rid = credits.reserve_budget(
                        db, organization_id=self.org.id, user_id=self.uid,
                        estimated_micros=50)
                    if rid is None:
                        failures.append("reserve returned None (allocation exists)")
                        return
                    if not credits.record_usage(
                        db, organization_id=self.org.id, user_id=self.uid,
                        task="generation", provider="test", model="test-model",
                        prompt_tokens=10, completion_tokens=10,
                        reservation_id=rid,
                    ):
                        failures.append("ledger write failed")
                except Exception as exc:  # noqa: BLE001 — collect for the assert
                    failures.append(repr(exc))
                finally:
                    db.close()

            threads = [threading.Thread(target=_worker) for _ in range(workers)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(failures, [])

            remaining = credits.remaining_micros(
                self.db, organization_id=self.org.id, user_id=self.uid)
            expected = 1000 * credits.CENTS_TO_MICROS - workers * actual
            self.assertEqual(remaining, expected)

    class TestDeletedUserSpendPreserved(unittest.TestCase):
        def test_hard_deleted_user_keeps_spend_in_aggregates(self):
            """The deleted-user gate: totals remain unchanged — the
            ledger aggregates with outer joins + identity snapshots."""
            db = SessionLocal()
            try:
                org, uid = _mk_org_user(db, name="Spendy Member")
                self.assertTrue(credits.record_usage(
                    db, organization_id=org.id, user_id=uid,
                    task="generation", provider="test", model="test-model",
                    prompt_tokens=100, completion_tokens=100,
                ))
                before = credits.usage_history(db, organization_id=org.id)
                total_before = sum(u["costMicros"] for u in before)
                self.assertEqual(total_before, credits.cost_micros(
                    "test", "test-model", 100, 100))

                # HARD delete the user (the production behavior).
                user = db.get(User, uid)
                db.delete(user)
                db.commit()

                after = credits.usage_history(db, organization_id=org.id)
                self.assertEqual(len(after), 1, "spend row must survive")
                self.assertEqual(after[0]["costMicros"], total_before)
                self.assertEqual(after[0]["userName"], "Spendy Member",
                                 "identity snapshot preserves the billing name")
                summary = credits.monthly_org_summary(db, organization_id=org.id)
                self.assertEqual(summary["totalCostMicros"], total_before)
            finally:
                db.rollback()
                db.close()


if __name__ == "__main__":
    unittest.main()
