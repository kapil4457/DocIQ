"""Gateway single-default invariant tests.

Runtime model resolution expects EXACTLY ONE default gateway. Creation now
demotes other defaults transactionally, and a partial unique index backstops
it at the database level (migration ai_gateway_registry_single_default).

Unit part (DB-free): the create-specific DTO rejects anonymous gateways.
Integration part (RUN_DB_TESTS=1): demote-on-create + the DB constraint.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dto.request.ai_model_config import CreateGatewayRequest  # noqa: E402
from pydantic import ValidationError  # noqa: E402


class TestCreateGatewayRequest(unittest.TestCase):
    def test_name_and_display_name_are_required_for_creation(self):
        """The old shared upsert DTO allowed a create with NO name — which
        surfaced as a 500. Creation is now explicit."""
        with self.assertRaises(ValidationError):
            CreateGatewayRequest()
        with self.assertRaises(ValidationError):
            CreateGatewayRequest(name="only-name")

    def test_valid_create_request(self):
        request = CreateGatewayRequest(name="nebius", displayName="Nebius")
        self.assertTrue(request.isDefault is False)
        self.assertIsNone(request.active)


if os.getenv("RUN_DB_TESTS") == "1":

    import uuid as _uuid

    from sqlalchemy import select, text  # noqa: E402

    from database.db_engine import SessionLocal, init_db  # noqa: E402
    from database.models.ai_model_config import AiGatewayRegistry  # noqa: E402
    from services.ai.gateway import model_config as svc  # noqa: E402

    init_db()

    class TestSingleDefaultGateway(unittest.TestCase):
        def setUp(self):
            self.db = SessionLocal()
            self.actor = _uuid.uuid4()
            self.suffix = _uuid.uuid4().hex[:8]
            self._created: list[str] = []
            # Preserve whatever default the shared test database had so
            # every other suite keeps working.
            self._original_default_id = self.db.execute(
                select(AiGatewayRegistry.id).where(
                    AiGatewayRegistry.is_default == True  # noqa: E712
                )
            ).scalar()

        def tearDown(self):
            self.db.rollback()
            for name in self._created:
                row = self.db.execute(
                    select(AiGatewayRegistry).where(AiGatewayRegistry.name == name)
                ).scalar_one_or_none()
                if row is not None:
                    self.db.delete(row)
            # The deletes must reach the database BEFORE the restore UPDATE:
            # the session does not autoflush, and a still-present default row
            # makes the restore violate the single-default index.
            self.db.flush()
            self.db.execute(text(
                "UPDATE ai_gateway_registry SET is_default = "
                "(id = :orig) WHERE is_default = TRUE OR id = :orig"
            ), {"orig": str(self._original_default_id or _uuid.uuid4())})
            self.db.commit()
            self.db.close()

        def _gw(self, name, is_default=False):
            row = AiGatewayRegistry(
                name=name, display_name=name, is_default=is_default,
                createdBy=self.actor, modifiedBy=self.actor,
            )
            self.db.add(row)
            self.db.commit()
            self._created.append(name)
            return row

        def test_creating_a_default_demotes_previous_defaults(self):
            # The partial unique index means the test itself must clear the
            # existing default before creating one (upsert_gateway's demote
            # path handles this in production; raw row creation cannot).
            self.db.execute(text(
                "UPDATE ai_gateway_registry SET is_default = FALSE "
                "WHERE is_default = TRUE"
            ))
            self.db.commit()

            first = self._gw(f"alpha-{self.suffix}", is_default=True)
            self.assertTrue(first.is_default)

            second = svc.upsert_gateway(
                self.db, actor_id=self.actor,
                name=f"beta-{self.suffix}", display_name="Beta",
                is_default=True,
            )
            self._created.append(f"beta-{self.suffix}")
            self.db.refresh(first)
            self.assertFalse(first.is_default, "old default must be demoted")
            self.assertTrue(second.is_default)

        def test_database_rejects_two_defaults(self):
            """The partial unique index (migration) is the backstop — even
            raw SQL cannot leave two defaults behind. Runs inside a
            transaction that rolls back, so shared database state is
            untouched."""
            self.db.rollback()  # setUp's select autobegan a transaction
            with self.db.begin():
                # Temporarily demote any committed default inside this txn.
                self.db.execute(text(
                    "UPDATE ai_gateway_registry SET is_default = FALSE "
                    "WHERE is_default = TRUE"
                ))
                self.db.execute(text(
                    "INSERT INTO ai_gateway_registry "
                    '("id", name, display_name, "is_default", active, "createdBy", "modifiedBy", "createdAt", "modifiedAt") '
                    "VALUES (:id, :name, :name, TRUE, TRUE, :actor, :actor, now(), now())"
                ), {"id": str(_uuid.uuid4()), "name": f"gamma-{self.suffix}",
                    "actor": str(self.actor)})
                with self.assertRaises(Exception):
                    self.db.execute(text(
                        "INSERT INTO ai_gateway_registry "
                        '("id", name, display_name, "is_default", active, "createdBy", "modifiedBy", "createdAt", "modifiedAt") '
                        "VALUES (:id, :name, :name, TRUE, TRUE, :actor, :actor, now(), now())"
                    ), {"id": str(_uuid.uuid4()), "name": f"epsilon-{self.suffix}",
                        "actor": str(self.actor)})
            # The context manager rolls the failed transaction back.

        def test_exactly_one_default_after_migration(self):
            count = self.db.execute(text(
                "SELECT count(*) FROM ai_gateway_registry WHERE is_default = TRUE"
            )).scalar()
            self.assertLessEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
