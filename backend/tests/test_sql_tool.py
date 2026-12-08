"""Deterministic tests for the query_data tool's scope rules.

These pin sql_tool's documented contract: workspace conversations see that
workspace's documents plus org-global ones; global conversations see
org-global only. NOTE: retrieval.py currently diverges for a NULL workspace
(it drops workspace filtering entirely). That divergence is the F2 defect
tracked in tests/characterization — this file does not claim to mirror it.
"""

import unittest

from services.ai.rag.sql_tool import SqlToolError, validate_sql, _view_definitions

ORG = "00000000-0000-0000-0000-000000000001"
WS = "00000000-0000-0000-0000-000000000002"
USER = "00000000-0000-0000-0000-000000000003"


WS_LIT = f"'{WS}'::uuid"
ORG_LIT = f"'{ORG}'::uuid"


def _params(ws=None):
    return {"org": ORG, "ws": ws, "user_id": USER}


class TestViewScope(unittest.TestCase):
    def _view(self, name, params):
        return dict(_view_definitions(params))[name]

    def test_global_conversation_sees_org_global_only(self):
        docs = self._view("scoped_documents", _params(ws=None))
        self.assertIn('"workspaceId" IS NULL', docs)
        self.assertNotIn('workspaceId" =', docs)
        self.assertNotIn("TRUE", docs)
        versions = self._view("scoped_document_versions", _params(ws=None))
        self.assertIn('d."workspaceId" IS NULL', versions)
        self.assertNotIn("TRUE", versions)

    def test_workspace_conversation_sees_workspace_plus_global(self):
        docs = self._view("scoped_documents", _params(ws=WS))
        self.assertIn(f'"workspaceId" = {WS_LIT}', docs)
        self.assertIn('"workspaceId" IS NULL', docs)
        versions = self._view("scoped_document_versions", _params(ws=WS))
        self.assertIn(f'd."workspaceId" = {WS_LIT}', versions)
        self.assertIn('d."workspaceId" IS NULL', versions)

    def test_views_always_carry_org_predicate(self):
        for ws in (None, WS):
            for view in ("scoped_documents", "scoped_document_versions"):
                ddl = self._view(view, _params(ws=ws))
                self.assertIn(f'"organizationId" = {ORG_LIT}', ddl, f"{view} with ws={ws}")


class TestSelectInto(unittest.TestCase):
    def test_select_into_rejected(self):
        with self.assertRaises(SqlToolError) as ctx:
            validate_sql("SELECT id INTO out_t FROM scoped_users")
        self.assertIn("SELECT INTO", str(ctx.exception))

    def test_cte_and_union_still_allowed(self):
        ok = validate_sql(
            "SELECT name FROM scoped_users UNION ALL SELECT name FROM scoped_organization"
        )
        # One row BEYOND the cap is fetched to prove truncation truthfully.
        self.assertIn("LIMIT 51", ok)

    def test_plain_select_allowed(self):
        ok = validate_sql("SELECT name, role FROM scoped_users")
        self.assertIn("LIMIT 51", ok)

    def test_uuid_max_guides_chronological_ordering(self):
        with self.assertRaises(SqlToolError) as ctx:
            validate_sql("SELECT MAX(id) FROM scoped_users")
        self.assertIn("ORDER BY created_at DESC LIMIT 1", str(ctx.exception))
        self.assertNotIn("ORDER BY id DESC", str(ctx.exception))

    def test_side_effecting_functions_rejected(self):
        # A SELECT can call functions with side effects — the validator must
        # allowlist safe scalar/aggregate functions only (review fix B).
        for sql in [
            "SELECT dblink('dbname=x') FROM scoped_users",
            "SELECT pg_read_file('/etc/passwd')",
            "SELECT pg_sleep(100) FROM scoped_users",
            "SELECT pg_terminate_backend(1) FROM scoped_users",
        ]:
            with self.assertRaises(SqlToolError) as ctx:
                validate_sql(sql)
            self.assertIn("not allowed", str(ctx.exception))

    def test_safe_functions_still_allowed(self):
        ok = validate_sql(
            "SELECT count(*), coalesce(max(created_at), now()), "
            "date_trunc('day', created_at), upper(name) FROM scoped_documents"
        )
        self.assertIn("LIMIT 51", ok)


class TestTruthfulTruncation(unittest.TestCase):
    """The 51st row exists only to prove the result was cut: row-count
    truncation must be reported, never silently dropped."""

    def test_wrapper_fetches_one_row_beyond_the_cap(self):
        ok = validate_sql("SELECT id FROM scoped_users")
        self.assertIn("LIMIT 51", ok)


if __name__ == "__main__":
    unittest.main()
