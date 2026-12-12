"""Token lifecycle: JWT claims/key rotation, password hashing, refresh
rotation with reuse detection, forced temporary-password change.

DB-free except for refresh sessions, which run against an in-memory
SQLite session (the session table is dialect-neutral by design).
"""

from __future__ import annotations

import os
import sys
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("JWT_SECRET_KEY", "unit-test-secret")

import jwt as pyjwt  # noqa: E402

from core import security  # noqa: E402
from core.exception_handler import ForbiddenError, UnauthorizedError  # noqa: E402
from core.jwt_handler import (  # noqa: E402
    JWT_AUDIENCE,
    JWT_ISSUER,
    create_access_token,
    create_refresh_token,
    decode_token,
    key_ring,
    mint_refresh_token,
    peek_claims,
)
from core.security import hash_password, needs_rehash, verify_password  # noqa: E402


def _legacy_pbkdf2(password: str, iterations: int = 100_000) -> str:
    import base64
    import hashlib
    import secrets as _secrets

    salt = _secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


class TestJwtClaims(unittest.TestCase):
    def test_access_token_carries_issuer_audience_kid_and_version(self):
        token = create_access_token(
            str(uuid.uuid4()), "participant", token_version=3,
            password_change_required=True,
        )
        header = pyjwt.get_unverified_header(token)
        self.assertIn("kid", header)
        payload = decode_token(token)
        self.assertEqual(payload["iss"], JWT_ISSUER)
        self.assertEqual(payload["aud"], JWT_AUDIENCE)
        self.assertEqual(payload["tv"], 3)
        self.assertIs(payload["pwd_required"], True)
        self.assertTrue(payload["jti"])

    def test_refresh_token_family_and_rotation_claims(self):
        token, jti, family = mint_refresh_token(str(uuid.uuid4()))
        payload = decode_token(token, expected_type="refresh")
        self.assertEqual(payload["jti"], jti)
        self.assertEqual(payload["fam"], family)

    def test_wrong_issuer_and_audience_rejected(self):
        secret = key_ring()["v1"]
        now_payload = {"sub": str(uuid.uuid4()), "type": "access", "role": "participant"}
        from datetime import datetime, timedelta, timezone

        now = datetime.now(timezone.utc)
        base = {**now_payload, "iat": now, "exp": now + timedelta(minutes=5)}
        bad_iss = pyjwt.encode({**base, "iss": "someone-else", "aud": JWT_AUDIENCE},
                                 secret, algorithm="HS256", headers={"kid": "v1"})
        with self.assertRaises(ValueError):
            decode_token(bad_iss)
        bad_aud = pyjwt.encode({**base, "iss": JWT_ISSUER, "aud": "other-api"},
                                secret, algorithm="HS256", headers={"kid": "v1"})
        with self.assertRaises(ValueError):
            decode_token(bad_aud)

    def test_expired_token_rejected(self):
        from datetime import datetime, timedelta, timezone

        secret = key_ring()["v1"]
        now = datetime.now(timezone.utc)
        token = pyjwt.encode(
            {"sub": str(uuid.uuid4()), "type": "access", "iss": JWT_ISSUER,
             "aud": JWT_AUDIENCE, "iat": now - timedelta(hours=2),
             "exp": now - timedelta(hours=1)},
            secret, algorithm="HS256", headers={"kid": "v1"},
        )
        with self.assertRaises(ValueError):
            decode_token(token)

    def test_unknown_kid_rejected(self):
        token = create_access_token(str(uuid.uuid4()), "participant")
        header = pyjwt.get_unverified_header(token)
        payload = decode_token(token)
        forged = pyjwt.encode(payload, "attacker-secret", algorithm="HS256",
                               headers={"kid": "nope"})
        with self.assertRaises(ValueError):
            decode_token(forged)
        self.assertIn("kid", header)

    def test_key_rollover_ring_accepts_old_and_new_kids(self):
        old_secret = "rollover-old-secret"
        new_secret = "rollover-new-secret"
        ring = {"v1": key_ring()["v1"], "v2": new_secret}
        env = {
            "JWT_SECRET_KEYS": '{"v1": "%s", "v2": "%s"}' % (ring["v1"], new_secret),
            "JWT_KEY_ID": "v1",
        }
        with patch.dict(os.environ, env):
            old_token = create_access_token(str(uuid.uuid4()), "participant")
        self.assertEqual(pyjwt.get_unverified_header(old_token)["kid"], "v1")
        env["JWT_KEY_ID"] = "v2"
        with patch.dict(os.environ, env):
            self.assertEqual(decode_token(old_token)["type"], "access")
            new_token = create_access_token(str(uuid.uuid4()), "participant")
            self.assertEqual(pyjwt.get_unverified_header(new_token)["kid"], "v2")
            self.assertEqual(decode_token(new_token)["type"], "access")

    def test_legacy_token_grace_window(self):
        from datetime import datetime, timedelta, timezone

        secret = key_ring()["v1"]
        now = datetime.now(timezone.utc)
        legacy = pyjwt.encode(
            {"sub": str(uuid.uuid4()), "type": "access", "role": "participant",
             "iat": now, "exp": now + timedelta(minutes=5)},
            secret, algorithm="HS256",
        )
        with patch.dict(os.environ, {"JWT_ALLOW_LEGACY_TOKENS": "true"}):
            self.assertEqual(decode_token(legacy)["type"], "access")
        with patch.dict(os.environ, {"JWT_ALLOW_LEGACY_TOKENS": "false"}):
            with self.assertRaises(ValueError):
                decode_token(legacy)

    def test_type_mismatch_rejected(self):
        token = create_refresh_token(str(uuid.uuid4()))
        with self.assertRaises(ValueError):
            decode_token(token, expected_type="access")


class TestPasswordHashing(unittest.TestCase):
    def test_new_hash_verifies_and_rejects_wrong_password(self):
        stored = hash_password("correct horse battery staple")
        self.assertTrue(verify_password("correct horse battery staple", stored))
        self.assertFalse(verify_password("wrong", stored))
        if security.argon2id_available():
            self.assertTrue(stored.startswith("$argon2id$"))
        else:
            self.assertTrue(stored.startswith("pbkdf2_sha256$600000$"))

    def test_legacy_pbkdf2_still_verifies_and_needs_rehash(self):
        stored = _legacy_pbkdf2("hunter2-hunter2")
        self.assertTrue(verify_password("hunter2-hunter2", stored))
        self.assertFalse(verify_password("nope", stored))
        self.assertTrue(needs_rehash(stored))

    def test_new_hash_does_not_need_rehash(self):
        self.assertFalse(needs_rehash(hash_password("a-long-enough-password")))

    def test_garbage_hash_never_verifies(self):
        self.assertFalse(verify_password("x", "not-a-hash"))
        self.assertFalse(verify_password("x", ""))
        self.assertTrue(needs_rehash("garbage"))


class _SqliteSessionDb:
    """Minimal session facade over a real SQLAlchemy SQLite session for the
    refresh-session table only."""

    def __init__(self):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        from database.models.refresh_session import RefreshSession

        self.engine = create_engine("sqlite://")
        RefreshSession.__table__.create(self.engine)
        self._maker = sessionmaker(bind=self.engine)
        self.session = self._maker()

    # The service layer uses the query/add/commit surface of a Session.
    def query(self, *args, **kwargs):
        return self.session.query(*args, **kwargs)

    def add(self, obj):
        return self.session.add(obj)

    def commit(self):
        return self.session.commit()

    def rollback(self):
        return self.session.rollback()

    def close(self):
        self.session.close()
        self.engine.dispose()


def _user(**overrides):
    user = SimpleNamespace(
        id=uuid.uuid4(), name="Test User", email="t@example.com",
        organizationId=uuid.uuid4(), role=SimpleNamespace(value="participant"),
        password=hash_password("initial-password-1"),
        password_must_change=False, token_version=0,
    )
    for key, value in overrides.items():
        setattr(user, key, value)
    return user


class TestRefreshSessions(unittest.TestCase):
    def setUp(self):
        from services.refresh_sessions import create_refresh_session

        self.db = _SqliteSessionDb()
        self.user = _user()
        self.create = create_refresh_session

    def tearDown(self):
        self.db.close()

    def test_rotation_spends_old_token_and_keeps_family(self):
        from services.refresh_sessions import rotate_refresh_session

        token1, session1 = self.create(self.db, self.user)
        token2, session2 = rotate_refresh_session(self.db, self.user, token1)
        self.assertNotEqual(token1, token2)
        self.assertEqual(session1.token_family, session2.token_family)
        self.assertEqual(session1.status, "rotated")
        self.assertEqual(session2.status, "active")
        self.assertEqual(session2.parent_jti_hash, session1.jti_hash)
        # Stored value is a hash, never the jti itself.
        self.assertEqual(len(session1.jti_hash), 64)
        self.assertNotIn(peek_claims(token1)["jti"], session1.jti_hash)

    def test_reuse_of_rotated_token_revokes_family_and_bumps_version(self):
        from services.refresh_sessions import rotate_refresh_session

        token1, _ = self.create(self.db, self.user)
        token2, _ = rotate_refresh_session(self.db, self.user, token1)
        with self.assertRaises(UnauthorizedError):
            rotate_refresh_session(self.db, self.user, token1)
        self.assertEqual(self.user.token_version, 1)
        # Even the legitimate successor is dead now.
        with self.assertRaises(UnauthorizedError):
            rotate_refresh_session(self.db, self.user, token2)

    def test_revoke_all_blocks_rotation(self):
        from services.refresh_sessions import revoke_all_for_user, rotate_refresh_session

        token, _ = self.create(self.db, self.user)
        self.assertEqual(revoke_all_for_user(self.db, self.user.id), 1)
        with self.assertRaises(UnauthorizedError):
            rotate_refresh_session(self.db, self.user, token)

    def test_logout_revokes_presented_family(self):
        from services.refresh_sessions import revoke_presented_token, rotate_refresh_session

        token, _ = self.create(self.db, self.user)
        self.assertTrue(revoke_presented_token(self.db, token))
        with self.assertRaises(UnauthorizedError):
            rotate_refresh_session(self.db, self.user, token)

    def test_unknown_family_token_rejected(self):
        from services.refresh_sessions import rotate_refresh_session

        foreign, _, _ = mint_refresh_token(str(self.user.id))
        with self.assertRaises(UnauthorizedError):
            rotate_refresh_session(self.db, self.user, foreign)

    def test_expired_session_rejected(self):
        from datetime import timedelta

        from services.refresh_sessions import rotate_refresh_session

        token, session = self.create(self.db, self.user)
        session.expires_at = session.expires_at - timedelta(days=30)
        self.db.commit()
        with self.assertRaises(UnauthorizedError):
            rotate_refresh_session(self.db, self.user, token)


class _StubDb:
    """Handler-level stub: user lookups only, no session persistence."""

    def __init__(self, user):
        self._user = user
        self.commits = 0
        self.rollbacks = 0

    def scalar(self, _stmt):
        return self._user

    def get(self, _model, _id):
        return self._user

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def refresh(self, _obj):
        pass


class TestUserServiceFlows(unittest.TestCase):
    def test_login_payload_flags_forced_change_and_upgrades_legacy_hash(self):
        from dto.request.login_user import LoginUserRequest
        from services.user_service import login_handler

        user = _user(password=_legacy_pbkdf2("initial-password-1"),
                     password_must_change=True)
        db = _StubDb(user)
        payload = login_handler(
            db, LoginUserRequest(email="t@example.com", password="initial-password-1")
        )
        self.assertIs(payload["passwordChangeRequired"], True)
        claims = decode_token(payload["accessToken"])
        self.assertIs(claims["pwd_required"], True)
        # Legacy hash was transparently upgraded.
        self.assertTrue(needs_rehash(user.password) is False
                        or user.password.startswith("$argon2id$")
                        or "$600000$" in user.password)
        self.assertTrue(verify_password("initial-password-1", user.password))

    def test_change_password_clears_flag_bumps_version_and_rejects_reuse(self):
        from dto.request.change_password import ChangePasswordRequest
        from services.user_service import change_password_handler

        user = _user(password_must_change=True)
        db = _StubDb(user)
        payload = change_password_handler(
            db, user,
            ChangePasswordRequest(currentPassword="initial-password-1",
                                  newPassword="brand-new-password-2"),
        )
        self.assertIs(payload["passwordChangeRequired"], False)
        self.assertFalse(user.password_must_change)
        self.assertEqual(user.token_version, 1)
        self.assertTrue(verify_password("brand-new-password-2", user.password))
        self.assertEqual(decode_token(payload["accessToken"])["tv"], 1)

        with self.assertRaises(UnauthorizedError):
            change_password_handler(
                db, user,
                ChangePasswordRequest(currentPassword="initial-password-1",
                                      newPassword="another-password-3"),
            )
        with self.assertRaises(Exception):
            change_password_handler(
                db, user,
                ChangePasswordRequest(currentPassword="brand-new-password-2",
                                      newPassword="brand-new-password-2"),
            )

    def test_reset_credentials_forces_change_and_bumps_version(self):
        from services.user_service import reset_organization_user_credentials_handler

        user = _user()
        db = _StubDb(user)
        result = reset_organization_user_credentials_handler(
            db, user.organizationId, user.id, SimpleNamespace(id=uuid.uuid4())
        )
        self.assertTrue(user.password_must_change)
        self.assertEqual(user.token_version, 1)
        self.assertTrue(verify_password(result["temporaryPassword"], user.password))
        self.assertNotIn("temporaryPassword", str(result.get("accessToken", "")))

    def test_role_change_bumps_token_version(self):
        from database.models.user import UserRole
        from dto.request.update_user_role import UpdateUserRoleRequest
        from services.user_service import update_organization_user_role_handler

        user = _user(role=UserRole.PARTICIPANT)
        db = _StubDb(user)
        update_organization_user_role_handler(
            db, user.organizationId, user.id,
            UpdateUserRoleRequest(role=UserRole.ORG_ADMIN),
            SimpleNamespace(id=uuid.uuid4()),
        )
        self.assertEqual(user.token_version, 1)
        self.assertEqual(user.role, UserRole.ORG_ADMIN)


class TestCurrentUserGuards(unittest.TestCase):
    def _call(self, user, *, path="/chat/conversations", token_version=0):
        from core.auth_dependencies import get_current_user

        token = create_access_token(
            str(user.id), "participant", token_version=token_version,
            password_change_required=bool(getattr(user, "password_must_change", False)),
        )
        credentials = SimpleNamespace(credentials=token)
        request = SimpleNamespace(url=SimpleNamespace(path=path))

        class _Db:
            def get(self, _model, _id):
                return user

        return get_current_user(credentials, _Db(), request)

    def test_forced_change_blocks_other_routes_but_allows_change_password(self):
        user = _user(password_must_change=True)
        with self.assertRaises(ForbiddenError):
            self._call(user, path="/chat/conversations/x/messages")
        self.assertIs(self._call(user, path="/user/change-password"), user)

    def test_stale_token_version_rejected(self):
        user = _user(token_version=2)
        with self.assertRaises(UnauthorizedError):
            self._call(user, token_version=1)
        self.assertIs(self._call(user, token_version=2), user)


if __name__ == "__main__":
    unittest.main()
