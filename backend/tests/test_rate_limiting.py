"""Rate limiting tests — slowapi-based limits + stream concurrency cap.

No DB, no providers: a minimal FastAPI app mirrors the wiring in main.py
(SlowAPIMiddleware + limiter + exception handler), with the same route-level
decorators the real controllers use.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from starlette.testclient import TestClient

from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from middlewares.rate_limiting import (
    Limiter, auth_limit_string, chat_limit_string, install_rate_limit_middleware,
    rate_limit_exceeded_handler, request_key,
)
from middlewares import stream_concurrency as sc


def _authed(token: str = "x.y.z"):
    return {"Authorization": f"Bearer {token}"}


def _test_app() -> FastAPI:
    limiter = Limiter(key_func=request_key, storage_uri="memory://")
    app = FastAPI()
    app.state.limiter = limiter
    install_rate_limit_middleware(app)
    app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)

    @app.post("/user/login")
    @limiter.limit(lambda: auth_limit_string())
    def login(request: Request):
        return {"ok": True}

    @app.post("/chat/conversations/{cid}/messages")
    @limiter.limit(lambda: chat_limit_string())
    def message(request: Request, cid: str):
        return {"ok": True}

    @app.post("/chat/conversations/{cid}/messages/stream")
    def stream(request: Request, cid: str, slot: str = ""):
        async def gen():
            yield b"chunk"
        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


class TestRequestKey(unittest.TestCase):
    def test_valid_token_keys_by_user(self):
        req = type("R", (), {"headers": {"authorization": "Bearer tok"},
                             "client": None})()
        with patch("middlewares.rate_limiting.decode_token", return_value={"sub": "abc"}):
            self.assertEqual(request_key(req), "user:abc")

    def test_invalid_token_falls_back_to_ip(self):
        req = type("R", (), {"headers": {"authorization": "Bearer bad"},
                             "client": type("C", (), {"host": "1.2.3.4"})()})()
        self.assertEqual(request_key(req), "ip:1.2.3.4")

    def test_no_token_uses_ip(self):
        req = type("R", (), {"headers": {},
                             "client": type("C", (), {"host": "5.6.7.8"})()})()
        self.assertEqual(request_key(req), "ip:5.6.7.8")


class TestRateLimits(unittest.TestCase):
    def setUp(self):
        os.environ["RATE_LIMIT_CHAT_PER_MIN"] = "2"
        os.environ["RATE_LIMIT_AUTH_PER_MIN"] = "1"
        os.environ.pop("RATE_LIMIT_ENABLED", None)
        self.client = TestClient(_test_app())

    def tearDown(self):
        os.environ.pop("RATE_LIMIT_CHAT_PER_MIN", None)
        os.environ.pop("RATE_LIMIT_AUTH_PER_MIN", None)

    def test_auth_limit_per_ip(self):
        r1 = self.client.post("/user/login")
        self.assertEqual(r1.status_code, 200)
        r2 = self.client.post("/user/login")
        self.assertEqual(r2.status_code, 429)
        self.assertIn("Retry-After", r2.headers)

    def test_chat_limit_is_keyed(self):
        # invalid tokens → all requests share the testclient IP key
        self.assertEqual(self.client.post("/chat/conversations/c1/messages", headers=_authed("t1")).status_code, 200)
        self.assertEqual(self.client.post("/chat/conversations/c1/messages", headers=_authed("t1")).status_code, 200)
        self.assertEqual(self.client.post("/chat/conversations/c1/messages", headers=_authed("t1")).status_code, 429)

    def test_valid_token_keyed_per_user(self):
        with patch("middlewares.rate_limiting.decode_token", return_value={"sub": "u1"}):
            self.assertEqual(self.client.post("/chat/conversations/c1/messages", headers=_authed("t")).status_code, 200)
            self.assertEqual(self.client.post("/chat/conversations/c1/messages", headers=_authed("t")).status_code, 200)
            self.assertEqual(self.client.post("/chat/conversations/c1/messages", headers=_authed("t")).status_code, 429)
        with patch("middlewares.rate_limiting.decode_token", return_value={"sub": "u2"}):
            # a different user is unaffected
            self.assertEqual(self.client.post("/chat/conversations/c1/messages", headers=_authed("t")).status_code, 200)

    def test_disabled_setting_disables_route_limits(self):
        os.environ["RATE_LIMIT_ENABLED"] = "false"
        client = TestClient(_test_app())
        try:
            responses = [client.post("/user/login") for _ in range(3)]
            self.assertEqual([res.status_code for res in responses], [200, 200, 200])
        finally:
            os.environ.pop("RATE_LIMIT_ENABLED", None)


class TestStreamConcurrency(unittest.TestCase):
    def setUp(self):
        os.environ["RATE_LIMIT_MAX_CONCURRENT_STREAMS"] = "1"

    def tearDown(self):
        os.environ.pop("RATE_LIMIT_MAX_CONCURRENT_STREAMS", None)
        sc._semaphores.clear()

    def _request(self, sub: str):
        return type("R", (), {"headers": {"authorization": f"Bearer {sub}"}})()

    def test_acquire_release_cycle(self):
        with patch("middlewares.stream_concurrency.request_key", return_value="user:u1"):
            key = sc.acquire_stream_slot(self._request("t"))
            self.assertEqual(key, "user:u1")
            # cap of 1: second acquire fails
            with self.assertRaises(Exception) as ctx:
                sc.acquire_stream_slot(self._request("t"))
            self.assertEqual(getattr(ctx.exception, "status_code", None), 429)
            sc.release_stream_slot(key)
            # released → acquire works again
            key2 = sc.acquire_stream_slot(self._request("t"))
            self.assertTrue(key2)

    def test_zero_limit_disables_cap(self):
        os.environ["RATE_LIMIT_MAX_CONCURRENT_STREAMS"] = "0"
        with patch("middlewares.stream_concurrency.request_key", return_value="user:u1"):
            self.assertEqual(sc.acquire_stream_slot(self._request("t")), "")

    def test_release_idempotent(self):
        with patch("middlewares.stream_concurrency.request_key", return_value="user:u1"):
            key = sc.acquire_stream_slot(self._request("t"))
            sc.release_stream_slot(key)
            sc.release_stream_slot(key)  # must not corrupt the semaphore
            self.assertTrue(sc.acquire_stream_slot(self._request("t")))


if __name__ == "__main__":
    unittest.main()
