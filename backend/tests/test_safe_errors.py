"""Safe error response tests.

DB-free: the global exception handler never echoes request bodies or raw
internal/ provider detail, and the chat controllers' non-stream mapping
matches the SSE safe-error contract.
"""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.chat_controller import _raise_mapped  # noqa: E402
from core.exception_handler import (  # noqa: E402
    AppError,
    ForbiddenError,
    NotFoundError,
    global_exception_handler,
)
from services.ai.gateways.base import GatewayError  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from starlette.requests import Request  # noqa: E402


class PaymentRequiredError(AppError):
    status_code = 402


async def _handler_response(exc, body=b'{"refresh_token": "super-secret-token"}'):
    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    request = Request(
        {"type": "http", "method": "POST", "headers": [], "path": "/",
         "query_string": b"", "scheme": "http"},
        receive=receive,
    )
    response = await global_exception_handler(request, exc)
    return response.status_code, json.loads(response.body.decode())


class TestGlobalExceptionHandler(unittest.TestCase):
    def test_internal_error_hides_provider_detail_and_request_body(self):
        status, payload = asyncio.run(
            _handler_response(RuntimeError("provider 401: key sk-live-abc123"))
        )
        self.assertEqual(status, 500)
        body_text = str(payload)
        self.assertNotIn("request_body", payload)
        self.assertNotIn("super-secret-token", body_text)
        self.assertNotIn("sk-live-abc123", body_text)
        self.assertTrue(payload.get("request_id"), "correlation id must be present")

    def test_app_error_below_500_keeps_actionable_detail(self):
        status, payload = asyncio.run(
            _handler_response(NotFoundError("Conversation not found"))
        )
        self.assertEqual(status, 404)
        self.assertEqual(payload["detail"], "Conversation not found")

    def test_app_error_at_500_hides_detail(self):
        status, payload = asyncio.run(_handler_response(AppError("db url leaked")))
        self.assertEqual(status, 500)
        self.assertNotIn("db url", payload["detail"])

    def test_validation_error_shape_is_unchanged(self):
        from fastapi.exceptions import RequestValidationError

        exc = RequestValidationError(
            [{"loc": ["body", "query"], "msg": "field required", "type": "missing"}]
        )
        status, payload = asyncio.run(_handler_response(exc))
        self.assertEqual(status, 422)
        self.assertEqual(payload["error"], "ValidationError")
        self.assertIn("detail", payload)
        self.assertNotIn("request_body", payload)


class TestChatErrorMapping(unittest.TestCase):
    """Non-stream endpoints must match the SSE safe-error family."""

    def test_gateway_error_maps_to_safe_503(self):
        private = "All candidates failed: nebius/model HTTP 401 key sk-live-xyz"
        with self.assertRaises(HTTPException) as raised:
            _raise_mapped(GatewayError(private))
        self.assertEqual(raised.exception.status_code, 503)
        self.assertNotIn("sk-live-xyz", str(raised.exception.detail))
        self.assertNotIn("nebius", str(raised.exception.detail))

    def test_unexpected_error_maps_to_generic_500(self):
        with self.assertRaises(HTTPException) as raised:
            _raise_mapped(RuntimeError("psql://user:pw@host/db failed"))
        self.assertEqual(raised.exception.status_code, 500)
        self.assertNotIn("psql://", str(raised.exception.detail))
        self.assertNotIn("pw@host", str(raised.exception.detail))

    def test_app_errors_keep_status_and_detail(self):
        for exc, code in (
            (NotFoundError("Conversation not found"), 404),
            (ForbiddenError("You do not have access to this workspace"), 403),
            (PaymentRequiredError("AI credits exhausted"), 402),
        ):
            with self.assertRaises(HTTPException) as raised:
                _raise_mapped(exc)
            self.assertEqual(raised.exception.status_code, code)
            self.assertEqual(raised.exception.detail, exc.detail)

    def test_http_exception_passes_through_untouched(self):
        original = HTTPException(status_code=418, detail="teapot")
        with self.assertRaises(HTTPException) as raised:
            _raise_mapped(original)
        self.assertEqual(raised.exception.status_code, 418)
        self.assertEqual(raised.exception.detail, "teapot")


if __name__ == "__main__":
    unittest.main()
