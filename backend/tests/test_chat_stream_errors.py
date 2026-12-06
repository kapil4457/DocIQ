"""User-facing errors from the streaming chat endpoint must be sanitized."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.chat_controller import _stream_error_payload
from core.exception_handler import AppError
from services.ai.gateways.base import GatewayError


class PaymentRequiredError(AppError):
    status_code = 402


class TestChatStreamErrors(unittest.TestCase):
    def test_gateway_details_are_not_sent_to_the_client(self):
        private_detail = (
            "All model candidates failed: orca/model: HTTP 429 "
            '{"message":"free_rate_limited"} | nebius/model: HTTP 402'
        )

        payload = _stream_error_payload(GatewayError(private_detail))

        self.assertEqual(payload["code"], "generation_unavailable")
        self.assertNotIn(private_detail, payload["detail"])
        self.assertNotIn("orca", payload["detail"])
        self.assertNotIn("nebius", payload["detail"])

    def test_expected_application_error_keeps_safe_detail_and_status(self):
        payload = _stream_error_payload(PaymentRequiredError("AI credits exhausted"))

        self.assertEqual(payload["status_code"], 402)
        self.assertEqual(payload["detail"], "AI credits exhausted")

    def test_internal_application_error_hides_detail(self):
        payload = _stream_error_payload(AppError("database password leaked"))

        self.assertEqual(payload["status_code"], 500)
        self.assertNotIn("database password", payload["detail"])


if __name__ == "__main__":
    unittest.main()
