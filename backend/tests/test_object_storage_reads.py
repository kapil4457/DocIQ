"""Object-storage bounded reads — DB-free unit tests.

`get_object_bytes` must:
  * read the body in bounded chunks and close it on every path;
  * refuse objects larger than the configured byte cap with a real error
    (an oversized object is NOT "not found");
  * keep returning None ONLY for a missing key.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("JWT_SECRET_KEY", "unit-test-secret")

from botocore.exceptions import ClientError  # noqa: E402

import utils.object_storage as object_storage  # noqa: E402
from utils.object_storage import get_object_bytes  # noqa: E402
from core.exception_handler import ObjectStorageError  # noqa: E402


class _FakeBody:
    """S3-style streaming body: yields scripted chunks, records close()."""

    def __init__(self, chunks, fail_read_with=None):
        self._chunks = list(chunks)
        self._fail = fail_read_with
        self.closed = False

    def read(self, chunk_size=None):
        if self.closed:
            raise AssertionError("read after close")
        if self._fail is not None:
            failure, self._fail = self._fail, None
            raise failure
        if not self._chunks:
            return b""
        return self._chunks.pop(0)

    def close(self):
        self.closed = True


def _client_response(body):
    # Production reads the S3 response as a mapping (response.get("Body")).
    return {"Body": body}


class TestGetObjectBytes(unittest.TestCase):
    def _run(self, body, **kwargs):
        with patch.object(
            object_storage, "_client", lambda: SimpleNamespace(
                get_object=lambda Bucket, Key: _client_response(body)
            )
        ):
            return get_object_bytes("derived/x/canonical.json", **kwargs)

    def test_small_object_reads_fully_and_closes_the_body(self):
        body = _FakeBody([b'{"a":', b" 1}"])
        data = self._run(body)
        self.assertEqual(data, b'{"a": 1}')
        self.assertTrue(body.closed)

    def test_oversized_object_raises_and_is_not_reported_missing(self):
        big = b"x" * (256 * 1024)
        body = _FakeBody([big, big, big, big])  # 1 MiB total
        with self.assertRaises(ObjectStorageError) as raised:
            self._run(body, max_bytes=512 * 1024)
        self.assertIn("too large", str(raised.exception))
        # The body is closed even on the cap failure.
        self.assertTrue(body.closed)

    def test_default_cap_matches_the_module_constant(self):
        body = _FakeBody([b"x" * (object_storage.MAX_OBJECT_BYTES + 1)])
        with self.assertRaises(ObjectStorageError):
            self._run(body)

    def test_missing_key_still_returns_none(self):
        def raise_missing(Bucket, Key):
            raise ClientError(
                {"Error": {"Code": "NoSuchKey", "Message": "not found"}}, "GetObject"
            )

        with patch.object(
            object_storage, "_client", lambda: SimpleNamespace(get_object=raise_missing)
        ):
            self.assertIsNone(get_object_bytes("derived/missing.json"))

    def test_storage_failure_raises_a_real_error_not_none(self):
        def raise_unavailable(Bucket, Key):
            raise ClientError(
                {"Error": {"Code": "ServiceUnavailable", "Message": "s3 down"}},
                "GetObject",
            )

        with patch.object(
            object_storage, "_client",
            lambda: SimpleNamespace(get_object=raise_unavailable),
        ):
            with self.assertRaises(ObjectStorageError):
                get_object_bytes("derived/x.json")

    def test_body_read_failure_closes_the_body(self):
        body = _FakeBody([], fail_read_with=RuntimeError("connection reset"))
        with self.assertRaises(RuntimeError):
            self._run(body)
        self.assertTrue(body.closed)


if __name__ == "__main__":
    unittest.main()
