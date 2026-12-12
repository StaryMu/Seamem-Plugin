"""Gzip-safe HTTP dispatch for the deep ChatBackend.

No test touches the network: ``urllib.request.urlopen`` is replaced by a fake
context manager whose body may be gzip-compressed, which is what the local
OpenAI-compatible gateway returns regardless of ``Accept-Encoding``.
"""
from __future__ import annotations

import gzip
import http.client
import json
from pathlib import Path
import sys
import unittest
import urllib.request
from unittest import mock

PLUGIN = Path(__file__).resolve().parents[1]
SRC = PLUGIN / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin.deep_backend import (ChatBackend, DeepCallError,  # noqa: E402
                                        DeepSettings)
from seamem_plugin.deep_budget import UsageLedger  # noqa: E402

PAYLOAD = {'choices': [{'message': {'content': '{"gist": "g", "entities": ["e"]}'},
                        'finish_reason': 'stop'}],
           'usage': {'prompt_tokens': 10, 'completion_tokens': 4}}
WIRE_REQUEST = {'messages': [{'role': 'user', 'content': 'hi'}]}


class FakeHTTPResponse:
    """Minimal stand-in for the object returned by ``urlopen``."""

    def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
        self._body = body
        self.headers = dict(headers or {})

    def read(self, *args: object) -> bytes:
        return self._body

    def __enter__(self) -> 'FakeHTTPResponse':
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def _settings() -> DeepSettings:
    return DeepSettings(base_url='https://example.invalid/v1', model='test-model',
                        api_key='test-key')


def _backend(sleep=lambda delay: None) -> ChatBackend:
    return ChatBackend(_settings(), UsageLedger(),
                       wire=lambda semantic, cap: dict(WIRE_REQUEST),
                       max_calls=4, sleep=sleep)


class GzipHTTPTest(unittest.TestCase):
    def _dispatch(self, body: bytes, headers: dict[str, str] | None = None):
        seen = {}

        def fake_urlopen(request, timeout=None):
            seen['request'] = request
            seen['timeout'] = timeout
            return FakeHTTPResponse(body, headers)

        backend = _backend()
        with mock.patch.object(urllib.request, 'urlopen', fake_urlopen):
            result = backend._http(dict(WIRE_REQUEST))
        return result, seen['request']

    def test_plain_json_response_is_parsed(self) -> None:
        result, _ = self._dispatch(json.dumps(PAYLOAD).encode('utf-8'))
        self.assertEqual(result, PAYLOAD)

    def test_gzip_body_with_content_encoding_header_is_decompressed(self) -> None:
        body = gzip.compress(json.dumps(PAYLOAD).encode('utf-8'))
        result, _ = self._dispatch(body, {'Content-Encoding': 'gzip'})
        self.assertEqual(result, PAYLOAD)

    def test_gzip_magic_without_any_header_is_decompressed(self) -> None:
        # The A100 gateway ignored Accept-Encoding and sent gzip with no header.
        body = gzip.compress(json.dumps(PAYLOAD).encode('utf-8'))
        self.assertTrue(body.startswith(b'\x1f\x8b'))
        result, _ = self._dispatch(body)
        self.assertEqual(result, PAYLOAD)

    def test_request_asks_for_identity_encoding_and_sends_json(self) -> None:
        _, request = self._dispatch(json.dumps(PAYLOAD).encode('utf-8'))
        headers = {key.lower(): value for key, value in request.headers.items()}
        self.assertEqual(headers.get('accept-encoding'), 'identity')
        self.assertEqual(request.get_method(), 'POST')
        self.assertEqual(json.loads(request.data.decode('utf-8')), WIRE_REQUEST)

    def test_truncated_http_body_keeps_retry_and_raises_deep_call_error(self) -> None:
        calls = []
        sleeps = []

        class IncompleteResponse(FakeHTTPResponse):
            def read(self, *args: object) -> bytes:
                raise http.client.IncompleteRead(b'{"choi', 400)

        def fake_urlopen(request, timeout=None):
            calls.append(request)
            return IncompleteResponse(b'')

        backend = _backend(sleep=sleeps.append)
        with mock.patch.object(urllib.request, 'urlopen', fake_urlopen):
            with self.assertRaises(DeepCallError):
                backend._http(dict(WIRE_REQUEST))
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleeps, [2.0, 4.0])

    def test_malformed_gzip_keeps_retry_and_raises_deep_call_error(self) -> None:
        calls = []
        sleeps = []
        truncated = gzip.compress(json.dumps(PAYLOAD).encode('utf-8'))[:-4]
        self.assertTrue(truncated.startswith(b'\x1f\x8b'))

        def fake_urlopen(request, timeout=None):
            calls.append(request)
            return FakeHTTPResponse(truncated)

        backend = _backend(sleep=sleeps.append)
        with mock.patch.object(urllib.request, 'urlopen', fake_urlopen):
            with self.assertRaises(DeepCallError):
                backend._http(dict(WIRE_REQUEST))
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleeps, [2.0, 4.0])


if __name__ == '__main__':
    unittest.main()
