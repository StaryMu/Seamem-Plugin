"""Budgeted OpenAI-compatible chat backend for the opt-in deep SeaMem path.

The engine asks :class:`ChatBackend` for JSON objects through
``invoke(operation, semantic)``.  This module turns such a semantic request into
one Chat Completions request, enforces the 40-call question cap and the input
token limit before dispatch, and parses the reply exactly like the upstream
runner: no prompt or key is ever written to disk, and a malformed reply becomes
``invalid_json`` for the engine to reject rather than an invented result.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Mapping

from .deep_budget import (DEFAULT_INPUT_LIMIT, MAX_QUESTION_CALLS, DeepBudgetError, DeepCallError,
                          DeepConfigError, DeepError, DeepSettings, UsageLedger,
                          estimate_request)

logger = logging.getLogger(__name__)

_RETRYABLE = frozenset({408, 409, 425, 429}) | frozenset(range(500, 600))
_RETRY_DELAYS = (2.0, 4.0)

__all__ = ['ChatBackend', 'DEFAULT_INPUT_LIMIT', 'DeepBudgetError', 'DeepCallError',
           'DeepConfigError', 'DeepError', 'DeepSettings', 'MAX_QUESTION_CALLS',
           'UsageLedger', 'estimate_request']

Wire = Callable[[Mapping[str, Any], int], dict[str, Any]]
Sender = Callable[[dict[str, Any]], Mapping[str, Any]]


class ChatBackend:
    """A provider backend that enforces caps and returns parsed JSON objects."""

    default_sender: Sender | None = None
    """Testing hook: when set, replaces HTTP dispatch for every instance."""

    def __init__(self, settings: DeepSettings, ledger: UsageLedger, *,
                 wire: Wire, max_calls: int, input_limit: int | None = None,
                 sender: Sender | None = None,
                 interrupt: Callable[[str], BaseException] | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if max_calls < 0:
            raise DeepConfigError('max_calls must not be negative')
        self.settings = settings
        self.ledger = ledger
        self.wire = wire
        self.max_calls = int(max_calls)
        self.input_limit = settings.input_limit if input_limit is None else int(input_limit)
        self.sender = sender
        self.interrupt = interrupt
        self.sleep = sleep
        self.calls = 0
        self.stages: list[str] = []

    @property
    def remaining(self) -> int:
        return max(0, self.max_calls - self.calls)

    def _capacity(self, message: str) -> None:
        if self.interrupt is not None:
            raise self.interrupt(message)
        raise DeepBudgetError(message)

    def prepare(self, semantic: Mapping[str, Any], cap: int = 65536) -> dict[str, Any]:
        """Build the wire request and apply documented endpoint overrides."""
        request = dict(self.wire(semantic, cap))
        request['model'] = self.settings.model
        for name in self.settings.omit:
            request.pop(name, None)
        for old, new in self.settings.rename.items():
            if old in request:
                request[new] = request.pop(old)
        request.update(self.settings.parameters)
        if 'messages' not in request or not isinstance(request['messages'], list):
            raise DeepConfigError('request shape lost its messages; refusing to dispatch')
        return request

    def invoke(self, operation: str, semantic: Mapping[str, Any]) -> Mapping[str, Any]:
        """Engine entry point: ``fusion_<stage>`` semantic requests."""
        if not isinstance(operation, str) or not operation.startswith('fusion_'):
            raise DeepCallError(f'unexpected deep backend operation: {operation!r}')
        stage = operation[len('fusion_'):]
        request = self.prepare(semantic, 65536)
        return self._execute(f'fusion/{stage}', request, stage)

    def complete_semantic(self, logical: str, semantic: Mapping[str, Any],
                          cap: int = 65536) -> tuple[dict[str, Any], Mapping[str, Any]]:
        """Build and dispatch one description-stage request; return request and reply."""
        request = self.prepare(semantic, cap)
        return request, self._execute(logical, request, str(semantic.get('stage', '')))

    def dispatch_raw(self, logical: str, request: dict[str, Any],
                     stage: str = '') -> str:
        """Dispatch one fully built request and return the assistant text.

        The paper's description binders parse the assistant text themselves, so
        they need the unparsed content; caps and accounting are identical to
        :meth:`_execute`.
        """
        return self._exchange(logical, request, stage)[1]

    def _execute(self, logical: str, request: dict[str, Any],
                 stage: str) -> Mapping[str, Any]:
        return _content(self._exchange(logical, request, stage)[0], logical)

    def _exchange(self, logical: str, request: dict[str, Any],
                  stage: str) -> tuple[Mapping[str, Any], str]:
        if self.calls >= self.max_calls:
            self._capacity(f'depth call ceiling reached ({self.max_calls}) before {logical}')
        estimate = estimate_request(request)
        if estimate > self.input_limit:
            self._capacity(f'input token ceiling reached before {logical}: '
                           f'{estimate} > {self.input_limit}')
        output_cap = request.get('max_completion_tokens') or request.get('max_tokens') or 0
        if not isinstance(output_cap, int) or output_cap <= 0:
            raise DeepConfigError('request has no positive completion cap; refusing to dispatch')
        try:
            reservation = self.ledger.reserve(estimate, output_cap, logical, stage)
        except DeepBudgetError as error:
            self._capacity(str(error))
        self.calls += 1
        self.stages.append(stage)
        response = self._send(request)
        usage = response.get('usage') if isinstance(response, Mapping) else None
        self.ledger.settle(reservation, usage, logical, stage)
        return response, _content_text(response, logical)

    def _send(self, request: dict[str, Any]) -> Mapping[str, Any]:
        sender = self.sender or type(self).default_sender
        if sender is not None:
            return sender(request)
        return self._http(request)

    def _http(self, request: dict[str, Any]) -> Mapping[str, Any]:
        import gzip
        import http.client as http_client
        import urllib.error
        import urllib.request

        endpoint = _endpoint(self.settings.base_url)
        body = json.dumps(request, ensure_ascii=False, allow_nan=False).encode('utf-8')
        headers = {'Content-Type': 'application/json',
                   'Accept-Encoding': 'identity',
                   'Authorization': 'Bearer ' + self.settings.api_key}
        last: Exception | None = None
        for attempt, delay in enumerate((*_RETRY_DELAYS, None)):
            try:
                http = urllib.request.Request(endpoint, data=body, headers=headers, method='POST')
                with urllib.request.urlopen(http, timeout=self.settings.timeout) as response:
                    raw = response.read()
                    if _gzip_encoded(response, raw):
                        raw = gzip.decompress(raw)
                    return json.loads(raw)
            except urllib.error.HTTPError as error:
                raw = error.read()[:300]
                last = DeepCallError(f'HTTP {error.code} from {endpoint}: {raw!r}')
                if error.code not in _RETRYABLE or delay is None:
                    raise last from error
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError,
                    EOFError, http_client.IncompleteRead, json.JSONDecodeError) as error:
                last = DeepCallError(f'provider request failed: {type(error).__name__}: {error}')
                if delay is None:
                    raise last from error
            logger.warning('deep provider retry %d after %s', attempt + 1, last)
            self.sleep(delay or 0.0)
        raise last or DeepCallError('provider request failed without a response')


def _endpoint(base_url: str) -> str:
    base = base_url.rstrip('/')
    if base.endswith('/chat/completions'):
        return base
    return base + '/chat/completions'


_GZIP_MAGIC = b'\x1f\x8b'


def _header(headers: Any, name: str) -> str:
    """Case-insensitive header lookup for HTTPMessage objects and plain mappings."""
    if headers is None:
        return ''
    getter = getattr(headers, 'get', None)
    if callable(getter):
        value = getter(name)
        if value is None:
            value = getter(name.lower())
        if value is not None:
            return str(value)
    try:
        for key, value in headers.items():
            if str(key).lower() == name.lower() and value is not None:
                return str(value)
    except (AttributeError, TypeError):
        pass
    return ''


def _gzip_encoded(response: Any, raw: Any) -> bool:
    """Detect gzip by magic bytes or header; the local gateway may omit the header."""
    if isinstance(raw, (bytes, bytearray)) and bytes(raw[:2]) == _GZIP_MAGIC:
        return True
    return 'gzip' in _header(getattr(response, 'headers', None), 'Content-Encoding').lower()


def _content_text(response: Mapping[str, Any], logical: str) -> str:
    """Return the assistant text; a structured mapping is re-serialized as JSON."""
    choices = response.get('choices') if isinstance(response, Mapping) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise DeepCallError(f'provider returned no choices for {logical}')
    message = choices[0].get('message') or {}
    content = message.get('content') if isinstance(message, Mapping) else None
    if isinstance(content, Mapping):
        return json.dumps(content, ensure_ascii=False, allow_nan=False)
    if isinstance(content, list):
        content = ''.join(str(part.get('text', '')) for part in content
                          if isinstance(part, Mapping))
    if not isinstance(content, str):
        raise DeepCallError(f'provider returned empty content for {logical}')
    return content


def _content(response: Mapping[str, Any], logical: str) -> Mapping[str, Any]:
    """Parse the assistant JSON exactly like the upstream runner."""
    content = _content_text(response, logical)
    try:
        value = json.loads(content)
    except ValueError:
        return {'invalid_json': True, 'raw_text': content[:2000]}
    return value if isinstance(value, dict) else {'invalid_json_type': True}
