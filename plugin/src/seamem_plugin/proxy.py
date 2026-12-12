"""Local OpenAI-compatible proxy that injects SeaMem evidence.

The DeepSeek harness points ``base_url`` at ``http://127.0.0.1:8765/v1``;
each chat completion is forwarded upstream with one data-only
``<seamem-memory>`` block appended to the last user message.  Streaming
responses pass through byte-for-byte; an ingest-enabled proxy also collects
the SSE deltas into one redacted turn without changing those bytes.
``X-Seamem-Bypass: 1`` forwards a request untouched, a disabled project config
keeps the proxy inert, and ``--state`` is the no-config opt-in.  Only
``127.0.0.1`` is bound; ``Authorization`` headers and bodies are never logged.
"""
from __future__ import annotations

from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from . import config, deepseek
from . import format as renderer
from . import recall as recall_module
from . import shards
from .store import Store

logger = logging.getLogger(__name__)

SERVICE = 'seamem-proxy'
DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8765
DEFAULT_TIMEOUT = 120.0
DEFAULT_BUDGET = 6000
CHAT_SUFFIX = '/chat/completions'
CHAT_PATHS = frozenset({'/v1' + CHAT_SUFFIX, CHAT_SUFFIX})
HEALTH_PATH = '/health'
BYPASS_HEADER = 'X-Seamem-Bypass'
BYPASS_VALUES = frozenset({'1', 'true', 'yes'})
MAX_BODY_BYTES = 64 * 1024 * 1024
_TEXT_KEYS = frozenset({'content', 'text', 'delta', 'message', 'choices'})
_DROP_REQUEST = frozenset({'host', 'content-length', 'connection', 'transfer-encoding',
                           'accept-encoding', 'keep-alive', 'proxy-connection',
                           'upgrade', 'te', 'expect'})
_DROP_RESPONSE = frozenset({'content-length', 'transfer-encoding', 'connection',
                            'keep-alive', 'server', 'date'})

def normalize_upstream(upstream: str) -> str:
    """Complete a base upstream to ``.../chat/completions`` or reject it."""
    parsed = urllib.parse.urlsplit(str(upstream or '').strip())
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise ValueError(f'upstream must be an http(s) URL: {upstream!r}')
    path = parsed.path.rstrip('/')
    if not path:
        path = '/v1' + CHAT_SUFFIX
    elif path.endswith('/v1'):
        path += CHAT_SUFFIX
    elif not path.endswith(CHAT_SUFFIX):
        raise ValueError(f'upstream path must be bare, end in /v1, or be a full '
                         f'{CHAT_SUFFIX}: {upstream!r}')
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))

def _env_flag(name: str) -> bool:
    return (os.environ.get(name) or '').strip().lower() in ('1', 'true', 'yes', 'on')

def _chunk_text(chunk: Any) -> str:
    """Assistant text in one decoded SSE chunk; ids, roles and errors are ignored."""
    if isinstance(chunk, str):
        return chunk
    if isinstance(chunk, Mapping):
        return ''.join(_chunk_text(chunk[key]) for key in chunk if key in _TEXT_KEYS)
    if isinstance(chunk, list):
        return ''.join(_chunk_text(item) for item in chunk)
    return ''

def _sse_text(line: bytes) -> str:
    """Text in one SSE line; ``''`` for events, comments and ``[DONE]``."""
    try:
        payload = line.decode('utf-8').strip()
    except UnicodeDecodeError:
        return ''
    data = payload[5:].strip() if payload.startswith('data:') else ''
    if not data or data == '[DONE]':
        return ''
    try:
        return _chunk_text(json.loads(data))
    except (ValueError, RecursionError):
        return ''

class ProxyServer(ThreadingHTTPServer):
    """Threading server carrying the proxy configuration."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], upstream: str, *,
                 state: str | Path | None = None, inject_enabled: bool = True,
                 ingest: bool = False, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.upstream = normalize_upstream(upstream)
        self.state = Path(state).expanduser() if state is not None else None
        self.inject_enabled = bool(inject_enabled)
        self.ingest = bool(ingest) or _env_flag('SEAMEM_PROXY_INGEST')
        self.upstream_timeout = float(timeout)
        super().__init__(address, ProxyHandler)

class ProxyHandler(BaseHTTPRequestHandler):
    """One OpenAI-compatible chat-completions hop."""

    protocol_version = 'HTTP/1.0'
    server: ProxyServer
    timeout = 30.0

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug('proxy transport: %s', fmt % args)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        started = time.perf_counter()
        if self.path.split('?', 1)[0] == HEALTH_PATH:
            payload = {'ok': True, 'service': SERVICE, 'upstream': self.server.upstream}
            self._log('GET', self.path, 200, self._send_json(200, payload), started)
            return
        self._log('GET', self.path, 404, self._send_json(404, {'error': 'not found'}), started)

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        started = time.perf_counter()
        if self.path.split('?', 1)[0] not in CHAT_PATHS:
            self._log('POST', self.path, 404,
                      self._send_json(404, {'error': 'not found'}), started)
            return
        try:
            self._proxy_chat(started)
        except Exception:  # noqa: BLE001 - one bad hop must not kill the proxy
            logger.exception('proxy request failed')
            try:
                self._send_json(500, {'error': 'internal proxy error'})
            except OSError:
                pass

    def _proxy_chat(self, started: float) -> None:
        raw = self._read_body()
        if raw is None:
            self._log('POST', self.path, 400, 0, started)
            return
        try:
            body = json.loads(raw) if raw else None
        except ValueError:  # includes UnicodeDecodeError
            body = None
        body = body if isinstance(body, dict) else None
        stream = self._wants_stream(body)
        payload, injected = self._prepare(raw, body)
        try:
            response = self._open_upstream(payload)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            logger.warning('upstream unreachable: %s', error)
            size = self._send_json(502, {'error': 'upstream unavailable'})
            self._log('POST', self.path, 502, size, started)
            return
        with response:
            status = int(getattr(response, 'status', None) or getattr(response, 'code', 502))
            if stream:
                written = self._stream_response(response, status, body)
            else:
                data = response.read()
                written = len(data)
                if self.server.ingest and status < 400 and body is not None:
                    self._ingest_json(body, data)
                self._send_bytes(status, data, response.headers)
        self._log('POST', self.path, status, written, started, injected=injected)

    def _read_body(self) -> bytes | None:
        length = self.headers.get('Content-Length')
        if length is None:
            return self._reject(411, 'content-length required')
        try:
            size = int(length)
        except ValueError:
            return self._reject(400, 'invalid content-length')
        if size < 0 or size > MAX_BODY_BYTES:
            return self._reject(413, 'request body too large')
        data = self.rfile.read(size) if size else b''
        return data if len(data) == size else self._reject(400, 'incomplete request body')

    def _reject(self, status: int, message: str) -> None:
        self._send_json(status, {'error': message})

    def _wants_stream(self, body: Mapping[str, Any] | None) -> bool:
        if isinstance(body, Mapping) and body.get('stream') is True:
            return True
        return 'text/event-stream' in (self.headers.get('Accept') or '').lower()

    def _prepare(self, raw: bytes, body: Mapping[str, Any] | None) -> tuple[bytes, bool]:
        """Return ``(payload, injected)``; ``raw`` when nothing is injected."""
        bypass = (self.headers.get(BYPASS_HEADER) or '').strip().lower() in BYPASS_VALUES
        if not self.server.inject_enabled or bypass or not isinstance(body, dict):
            return raw, False
        messages = body.get('messages')
        if not isinstance(messages, list) or not messages:
            return raw, False
        query = deepseek.last_user_text(messages).strip()
        if not query:
            return raw, False
        block = self._memory_block(query)
        if not block:
            return raw, False
        cfg = self._config()
        budget = cfg.budget_prompt if cfg is not None else DEFAULT_BUDGET
        try:
            injected_messages = deepseek.inject(messages, block, budget_chars=budget)
        except (TypeError, ValueError) as error:
            logger.warning('injection skipped: %s', error)
            return raw, False
        if injected_messages == messages:
            return raw, False
        try:
            payload = json.dumps({**body, 'messages': injected_messages},
                                 ensure_ascii=False).encode('utf-8')
        except (TypeError, ValueError) as error:
            logger.warning('injection serialisation skipped: %s', error)
            return raw, False
        return payload, True

    def _memory_block(self, query: str) -> str:
        """Recall for injection; only an enabled ``fast`` project may inject."""
        try:
            cfg = self._config()
            if cfg is not None and (not getattr(cfg, 'enabled', False)
                                    or getattr(cfg, 'mode', 'fast') != 'fast'):
                return ''
            state = self.server.state or (Path(cfg.state_dir) if cfg is not None else None)
            loaded = shards.load_shards(state) if state is not None else []
            if not loaded:
                return ''
            budget = cfg.budget_prompt if cfg is not None else DEFAULT_BUDGET
            packet = recall_module.recall(loaded, query, budget_chars=budget)
            return renderer.render(packet) or ''
        except Exception as error:  # noqa: BLE001 - recall is best effort
            logger.warning('recall unavailable: %s', error)
            return ''

    def _config(self) -> config.Config | None:
        finder = getattr(config, 'find', None)
        override = os.environ.get('SEAMEM_PROJECT')
        root = Path(override).expanduser() if override else Path.cwd()
        try:
            return finder(root) if callable(finder) else None
        except (OSError, ValueError, TypeError) as error:
            logger.warning('config lookup failed: %s', error)
            return None

    def _open_upstream(self, payload: bytes) -> Any:
        headers = {key: value for key, value in self.headers.items()
                   if key.lower() not in _DROP_REQUEST}
        headers.setdefault('Content-Type', 'application/json')
        request = urllib.request.Request(self.server.upstream, data=payload,
                                         headers=headers, method='POST')
        try:
            return urllib.request.urlopen(request, timeout=self.server.upstream_timeout)
        except urllib.error.HTTPError as error:
            return error

    def _stream_response(self, response: Any, status: int,
                         request_body: Mapping[str, Any] | None = None) -> int:
        """Forward SSE lines unchanged; tee assistant text when ingest is on."""
        self.send_response(status)
        for key, value in response.headers.items():
            if key.lower() not in _DROP_RESPONSE:
                self.send_header(key, value)
        self.end_headers()
        capture = self.server.ingest and status < 400 and isinstance(request_body, Mapping)
        pieces: list[str] = []
        written = 0
        while line := response.readline():
            self.wfile.write(line)
            self.wfile.flush()
            written += len(line)
            if capture:
                pieces.append(_sse_text(line))
        if capture:
            self._ingest(request_body, {'choices': [{
                'message': {'role': 'assistant', 'content': ''.join(pieces)}}]})
        return written

    def _send_bytes(self, status: int, data: bytes, headers: Any) -> None:
        self.send_response(status)
        content_type = headers.get('Content-Type') if headers is not None else None
        if content_type:
            self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> int:
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self._send_bytes(status, data, {'Content-Type': 'application/json; charset=utf-8'})
        return len(data)

    def _ingest_json(self, request_body: Mapping[str, Any], data: bytes) -> None:
        try:
            response_body = json.loads(data) if data else None
        except ValueError:
            logger.warning('ingest skipped: upstream response is not JSON')
            return
        self._ingest(request_body,
                     response_body if isinstance(response_body, Mapping) else None)

    def _ingest(self, request_body: Mapping[str, Any],
                response_body: Mapping[str, Any] | None) -> None:
        """Turn one (request, response) pair into stored, redacted records."""
        try:
            records = deepseek.collect_turn(request_body, response_body)
        except Exception as error:  # noqa: BLE001 - ingest never breaks a hop
            logger.warning('ingest skipped: %s', error)
            return
        if not records:
            return
        cfg = self._config()
        if cfg is not None and (not getattr(cfg, 'enabled', False)
                                or getattr(cfg, 'mode', 'fast') == 'off'):
            logger.info('ingest skipped: project is not enabled')
            return
        db_path = cfg.db_path if cfg is not None else None
        if db_path is None and self.server.state is not None:
            db_path = Path(self.server.state) / 'index.sqlite'
        if db_path is None:
            logger.info('ingest skipped: project is not initialized')
            return
        try:
            with Store(db_path) as store:
                inserted = store.insert_records(records)
        except Exception as error:  # noqa: BLE001 - sqlite must not break the hop
            logger.warning('ingest failed: %s', error)
            return
        logger.info('ingest wrote %d record(s)', inserted)

    def _log(self, method: str, path: str, status: int, size: int, started: float,
             *, injected: bool = False) -> None:
        elapsed = (time.perf_counter() - started) * 1000.0
        logger.info('%s %s -> %s %s bytes %.1f ms%s', method, path, status, size,
                    elapsed, ' (injected)' if injected else '')

def make_server(upstream: str, *, port: int = DEFAULT_PORT, host: str = DEFAULT_HOST,
                state: str | Path | None = None, inject_enabled: bool = True,
                ingest: bool = False,
                timeout: float = DEFAULT_TIMEOUT) -> ProxyServer:
    """Create (but do not start) a loopback proxy; ``ValueError`` on a bad target."""
    if host != DEFAULT_HOST:
        raise ValueError(f'seamem-proxy binds {DEFAULT_HOST} only, not {host!r}')
    return ProxyServer((host, int(port)), upstream, state=state,
                       inject_enabled=inject_enabled, ingest=ingest, timeout=timeout)

def _serve_forever(server: ProxyServer) -> None:
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info('seamem-proxy interrupted')
    finally:
        server.server_close()

def serve(upstream: str, *, port: int = DEFAULT_PORT, host: str = DEFAULT_HOST,
          state: str | Path | None = None, inject_enabled: bool = True,
          ingest: bool = False) -> None:
    """Serve the proxy until interrupted; ``127.0.0.1`` only."""
    server = make_server(upstream, port=port, host=host, state=state,
                         inject_enabled=inject_enabled, ingest=ingest)
    logger.info('seamem-proxy listening on http://%s:%s -> %s', host, port, server.upstream)
    _serve_forever(server)

def run(upstream: str | None = None, *, port: int | None = None,
        host: str = DEFAULT_HOST, state: str | None = None, inject: bool = True,
        ingest: bool | None = None, timeout: float = DEFAULT_TIMEOUT) -> int:
    """CLI entry point; ``None`` values fall back to the ``SEAMEM_PROXY_*`` env."""
    target = upstream or os.environ.get('SEAMEM_PROXY_UPSTREAM')
    if not target:
        logger.error('proxy: no upstream URL (pass --upstream or SEAMEM_PROXY_UPSTREAM)')
        return 2
    try:
        resolved_port = port if port is not None else int(
            os.environ.get('SEAMEM_PROXY_PORT') or DEFAULT_PORT)
    except ValueError:
        logger.warning('SEAMEM_PROXY_PORT is not an integer; using %s', DEFAULT_PORT)
        resolved_port = DEFAULT_PORT
    resolved_state = state if state is not None else os.environ.get('SEAMEM_PROXY_STATE')
    resolved_ingest = ingest if ingest is not None else _env_flag('SEAMEM_PROXY_INGEST')
    try:
        server = make_server(target, port=resolved_port, host=host, state=resolved_state,
                             inject_enabled=inject, ingest=resolved_ingest,
                             timeout=timeout)
    except (ValueError, OSError) as error:
        logger.error('proxy could not start: %s', error)
        return 2
    logger.info('seamem-proxy listening on http://%s:%s -> %s', host, resolved_port, server.upstream)
    _serve_forever(server)
    return 0
