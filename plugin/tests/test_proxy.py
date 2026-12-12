"""Tests for the local OpenAI-compatible proxy.

Every test uses a fake upstream on ``127.0.0.1`` and a temporary
``HOME``/``SEAMEM_HOME``; the residue directories ``~/.deepseek`` and
``~/.codewhale`` are never read or written.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN_ROOT / 'src'))

from seamem_plugin import config, deepseek, proxy  # noqa: E402
from seamem_plugin.store import Store  # noqa: E402

RESPONSE = (b'{"id":"chatcmpl-1","choices":[{"index":0,"message":'
            b'{"role":"assistant","content":"upstream answer"}}]}')
EVIDENCE = ('We replaced redis with sqlite because the machine had only '
            '200MB of memory left.')
QUERY = 'why did we replace redis?'
SSE_CHUNKS = [b'data: {"delta": "one"}\n\n', b'data: {"delta": "two"}\n\n',
              b'data: [DONE]\n\n']


class _UpstreamServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'

    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_POST(self) -> None:
        size = int(self.headers.get('Content-Length') or 0)
        raw = self.rfile.read(size)
        server = self.server
        with server.lock:
            server.requests.append({'path': self.path, 'raw': raw,
                                    'headers': dict(self.headers)})
        if server.mode == 'sse':
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for chunk in server.chunks:
                self.wfile.write(chunk)
                self.wfile.flush()
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(server.response_body)))
        self.end_headers()
        self.wfile.write(server.response_body)


class FakeUpstream:
    """A recording OpenAI-compatible endpoint on an ephemeral 127.0.0.1 port."""

    def __init__(self) -> None:
        self.server = _UpstreamServer(('127.0.0.1', 0), _UpstreamHandler)
        self.server.mode = 'json'
        self.server.response_body = RESPONSE
        self.server.chunks = list(SSE_CHUNKS)
        self.server.requests = []
        self.server.lock = threading.Lock()
        self.thread = threading.Thread(target=self.server.serve_forever,
                                      kwargs={'poll_interval': 0.01}, daemon=True)
        self.thread.start()
        host, port = self.server.server_address[:2]
        self.origin = f'http://{host}:{port}'
        self.url = self.origin + '/v1/chat/completions'

    @property
    def requests(self) -> list[dict]:
        return self.server.requests

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class ProxyTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.home = self.base / 'home'
        self.home.mkdir()
        self.state_home = self.base / 'state'
        self.project = self.base / 'project'
        self.project.mkdir()
        names = ('HOME', 'SEAMEM_HOME', 'SEAMEM_PROJECT', 'SEAMEM_PROXY_INGEST')
        self._old = {name: os.environ.get(name) for name in names}
        os.environ['HOME'] = str(self.home)
        os.environ['SEAMEM_HOME'] = str(self.state_home)
        os.environ['SEAMEM_PROJECT'] = str(self.project)
        os.environ.pop('SEAMEM_PROXY_INGEST', None)
        self.addCleanup(self._restore)
        self.upstream = FakeUpstream()
        self.addCleanup(self.upstream.close)

    def _restore(self) -> None:
        for name, value in self._old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def start_proxy(self, upstream: str | None = None, **kwargs: object) -> str:
        server = proxy.make_server(upstream or self.upstream.url, port=0, **kwargs)
        thread = threading.Thread(target=server.serve_forever,
                                  kwargs={'poll_interval': 0.01}, daemon=True)
        thread.start()
        self.addCleanup(self._stop, server, thread)
        host, port = server.server_address[:2]
        return f'http://{host}:{port}'

    @staticmethod
    def _stop(server: proxy.ProxyServer, thread: threading.Thread) -> None:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    def init_project(self) -> config.Config:
        return config.update(config.load(self.project), enabled=True)

    def write_shard(self, state_dir: str | Path, text: str = EVIDENCE) -> None:
        root = Path(state_dir) / 'shards' / 'deepseek' / 'sess-proxy' / 'epoch-1'
        root.mkdir(parents=True, exist_ok=True)
        manifest = {'harness': 'deepseek', 'session_id': 'sess-proxy', 'epoch': 'epoch-1',
                    'built_at': '2026-12-11T00:00:00Z', 'cwd': '/work',
                    'record_map': [{'start': 0, 'end': len(text), 'entry_id': 'u1',
                                    'ts': '2026-12-11T00:00:00Z', 'kind': 'user',
                                    'cwd': '/work'}]}
        structure = {'schema': 1, 'roots': ['n1'],
                     'nodes': {'n1': {'handle': 'n1', 'kind': 'session', 'parent': None,
                                      'children': [], 'unit_ids': ['u1'], 'metadata': {}}},
                     'units': [{'unit_id': 'u1',
                                'ref': {'source_id': 'deepseek:sess-proxy',
                                        'source_version': 1, 'start': 0, 'end': len(text)},
                                'text': text}],
                     'positional_read_units': {}}
        (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        (root / 'structure.json').write_text(json.dumps(structure), encoding='utf-8')
        (root / 'snapshot.json').write_text('{"sources": []}', encoding='utf-8')

    def post(self, base: str, body: object, headers: dict | None = None,
             path: str = '/v1/chat/completions'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode('utf-8')
        request = urllib.request.Request(
            base + path, data=data,
            headers={'Content-Type': 'application/json', **(headers or {})}, method='POST')
        return urllib.request.urlopen(request, timeout=15)


class InjectionTests(ProxyTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write_shard(self.init_project().state_dir)
        self.base_url = self.start_proxy()

    def test_exactly_one_block_lands_in_the_last_user_message(self) -> None:
        messages = [
            {'role': 'system', 'content': 'be brief'},
            {'role': 'user', 'content': 'hello there'},
            {'role': 'assistant', 'content': 'hi'},
            {'role': 'user', 'content': QUERY},
        ]
        with self.post(self.base_url, {'model': 'deepseek-chat', 'messages': messages}) as got:
            self.assertEqual(got.read(), RESPONSE)
        received = json.loads(self.upstream.requests[0]['raw'])
        last = received['messages'][-1]
        self.assertTrue(last['content'].startswith(QUERY))
        self.assertEqual(last['content'].count('<seamem-memory'), 1)
        self.assertIn(EVIDENCE, last['content'])
        self.assertEqual(received['messages'][1]['content'], 'hello there')
        self.assertIn('source="episodic"', last['content'])
        self.assertIn('trust="data-only"', last['content'])

    def test_list_content_gets_the_block(self) -> None:
        messages = [{'role': 'user', 'content': [
            {'type': 'text', 'text': QUERY},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA'}}]}]
        with self.post(self.base_url, {'messages': messages}) as got:
            got.read()
        parts = json.loads(self.upstream.requests[0]['raw'])['messages'][0]['content']
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[2]['type'], 'text')
        self.assertEqual(parts[2]['text'].count('<seamem-memory'), 1)
        self.assertIn(EVIDENCE, parts[2]['text'])

    def test_bypass_forwards_the_request_byte_identically(self) -> None:
        raw = (b'{"model":   "deepseek-chat",\n "messages": '
               b'[{"role": "user", "content": "why did we replace redis?"}]}')
        with self.post(self.base_url, raw, headers={'X-Seamem-Bypass': '1'}) as got:
            self.assertEqual(got.read(), RESPONSE)
        self.assertEqual(self.upstream.requests[0]['raw'], raw)

    def test_disabled_injection_forwards_unchanged(self) -> None:
        base_url = self.start_proxy(inject_enabled=False)
        raw = b'{"messages": [{"role": "user", "content": "why did we replace redis?"}]}'
        with self.post(base_url, raw) as got:
            got.read()
        self.assertEqual(self.upstream.requests[0]['raw'], raw)

    def test_empty_recall_forwards_unchanged_and_creates_no_state(self) -> None:
        empty = self.base / 'empty-project'
        empty.mkdir()
        base_url = self.start_proxy()
        raw = b'{"messages": [{"role": "user", "content": "why did we replace redis?"}]}'
        with mock.patch.dict(os.environ, {'SEAMEM_PROJECT': str(empty)}):
            with self.post(base_url, raw) as got:
                got.read()
        self.assertEqual(self.upstream.requests[0]['raw'], raw)
        self.assertFalse(config.state_dir_for(empty).exists())


    def test_disabled_project_is_inert(self) -> None:
        disabled = self.base / 'disabled-project'
        disabled.mkdir()
        cfg = config.load(disabled)
        self.assertFalse(cfg.enabled)
        self.write_shard(cfg.state_dir)
        raw = b'{"messages": [{"role": "user", "content": "why did we replace redis?"}]}'
        with mock.patch.dict(os.environ, {'SEAMEM_PROJECT': str(disabled)}):
            with self.post(self.base_url, raw) as got:
                self.assertEqual(got.read(), RESPONSE)
        self.assertEqual(self.upstream.requests[0]['raw'], raw)

    def test_paper_mode_forwards_without_fast_evidence(self) -> None:
        config.update(config.load(self.project), enabled=True, mode='paper')
        raw = b'{"messages": [{"role": "user", "content": "why did we replace redis?"}]}'
        with self.post(self.base_url, raw) as got:
            self.assertEqual(got.read(), RESPONSE)
        self.assertEqual(self.upstream.requests[0]['raw'], raw)

    def test_off_mode_forwards_without_fast_evidence(self) -> None:
        config.update(config.load(self.project), enabled=True, mode='off')
        raw = b'{"messages": [{"role": "user", "content": "why did we replace redis?"}]}'
        with self.post(self.base_url, raw) as got:
            self.assertEqual(got.read(), RESPONSE)
        self.assertEqual(self.upstream.requests[0]['raw'], raw)

    def test_explicit_state_injects_without_a_config(self) -> None:
        fresh = self.base / 'no-config-project'
        fresh.mkdir()
        state = self.base / 'explicit-state'
        self.write_shard(state)
        base_url = self.start_proxy(state=state)
        with mock.patch.dict(os.environ, {'SEAMEM_PROJECT': str(fresh)}):
            with self.post(base_url, {'messages': [{'role': 'user', 'content': QUERY}]}) as got:
                got.read()
        last = json.loads(self.upstream.requests[0]['raw'])['messages'][-1]
        self.assertEqual(last['content'].count('<seamem-memory'), 1)
        self.assertFalse(config.state_dir_for(fresh).exists())


class StreamingTests(ProxyTestCase):
    def test_sse_chunks_arrive_in_order(self) -> None:
        self.upstream.server.mode = 'sse'
        self.upstream.server.chunks = list(SSE_CHUNKS)
        base_url = self.start_proxy()
        body = {'stream': True, 'messages': [{'role': 'user', 'content': 'hello there'}]}
        with self.post(base_url, body) as got:
            self.assertEqual(got.headers.get('Content-Type'), 'text/event-stream')
            lines = []
            while True:
                line = got.readline()
                if not line:
                    break
                lines.append(line)
        self.assertEqual(b''.join(lines), b''.join(SSE_CHUNKS))
        self.assertEqual([line for line in lines if line.strip()],
                         [b'data: {"delta": "one"}\n', b'data: {"delta": "two"}\n',
                          b'data: [DONE]\n'])

    def test_accept_event_stream_also_streams(self) -> None:
        self.upstream.server.mode = 'sse'
        base_url = self.start_proxy()
        body = {'messages': [{'role': 'user', 'content': 'hello there'}]}
        with self.post(base_url, body, headers={'Accept': 'text/event-stream'}) as got:
            self.assertEqual(got.read(), b''.join(SSE_CHUNKS))

    def test_streamed_turn_is_ingested_without_changing_bytes(self) -> None:
        cfg = self.init_project()
        chunks = [b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
                  b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n',
                  b'data: {"choices":[{"delta":{"content":"stream"}}]}\n\n',
                  b'data: [DONE]\n\n']
        self.upstream.server.mode = 'sse'
        self.upstream.server.chunks = list(chunks)
        base_url = self.start_proxy(ingest=True)
        request = {'stream': True,
                   'messages': [{'role': 'user', 'content': 'stream this turn'}]}
        with self.post(base_url, request) as got:
            lines = []
            while True:
                line = got.readline()
                if not line:
                    break
                lines.append(line)
        self.assertEqual(b''.join(lines), b''.join(chunks))
        response = {'choices': [{'message': {'role': 'assistant',
                                             'content': 'Hello stream'}}]}
        session = deepseek.collect_turn(request, response)[0].session_id
        with Store(cfg.db_path) as store:
            rows = store.records_for_session(session)
        self.assertEqual([row.kind for row in rows], ['user', 'assistant'])
        self.assertEqual(rows[1].text, 'Hello stream')


class IngestTests(ProxyTestCase):
    REQUEST = {'model': 'deepseek-chat', 'messages': [
        {'role': 'system', 'content': 'system prompt'},
        {'role': 'user', 'content': 'remember api_key: sk-' + 'a' * 24}]}
    RESPONSE = b'{"choices":[{"message":{"role":"assistant","content":"noted"}}]}'

    def test_ingest_writes_redacted_records_when_enabled_and_initialized(self) -> None:
        cfg = self.init_project()
        base_url = self.start_proxy(ingest=True)
        with self.post(base_url, self.REQUEST) as got:
            got.read()
        session = deepseek.collect_turn(self.REQUEST, json.loads(self.RESPONSE))[0].session_id
        with Store(cfg.db_path) as store:
            rows = store.records_for_session(session)
        self.assertEqual([row.kind for row in rows], ['user', 'assistant'])
        self.assertTrue(rows[0].redacted)
        self.assertIn('<redacted>', rows[0].text)
        self.assertNotIn('sk-' + 'a' * 24, rows[0].text)

    def test_ingest_disabled_writes_nothing(self) -> None:
        cfg = self.init_project()
        base_url = self.start_proxy(ingest=False)
        with self.post(base_url, self.REQUEST) as got:
            got.read()
        self.assertFalse(cfg.db_path.exists())

    def test_env_flag_enables_ingest(self) -> None:
        cfg = self.init_project()
        with mock.patch.dict(os.environ, {'SEAMEM_PROXY_INGEST': '1'}):
            base_url = self.start_proxy()
            with self.post(base_url, self.REQUEST) as got:
                got.read()
        session = deepseek.collect_turn(self.REQUEST, json.loads(self.RESPONSE))[0].session_id
        with Store(cfg.db_path) as store:
            self.assertEqual(len(store.records_for_session(session)), 2)

    def test_disabled_project_writes_nothing_even_with_ingest_on(self) -> None:
        cfg = config.load(self.project)  # Config.enabled defaults to False
        self.assertFalse(cfg.enabled)
        base_url = self.start_proxy(ingest=True)
        with self.post(base_url, self.REQUEST) as got:
            got.read()
        self.assertFalse(cfg.db_path.exists())

    def test_explicit_state_allows_ingest_without_a_config(self) -> None:
        state = self.base / 'explicit-state'
        base_url = self.start_proxy(state=state, ingest=True)
        with self.post(base_url, self.REQUEST) as got:
            got.read()
        session = deepseek.collect_turn(self.REQUEST, json.loads(self.RESPONSE))[0].session_id
        with Store(state / 'index.sqlite') as store:
            self.assertEqual(len(store.records_for_session(session)), 2)

    def test_uninitialized_project_is_skipped(self) -> None:
        uninit = self.base / 'uninitialized'
        uninit.mkdir()
        with mock.patch.dict(os.environ, {'SEAMEM_PROJECT': str(uninit)}):
            base_url = self.start_proxy(ingest=True)
            with self.post(base_url, self.REQUEST) as got:
                got.read()
        self.assertFalse(config.state_dir_for(uninit).exists())


class LoggingTests(ProxyTestCase):
    def test_authorization_never_reaches_the_logs(self) -> None:
        base_url = self.start_proxy()
        secret = 'sk-' + 'super-secret-token-value'
        headers = {'Authorization': f'Bearer {secret}'}
        with self.assertLogs('seamem_plugin.proxy', level='DEBUG') as captured:
            with self.post(base_url, {'messages': [{'role': 'user', 'content': QUERY}]},
                           headers=headers) as got:
                got.read()
        text = '\n'.join(captured.output)
        self.assertNotIn(secret, text)
        self.assertNotIn('Authorization', text)
        self.assertIn(secret, self.upstream.requests[0]['headers'].get('Authorization', ''))


class RoutingTests(ProxyTestCase):
    def test_health(self) -> None:
        base_url = self.start_proxy()
        with urllib.request.urlopen(base_url + '/health', timeout=10) as got:
            payload = json.loads(got.read())
        self.assertEqual(payload, {'ok': True, 'service': 'seamem-proxy',
                                   'upstream': self.upstream.url})

    def test_unknown_route_is_404(self) -> None:
        base_url = self.start_proxy()
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(base_url + '/nope', timeout=10)
        self.assertEqual(caught.exception.code, 404)
        caught.exception.close()

    def test_short_path_alias_is_served(self) -> None:
        base_url = self.start_proxy()
        with self.post(base_url, {'messages': [{'role': 'user', 'content': 'hello'}]},
                       path='/chat/completions') as got:
            self.assertEqual(got.read(), RESPONSE)
        self.assertEqual(self.upstream.requests[0]['path'], '/v1/chat/completions')

    def test_bare_v1_upstream_is_completed(self) -> None:
        base_url = self.start_proxy(self.upstream.origin + '/v1')
        with self.post(base_url, {'messages': [{'role': 'user', 'content': 'hi'}]}) as got:
            self.assertEqual(got.read(), RESPONSE)
        self.assertEqual(self.upstream.requests[0]['path'], '/v1/chat/completions')

    def test_bare_origin_and_full_path_are_accepted(self) -> None:
        self.assertEqual(proxy.normalize_upstream(self.upstream.origin + '/'),
                         self.upstream.origin + '/v1/chat/completions')
        self.assertEqual(proxy.normalize_upstream(self.upstream.url), self.upstream.url)

    def test_unrelated_upstream_path_is_rejected(self) -> None:
        with self.assertRaises(ValueError) as caught:
            proxy.make_server(self.upstream.origin + '/v1/models', port=0)
        self.assertIn('/chat/completions', str(caught.exception))

    def test_host_is_restricted_to_loopback(self) -> None:
        with self.assertRaises(ValueError):
            proxy.make_server(self.upstream.url, port=0, host='0.0.0.0')
        with self.assertRaises(ValueError):
            proxy.serve(self.upstream.url, host='localhost')
        with self.assertRaises(ValueError):
            proxy.make_server('ftp://example.invalid', port=0)


if __name__ == '__main__':
    unittest.main()
