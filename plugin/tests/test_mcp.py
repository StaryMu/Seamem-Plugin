"""Transport and tool tests for the stdio MCP server (no engine needed)."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import __version__, config, mcp  # noqa: E402
from seamem_plugin.store import Store  # noqa: E402


def _line(payload: object) -> bytes:
    return (json.dumps(payload) + '\n').encode('utf-8')


def _request(request_id: int, method: str, params: object | None = None) -> bytes:
    message = {'jsonrpc': '2.0', 'id': request_id, 'method': method}
    if params is not None:
        message['params'] = params
    return _line(message)


def _call(request_id: int, name: str, arguments: dict | None = None) -> bytes:
    params = {'name': name, 'arguments': arguments or {}}
    return _line({'jsonrpc': '2.0', 'id': request_id, 'method': 'tools/call', 'params': params})


def _serve_bytes(payload: bytes) -> tuple[str, list[dict]]:
    stdout = io.BytesIO()
    mcp.serve(io.BytesIO(payload), stdout)
    raw = stdout.getvalue().decode('utf-8')
    parsed = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return raw, parsed


def _recall_siblings_present() -> bool:
    names = ('seamem_plugin.shards', 'seamem_plugin.recall', 'seamem_plugin.format')
    return all(importlib.util.find_spec(name) is not None for name in names)


def _fake_shard_module(session_id: str = 'sess-1') -> types.ModuleType:
    """A ``seamem_plugin.shards`` stand-in shaped like a built structure.json."""
    blocks = [
        ('user', 'status: accepted', '2026-12-10T10:00:00Z'),
        ('assistant', 'We replaced redis with sqlite because the VPS had only 200MB left.',
         '2026-12-10T10:01:00Z'),
        ('user', '上次为什么换掉 redis：因为单机内存只剩 200MB，SQLite 更稳。', '2026-12-10T10:02:00Z'),
    ]
    units, records, cursor = [], [], 0
    for index, (kind, block_text, ts) in enumerate(blocks, start=1):
        if index > 1:
            cursor += 2
        start = cursor
        cursor += len(block_text)
        units.append({
            'unit_id': f'{session_id}-u{index}',
            'ref': {'source_id': session_id, 'source_version': 1, 'start': start,
                    'end': cursor, 'span_sha256': hashlib.sha256(block_text.encode()).hexdigest()},
            'text': block_text,
        })
        records.append({'start': start, 'end': cursor, 'entry_id': f'{session_id}-e{index}',
                        'ts': ts, 'kind': kind, 'cwd': '/repo'})
    nodes = {
        's-root': {'handle': 's-root', 'kind': 'source', 'parent': None,
                   'children': ['s-session'], 'unit_ids': [unit['unit_id'] for unit in units],
                   'metadata': {}},
        's-session': {'handle': 's-session', 'kind': 'session', 'parent': 's-root',
                      'children': ['s-lex'], 'unit_ids': [unit['unit_id'] for unit in units],
                      'metadata': {'session_id': session_id}},
        's-lex': {'handle': 's-lex', 'kind': 'lexical', 'parent': 's-session', 'children': [],
                  'unit_ids': [f'{session_id}-u3'], 'metadata': {'description': 'redis cache decision'}},
    }
    structure = {'schema': 1, 'snapshot_hash': 'x', 'roots': ['s-root'], 'nodes': nodes,
                 'units': units, 'positional_read_units': {}, 'record_map': records}
    manifest = {'harness': 'claude-code', 'session_id': session_id, 'epoch': 'e1',
                'built_at': '2026-12-10T12:00:00Z', 'cwd': '/repo', 'record_map': records}
    shard = types.SimpleNamespace(harness='claude-code', session_id=session_id, epoch='e1',
                                  root=Path('.'), manifest=manifest, structure=structure)
    module = types.ModuleType('seamem_plugin.shards')
    module.load_shards = lambda state_dir, limit=64: [shard]
    return module


class McpServerTests(unittest.TestCase):
    """Drive ``serve`` with in-memory streams and inspect the JSON lines."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = self._tmp.name
        patcher = mock.patch.dict(os.environ, {'SEAMEM_HOME': self.tmp, 'SEAMEM_PROJECT': self.tmp}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def init_project(self) -> config.Config:
        return config.update(config.load(Path(self.tmp)), enabled=True)

    def test_read_config_auto_enables_when_the_global_switch_is_on(self) -> None:
        config.set_auto_enable(True)
        self.assertIsNone(config.find(Path(self.tmp)))
        cfg, error = mcp.read_config()
        self.assertIsNone(error)
        self.assertIsNotNone(cfg)
        assert cfg is not None
        self.assertTrue(cfg.enabled)

    def test_read_config_stays_inert_when_the_global_switch_is_off(self) -> None:
        config.set_auto_enable(False)
        cfg, error = mcp.read_config()
        self.assertIsNone(cfg)
        self.assertIn('project not initialized', error or '')
        self.assertFalse(config.state_dir_for(Path(self.tmp)).exists())

    def test_initialize_returns_frozen_contract(self) -> None:
        _, responses = _serve_bytes(_request(1, 'initialize', {
            'protocolVersion': '2024-11-05', 'capabilities': {},
            'clientInfo': {'name': 'unittest', 'version': '0'},
        }))
        self.assertEqual(len(responses), 1)
        response = responses[0]
        self.assertEqual(response['jsonrpc'], '2.0')
        self.assertEqual(response['id'], 1)
        self.assertEqual(response['result'], {
            'protocolVersion': '2024-11-05',
            'capabilities': {'tools': {}},
            'serverInfo': {'name': 'seamem', 'version': __version__},
        })

    def test_tools_list_has_exactly_four_tools(self) -> None:
        _, responses = _serve_bytes(_request(1, 'tools/list'))
        tools = {tool['name']: tool for tool in responses[0]['result']['tools']}
        self.assertEqual(set(tools), {'seamem_search', 'seamem_recall_deep', 'seamem_remember', 'seamem_stats'})
        for tool in tools.values():
            self.assertEqual(tool['inputSchema']['type'], 'object')
        self.assertEqual(tools['seamem_search']['inputSchema']['required'], ['query'])
        self.assertEqual(tools['seamem_recall_deep']['inputSchema']['required'], ['question'])
        self.assertEqual(tools['seamem_remember']['inputSchema']['required'], ['text'])
        self.assertEqual(tools['seamem_stats']['inputSchema']['properties'], {})
        for tool in tools.values():
            self.assertIn('SeaMem structured evidence', tool['description'])

    def test_ping_returns_empty_object(self) -> None:
        _, responses = _serve_bytes(_request(5, 'ping'))
        self.assertEqual(responses[0]['result'], {})
        self.assertEqual(responses[0]['id'], 5)

    def test_notifications_get_no_response(self) -> None:
        payload = (
            _line({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
            + _line({'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {}})
            + _request(2, 'ping')
        )
        _, responses = _serve_bytes(payload)
        self.assertEqual(len(responses), 1)
        self.assertEqual(responses[0]['id'], 2)

    def test_unknown_method_returns_jsonrpc_error(self) -> None:
        _, responses = _serve_bytes(_request(9, 'tools/nope'))
        self.assertEqual(len(responses), 1)
        self.assertEqual(responses[0]['id'], 9)
        self.assertNotIn('result', responses[0])
        self.assertEqual(responses[0]['error']['code'], -32601)
        self.assertIn('tools/nope', responses[0]['error']['message'])

    def test_parse_error_and_stdout_purity(self) -> None:
        payload = b'not json\n' + _request(1, 'ping')
        raw, responses = _serve_bytes(payload)
        self.assertTrue(raw.endswith('\n'))
        self.assertEqual(len(responses), 2)
        self.assertEqual(responses[0]['id'], None)
        self.assertEqual(responses[0]['error']['code'], -32700)
        self.assertEqual(responses[1]['result'], {})
        for line in raw.splitlines():
            self.assertTrue(line.strip())
            parsed = json.loads(line)
            self.assertEqual(parsed['jsonrpc'], '2.0')
        self.assertNotIn('Traceback', raw)

    def test_non_object_request_is_invalid(self) -> None:
        _, responses = _serve_bytes(b'[1, 2, 3]\n')
        self.assertEqual(responses[0]['error']['code'], -32600)
        self.assertIsNone(responses[0]['id'])

    def test_seamem_stats_works_in_temp_state_dir(self) -> None:
        self.init_project()
        _, responses = _serve_bytes(_call(1, 'seamem_stats'))
        result = responses[0]['result']
        self.assertNotIn('isError', result)
        payload = json.loads(result['content'][0]['text'])
        self.assertEqual(payload['sessions'], 0)
        self.assertEqual(payload['records'], 0)
        self.assertEqual(payload['memories'], 0)
        self.assertEqual(payload['shards'], 0)
        self.assertIn('shard_status', payload)
        self.assertTrue(payload['state_dir'].startswith(self.tmp))

    def test_seamem_remember_persists_in_temp_state_dir(self) -> None:
        self.init_project()
        _, responses = _serve_bytes(_call(1, 'seamem_remember', {
            'text': 'decision: keep the plugin stdlib only', 'tags': 'decision',
        }))
        result = responses[0]['result']
        self.assertNotIn('isError', result)
        payload = json.loads(result['content'][0]['text'])
        self.assertIsInstance(payload['id'], int)
        self.assertTrue(payload['stored'])
        _, stats = _serve_bytes(_call(2, 'seamem_stats'))
        counters = json.loads(stats[0]['result']['content'][0]['text'])
        self.assertEqual(counters['memories'], 1)

    def test_manual_notes_are_recalled_by_seamem_search(self) -> None:
        self.init_project()
        _, remembered = _serve_bytes(_call(1, 'seamem_remember', {
            'text': 'Deployment decision: the staging cluster uses the blue database',
            'tags': 'ops',
        }))
        note_id = json.loads(remembered[0]['result']['content'][0]['text'])['id']
        _, responses = _serve_bytes(_call(2, 'seamem_search', {
            'query': 'blue cluster rollback'}))
        result = responses[0]['result']
        self.assertNotIn('isError', result)
        text = result['content'][0]['text']
        self.assertIn('Deployment decision', text)
        self.assertIn(f'memory:{note_id}', text)
        trace = json.loads(text.rsplit('\n\n', 1)[1])['trace']
        self.assertEqual(trace['memories_scanned'], 1)
        self.assertEqual(trace['memories_matched'], 1)
        self.assertGreater(trace['items'], 0)

    def test_unrelated_query_omits_manual_notes(self) -> None:
        self.init_project()
        _serve_bytes(_call(1, 'seamem_remember', {
            'text': 'Deployment decision: the staging cluster uses the blue database'}))
        _, responses = _serve_bytes(_call(2, 'seamem_search', {
            'query': 'quantum chromodynamics'}))
        result = responses[0]['result']
        self.assertNotIn('isError', result)
        text = result['content'][0]['text']
        self.assertNotIn('Deployment decision', text)
        self.assertNotIn('memory:', text)
        trace = json.loads(text.rsplit('\n\n', 1)[1])['trace']
        self.assertEqual(trace['memories_matched'], 0)
        self.assertEqual(trace['items'], 0)

    def test_seamem_search_respects_the_item_limit_for_notes(self) -> None:
        self.init_project()
        _serve_bytes(_call(1, 'seamem_remember', {'text': 'alpha bravo deployment decision'}))
        _serve_bytes(_call(2, 'seamem_remember', {'text': 'alpha deployment appendix'}))
        _, responses = _serve_bytes(_call(3, 'seamem_search', {
            'query': 'alpha bravo', 'k': 1}))
        text = responses[0]['result']['content'][0]['text']
        self.assertIn('alpha bravo deployment decision', text)
        self.assertNotIn('alpha deployment appendix', text)
        trace = json.loads(text.rsplit('\n\n', 1)[1])['trace']
        self.assertEqual(trace['items'], 1)

    def test_note_recency_breaks_score_ties(self) -> None:
        self.init_project()
        _serve_bytes(_call(1, 'seamem_remember', {'text': 'alpha first deployment note'}))
        _serve_bytes(_call(2, 'seamem_remember', {'text': 'alpha second deployment note'}))
        _, responses = _serve_bytes(_call(3, 'seamem_search', {'query': 'alpha', 'k': 1}))
        text = responses[0]['result']['content'][0]['text']
        self.assertIn('alpha second deployment note', text)
        self.assertNotIn('alpha first deployment note', text)

    def test_seamem_search_does_not_create_a_missing_store(self) -> None:
        cfg = self.init_project()
        _serve_bytes(_call(1, 'seamem_search', {'query': 'redis'}))
        self.assertFalse(Path(cfg.db_path).exists())

    def test_seamem_remember_rejects_empty_text(self) -> None:
        _, responses = _serve_bytes(_call(1, 'seamem_remember', {'text': '   '}))
        result = responses[0]['result']
        self.assertTrue(result.get('isError'))
        self.assertIn('text', result['content'][0]['text'])

    def test_seamem_recall_deep_is_an_honest_error(self) -> None:
        self.init_project()
        _, responses = _serve_bytes(_call(1, 'seamem_recall_deep', {'question': 'what did we decide?', 'budget': 2000}))
        result = responses[0]['result']
        self.assertTrue(result.get('isError'))
        text = result['content'][0]['text']
        self.assertIn('SEAMEM_DEEP_BASE_URL', text)
        self.assertIn('seamem_search', text)
        self.assertIn('No Planner run was attempted', text)

    def test_unknown_tool_is_invalid_params(self) -> None:
        _, responses = _serve_bytes(_call(1, 'seamem_nope'))
        self.assertEqual(responses[0]['error']['code'], -32602)

    @unittest.skipIf(_recall_siblings_present(), 'shards/recall/format are present in this checkout')
    def test_seamem_search_degrades_cleanly_without_siblings(self) -> None:
        self.init_project()
        _, responses = _serve_bytes(_call(1, 'seamem_search', {'query': 'anything'}))
        result = responses[0]['result']
        self.assertTrue(result.get('isError'))
        self.assertIn('not importable', result['content'][0]['text'])

    def test_seamem_search_requires_query(self) -> None:
        _, responses = _serve_bytes(_call(1, 'seamem_search', {}))
        result = responses[0]['result']
        self.assertTrue(result.get('isError'))
        self.assertIn('query', result['content'][0]['text'])

    @unittest.skipUnless(_recall_siblings_present(), 'needs the shards/recall/format siblings')
    def test_seamem_search_renders_exact_evidence_and_trace(self) -> None:
        self.init_project()
        fake = _fake_shard_module()
        with mock.patch.dict(sys.modules, {'seamem_plugin.shards': fake}):
            _, responses = _serve_bytes(_call(1, 'seamem_search', {'query': 'redis cache', 'k': 3}))
        result = responses[0]['result']
        self.assertNotIn('isError', result)
        text = result['content'][0]['text']
        self.assertIn('<seamem-memory', text)
        self.assertIn('SQLite 更稳', text)
        _, trace_text = text.rsplit('\n\n', 1)
        trace = json.loads(trace_text)['trace']
        self.assertEqual(trace['shards_scanned'], 1)
        self.assertGreaterEqual(trace['items'], 1)
        self.assertEqual(trace['query'], 'redis cache')

    def test_project_binding_prefers_env_and_falls_back_to_cwd(self) -> None:
        with mock.patch('os.getcwd', return_value=self.tmp):
            with mock.patch.dict(os.environ, {'SEAMEM_PROJECT': self.tmp}):
                self.assertEqual(mcp.project_root(), Path(self.tmp).resolve())
            env = {key: value for key, value in os.environ.items() if key != 'SEAMEM_PROJECT'}
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(mcp.project_root(), Path(self.tmp).resolve())
            with mock.patch.dict(os.environ, {'SEAMEM_PROJECT': '${CLAUDE_PROJECT_DIR}'}):
                self.assertEqual(mcp.project_root(), Path(self.tmp).resolve())

    def test_read_tools_refuse_an_uninitialized_project_without_writing(self) -> None:
        payload = (_call(1, 'seamem_stats')
                   + _call(2, 'seamem_search', {'query': 'redis'})
                   + _call(3, 'seamem_recall_deep', {'question': 'what did we decide?'}))
        _, responses = _serve_bytes(payload)
        self.assertEqual(len(responses), 3)
        for response in responses:
            result = response['result']
            self.assertTrue(result.get('isError'), result)
            text = result['content'][0]['text']
            self.assertIn('project not initialized', text)
            self.assertIn('seamem-plugin install', text)
        self.assertFalse(config.state_dir_for(Path(self.tmp)).exists())

    def test_seamem_remember_redacts_credentials_before_storing(self) -> None:
        self.init_project()
        secret = 'sk-' + 'a' * 24
        _, responses = _serve_bytes(_call(1, 'seamem_remember', {
            'text': f'deploy with api_key: {secret}'}))
        self.assertNotIn('isError', responses[0]['result'])
        cfg = config.find(Path(self.tmp))
        self.assertIsNotNone(cfg)
        with Store(cfg.db_path) as store:
            rows = store.memories()
        self.assertEqual(len(rows), 1)
        self.assertNotIn(secret, rows[0]['text'])
        self.assertIn('<redacted>', rows[0]['text'])

    def test_text_streams_are_supported(self) -> None:
        stdin = io.StringIO(json.dumps({'jsonrpc': '2.0', 'id': 3, 'method': 'ping'}) + '\n')
        stdout = io.StringIO()
        mcp.serve(stdin, stdout)
        response = json.loads(stdout.getvalue())
        self.assertEqual(response['id'], 3)
        self.assertEqual(response['result'], {})


if __name__ == '__main__':
    unittest.main()
