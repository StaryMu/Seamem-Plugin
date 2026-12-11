"""End-to-end: transcript -> store -> SeaMem shard -> structured recall -> hooks/MCP."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

PLUGIN = Path(__file__).resolve().parents[1]
CLI = PLUGIN / 'bin' / 'seamem-plugin'
REPO = PLUGIN.parent
ENGINE_PYTHON = os.environ.get('SEAMEM_TEST_PYTHON', sys.executable)

TRANSCRIPT = [
    {'type': 'user', 'uuid': 'u1', 'sessionId': 's1', 'timestamp': '2026-12-10T10:00:00Z',
     'cwd': '/tmp/proj', 'message': {'role': 'user', 'content': 'Why did we switch the cache from redis to sqlite?'}},
    {'type': 'assistant', 'uuid': 'a1', 'sessionId': 's1', 'timestamp': '2026-12-10T10:00:05Z',
     'cwd': '/tmp/proj', 'message': {'role': 'assistant', 'content': [
         {'type': 'thinking', 'thinking': 'internal reasoning that must never be stored'},
         {'type': 'text', 'text': 'Because sqlite gives us transactional local storage and no extra service to run.'}]}},
    {'type': 'assistant', 'uuid': 'a2', 'sessionId': 's1', 'timestamp': '2026-12-10T10:00:09Z',
     'cwd': '/tmp/proj', 'message': {'role': 'assistant', 'content': [
         {'type': 'tool_use', 'id': 't1', 'name': 'Bash', 'input': {'command': 'ls -la'}}]}},
    {'type': 'user', 'uuid': 'u2', 'sessionId': 's1', 'timestamp': '2026-12-10T10:00:12Z',
     'cwd': '/tmp/proj', 'message': {'role': 'user', 'content': [
         {'type': 'tool_result', 'tool_use_id': 't1', 'content': 'total 0'}]}},
    {'type': 'user', 'uuid': 'u3', 'sessionId': 's1', 'timestamp': '2026-12-10T10:01:00Z',
     'cwd': '/tmp/proj', 'message': {'role': 'user', 'content': '上次我们把缓存从 redis 换成 sqlite 的原因是什么？'}},
]


def run(args, *, env, stdin=None, timeout=120, python=None):
    return subprocess.run([python or sys.executable, str(CLI), *args], input=stdin,
                          capture_output=True, text=True, env=env, timeout=timeout, cwd=str(PLUGIN))


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix='seamem-it-'))
        self.home = self.temp / 'home'
        self.home.mkdir()
        self.env = {**os.environ, 'HOME': str(self.home), 'SEAMEM_HOME': str(self.temp / 'state'),
                    'SEAMEM_ENGINE_ROOT': str(REPO), 'TIKTOKEN_CACHE_DIR': str(self.temp / 'tok')}
        self.transcript = self.temp / 'transcript.jsonl'
        self.transcript.write_text('\n'.join(json.dumps(row) for row in TRANSCRIPT) + '\n', encoding='utf-8')

    def tearDown(self):
        shutil.rmtree(self.temp, ignore_errors=True)

    def test_pipeline(self):
        result = run(['ingest', '--path', str(self.transcript), '--harness', 'claude-code'], env=self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['inserted'], 5)

        build = run(['build', '--session', 's1'], env=self.env, python=ENGINE_PYTHON)
        if build.returncode:
            detail = (build.stderr or '') + (build.stdout or '')
            missing = ('ModuleNotFoundError', 'No module named', 'EngineUnavailable',
                       'engine virtualenv', 'tiktoken cache')
            if any(marker in detail for marker in missing):
                self.skipTest('engine dependencies missing: ' + detail.strip()[-400:])
            self.fail('build failed: ' + detail.strip()[-800:])
        manifest = json.loads(build.stdout)
        self.assertEqual(manifest['provider_calls'], 0)
        shard_root = Path(self.env['SEAMEM_HOME']) / 'projects'
        structures = list(shard_root.rglob('structure.json'))
        self.assertTrue(structures, 'no structure.json written')
        structure = json.loads(structures[0].read_text())
        self.assertTrue(structure['nodes'])
        self.assertTrue(structure['units'])

        recall = run(['recall', '--query', 'redis sqlite cache', '--json'], env=self.env)
        self.assertEqual(recall.returncode, 0, recall.stderr)
        packet = json.loads(recall.stdout)
        self.assertTrue(packet['evidence'])
        joined = '\n'.join(item['text'] for item in packet['evidence'])
        self.assertIn('transactional local storage', joined)
        self.assertNotIn('internal reasoning', joined)

        # A Chinese cue must reach the same session through the CJK tokenizer.
        zh = run(['recall', '--query', '缓存 redis sqlite', '--json'], env=self.env)
        self.assertEqual(zh.returncode, 0, zh.stderr)
        self.assertTrue(json.loads(zh.stdout)['evidence'])

    def test_hooks_fail_open(self):
        event = {'cwd': str(self.temp), 'session_id': 's1', 'transcript_path': str(self.transcript),
                 'prompt': 'x', 'hook_event_name': 'UserPromptSubmit'}
        short = run(['hook', 'user-prompt-submit'], env=self.env, stdin=json.dumps(event))
        self.assertEqual(short.returncode, 0, short.stderr)
        self.assertEqual(json.loads(short.stdout or '{}'), {})
        event['prompt'] = '/compact'
        slash = run(['hook', 'user-prompt-submit'], env=self.env, stdin=json.dumps(event))
        self.assertEqual(json.loads(slash.stdout or '{}'), {})
        missing = run(['hook', 'stop'], env=self.env, stdin=json.dumps({'cwd': str(self.temp)}))
        self.assertEqual(missing.returncode, 0, missing.stderr)

    def test_mcp_roundtrip(self):
        messages = [
            {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2024-11-05',
             'capabilities': {}, 'clientInfo': {'name': 'test', 'version': '0'}}},
            {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
            {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'},
        ]
        result = run(['mcp'], env=self.env, stdin='\n'.join(json.dumps(m) for m in messages) + '\n', timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        replies = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        by_id = {reply.get('id'): reply for reply in replies}
        self.assertIn('result', by_id[1])
        self.assertEqual(len(by_id[2]['result']['tools']), 4)


if __name__ == '__main__':
    unittest.main()
