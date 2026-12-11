"""Package-level smoke: the launcher, the manifest files, and the MCP handshake."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PLUGIN = Path(__file__).resolve().parents[1]
LAUNCHER = PLUGIN / 'bin' / 'seamem-run'


class PackageSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.environment = {**os.environ, 'SEAMEM_HOME': str(Path(self.temporary.name) / 'state'),
                            'SEAMEM_ENGINE_ROOT': str(PLUGIN.parent)}

    def test_launcher_serves_the_four_mcp_tools(self) -> None:
        messages = [
            {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {
                'protocolVersion': '2024-11-05', 'capabilities': {},
                'clientInfo': {'name': 'smoke', 'version': '0'}}},
            {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
            {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'},
        ]
        result = subprocess.run(
            [str(LAUNCHER), 'mcp'],
            input='\n'.join(json.dumps(message) for message in messages) + '\n',
            capture_output=True, text=True, timeout=30, env=self.environment)
        self.assertEqual(result.returncode, 0, result.stderr)
        replies = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        by_id = {reply.get('id'): reply for reply in replies}
        self.assertEqual(by_id[1]['result']['serverInfo']['name'], 'seamem')
        names = [tool['name'] for tool in by_id[2]['result']['tools']]
        self.assertEqual(names, ['seamem_search', 'seamem_recall_deep', 'seamem_remember', 'seamem_stats'])

    def test_cli_parses_and_lists_commands(self) -> None:
        result = subprocess.run([str(LAUNCHER), '--help'],
                                capture_output=True, text=True, timeout=30, env=self.environment)
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ('install', 'enable', 'disable', 'doctor', 'uninstall', 'proxy', 'mcp'):
            self.assertIn(command, result.stdout)

    def test_manifests_are_valid_json(self) -> None:
        for relative in ('.claude-plugin/plugin.json', '.mcp.json', 'hooks/hooks.json'):
            with self.subTest(file=relative):
                value = json.loads((PLUGIN / relative).read_text(encoding='utf-8'))
                self.assertIsInstance(value, dict)
        manifest = json.loads((PLUGIN / '.claude-plugin/plugin.json').read_text(encoding='utf-8'))
        self.assertNotIn('hooks', manifest)
        self.assertNotIn('mcpServers', manifest)


if __name__ == '__main__':
    unittest.main()
