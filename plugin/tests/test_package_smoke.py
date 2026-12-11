"""Package-level smoke: the launcher, the manifest files, and the MCP handshake."""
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

    @unittest.skipIf(shutil.which('uv', path='/usr/bin:/bin'),
                     'uv is already on the minimal PATH')
    @unittest.skipIf((PLUGIN / '.venv' / 'bin' / 'python').exists(),
                     'a real plugin venv is present; the uv guard is skipped')
    def test_shell_installers_stop_with_the_official_uv_line(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            environment = {'HOME': temporary, 'PATH': '/usr/bin:/bin'}
            line = 'uv is required: install it with: curl -LsSf https://astral.sh/uv/install.sh | sh'
            for script in ('install.sh', 'get.sh'):
                with self.subTest(script=script):
                    result = subprocess.run([str(PLUGIN / script), 'codex'], capture_output=True,
                                            text=True, timeout=30, env=environment)
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn(line, result.stderr)

    @unittest.skipIf((PLUGIN / '.venv' / 'bin' / 'python').exists(),
                     'a real plugin venv is present; fallback is not exercised')
    def test_launcher_warns_without_the_venv_and_refuses_engine_commands(self) -> None:
        warning = subprocess.run([str(LAUNCHER), '--help'], capture_output=True, text=True,
                                 timeout=30, env=self.environment)
        self.assertEqual(warning.returncode, 0, warning.stderr)
        self.assertIn('building shards requires', warning.stderr)
        self.assertIn('bootstrap', warning.stderr)
        refused = subprocess.run([str(LAUNCHER), 'build', '--session', 'x'],
                                 capture_output=True, text=True, timeout=30, env=self.environment)
        self.assertEqual(refused.returncode, 2)
        self.assertIn('needs the plugin virtualenv', refused.stderr)
        self.assertIn('bootstrap', refused.stderr)

    def test_codex_and_dsh_plugin_surfaces_are_packaged(self) -> None:
        for relative in ('.codex-plugin/plugin.json', 'hooks/codex-hooks.json',
                         '.mcp.codex.json', 'dsh-plugin/package.json',
                         'dsh-plugin/cordis.patch.yml', 'dsh-plugin/index.mjs'):
            with self.subTest(file=relative):
                self.assertTrue((PLUGIN / relative).is_file(), relative)
        codex = json.loads((PLUGIN / '.codex-plugin' / 'plugin.json').read_text(encoding='utf-8'))
        self.assertEqual(codex['name'], 'seamem')
        self.assertEqual(codex['hooks'], './hooks/codex-hooks.json')
        self.assertEqual(codex['mcpServers'], './.mcp.codex.json')
        hooks = json.loads((PLUGIN / 'hooks' / 'codex-hooks.json').read_text(encoding='utf-8'))
        self.assertEqual(set(hooks['hooks']), {'SessionStart', 'UserPromptSubmit', 'Stop'})
        dsh = json.loads((PLUGIN / 'dsh-plugin' / 'package.json').read_text(encoding='utf-8'))
        self.assertEqual(dsh['name'], '@seamem/dsh-plugin')
        self.assertEqual(dsh['dsh']['bundle']['patch'], './cordis.patch.yml')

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
