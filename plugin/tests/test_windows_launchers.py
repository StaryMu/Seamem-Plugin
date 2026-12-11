"""Windows launcher and install-entry tests.

The suite runs on macOS/Linux: Windows selection is exercised by patching
``platform_commands.is_windows`` and the wrapper files are verified as text.
No Windows machine, PowerShell host or batch interpreter is required.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import install as installer, platform_commands  # noqa: E402


def windows() -> mock._patch:
    """Select the native Windows branch without touching ``os.name``/Path."""
    return mock.patch.object(platform_commands, 'is_windows', return_value=True)


def posix() -> mock._patch:
    return mock.patch.object(platform_commands, 'is_windows', return_value=False)


class PlatformCommandTests(unittest.TestCase):
    def test_posix_names_stay_byte_compatible(self) -> None:
        with posix():
            self.assertEqual(platform_commands.launcher_name(), 'seamem-run')
            self.assertEqual(platform_commands.plugin_name(), 'seamem-plugin')
            self.assertEqual(platform_commands.launcher_path('/p'),
                             Path('/p/bin/seamem-run'))
            self.assertEqual(platform_commands.plugin_path('/p'),
                             Path('/p/bin/seamem-plugin'))
            self.assertEqual(platform_commands.venv_python('/p'),
                             Path('/p/.venv/bin/python'))
            self.assertEqual(platform_commands.install_script('/p'),
                             Path('/p/install.sh'))
            self.assertEqual(platform_commands.quote('/p/bin/seamem-run'),
                             '/p/bin/seamem-run')
            self.assertEqual(platform_commands.launcher_command('/p', 'mcp'),
                             f'{platform_commands.launcher_path("/p")} mcp')

    def test_windows_names_select_the_cmd_launchers(self) -> None:
        with windows():
            self.assertEqual(platform_commands.launcher_name(), 'seamem-run.cmd')
            self.assertEqual(platform_commands.plugin_name(), 'seamem-plugin.cmd')
            launcher = platform_commands.launcher_path('C:/plugin')
            plugin = platform_commands.plugin_path('C:/plugin')
            self.assertEqual(launcher.parts[-1], 'seamem-run.cmd')
            self.assertEqual(plugin.parts[-1], 'seamem-plugin.cmd')
            self.assertEqual(launcher.parts[-2], 'bin')
            self.assertEqual(plugin.parts[-2], 'bin')
            self.assertEqual(platform_commands.venv_python('C:/plugin').parts[-3:],
                             ('.venv', 'Scripts', 'python.exe'))
            self.assertEqual(platform_commands.install_script('C:/plugin'),
                             Path('C:/plugin/install.ps1'))
            self.assertEqual(platform_commands.quote('C:/plugin/bin/seamem-run.cmd'),
                             '"C:/plugin/bin/seamem-run.cmd"')
            windows_launcher = str(Path('C:/plugin') / 'bin' / 'seamem-run.cmd')
            self.assertEqual(
                platform_commands.launcher_command('C:/plugin', 'uninstall', 'codex'),
                f'"{windows_launcher}" uninstall codex')


class InstallConfigCase(unittest.TestCase):
    """Temp HOME/SEAMEM_HOME plus a checkout that exposes both launcher sets."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / 'home'
        self.state = self.tmp / 'state'
        self.project = self.tmp / 'project'
        self.root = self.tmp / 'fake-plugin'
        self.home.mkdir()
        self.project.mkdir()
        (self.root / '.claude-plugin').mkdir(parents=True)
        (self.root / '.claude-plugin' / 'plugin.json').write_text(
            json.dumps({'name': 'seamem', 'version': '1.1.0'}), encoding='utf-8')
        (self.root / 'bin').mkdir()
        for name in ('seamem-run', 'seamem-run.cmd', 'seamem-plugin', 'seamem-plugin.cmd'):
            (self.root / 'bin' / name).write_text('#!/bin/sh\n', encoding='utf-8')
        (self.root / 'requirements.txt').write_text('', encoding='utf-8')
        environment = {
            'HOME': str(self.home), 'USERPROFILE': str(self.home),
            'SEAMEM_HOME': str(self.state), 'SEAMEM_PLUGIN_ROOT': str(self.root),
            'CODEX_HOME': str(self.home / '.codex'),
        }
        patcher = mock.patch.dict(os.environ, environment, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        boot = mock.patch.object(installer.bootstrap, 'bootstrap',
                                 return_value={'ok': True, 'detail': 'mocked'})
        boot.start()
        self.addCleanup(boot.stop)

    def codex_command(self) -> str:
        text = (self.home / '.codex' / 'config.toml').read_text(encoding='utf-8')
        return tomllib.loads(text)['mcp_servers']['seamem']['command']


class PosixOutputTests(InstallConfigCase):
    def test_codex_live_command_is_unchanged(self) -> None:
        with posix():
            result = installer.install('codex', project=str(self.project))
        self.assertEqual(self.codex_command(), str(self.root / 'bin' / 'seamem-run'))
        self.assertEqual(result['summary'][2], 'undo: seamem-plugin uninstall codex')
        self.assertEqual(result['summary'][3],
                         'auto-ingest: seamem-plugin watch --harness codex')

    def test_agents_snippet_is_unchanged(self) -> None:
        with posix():
            snippet = installer.agents_snippet(project=str(self.project), root=self.root)
        self.assertIn(f'Launcher: {self.root / "bin" / "seamem-run"} mcp', snippet)
        self.assertIn('(`seamem-plugin install codex --watch --apply`) or manually:', snippet)
        self.assertIn(f'{self.root / "bin" / "seamem-plugin"} ingest --path', snippet)
        self.assertIn(f'{self.root / "bin" / "seamem-plugin"} build --session', snippet)

    def test_deepseek_payload_is_unchanged(self) -> None:
        with posix():
            payload = installer._deepseek_payload(self.root, str(self.project))
        server = payload['mcpServers']['seamem']
        self.assertEqual(server['command'], str(self.root / 'bin' / 'seamem-run'))
        self.assertEqual(payload['proxy_command'],
                         f'{self.root / "bin" / "seamem-run"} proxy --upstream '
                         f'{installer.DEFAULT_UPSTREAM} --port 8765')


class WindowsOutputTests(InstallConfigCase):
    def test_codex_live_command_uses_the_cmd_launcher(self) -> None:
        with windows():
            result = installer.install('codex', project=str(self.project))
        self.assertEqual(self.codex_command(), str(self.root / 'bin' / 'seamem-run.cmd'))
        self.assertIn('seamem-run.cmd', result['summary'][2])
        self.assertIn('uninstall codex', result['summary'][2])
        self.assertIn('seamem-run.cmd', result['summary'][3])
        self.assertIn('watch --harness codex', result['summary'][3])

    def test_agents_snippet_uses_the_windows_commands(self) -> None:
        with windows():
            snippet = installer.agents_snippet(project=str(self.project), root=self.root)
        self.assertIn('seamem-run.cmd', snippet)
        self.assertIn('seamem-plugin.cmd', snippet)
        self.assertIn('uninstall', (ROOT / 'install.ps1').read_text(encoding='utf-8'))

    def test_claude_sandbox_readme_points_at_windows_installer(self) -> None:
        with windows():
            result = installer.install('claude-code', no_apply=True)
        readme = (Path(result['dest']) / 'SEAMEM-README.txt').read_text(encoding='utf-8')
        self.assertIn('seamem-plugin.cmd', readme)
        self.assertIn('install.ps1', readme)
        self.assertNotIn('install.sh', readme)

    def test_deepseek_payload_uses_the_cmd_launcher(self) -> None:
        with windows():
            payload = installer._deepseek_payload(self.root, str(self.project))
        self.assertEqual(payload['mcpServers']['seamem']['command'],
                         str(self.root / 'bin' / 'seamem-run.cmd'))
        self.assertIn('seamem-run.cmd', payload['proxy_command'])
        self.assertTrue(payload['proxy_command'].startswith('"'))

    def test_deepseek_summary_uses_the_cmd_launcher(self) -> None:
        with windows():
            result = installer.install('deepseek', project=str(self.project))
        self.assertIn('seamem-run.cmd', result['summary'][0])
        self.assertIn('proxy --upstream', result['summary'][0])


class WrapperContentTests(unittest.TestCase):
    def read(self, name: str) -> str:
        return (ROOT / 'bin' / name).read_text(encoding='utf-8')

    def test_run_wrapper_prefers_the_venv_then_python_fallbacks(self) -> None:
        raw = (ROOT / 'bin' / 'seamem-run.cmd').read_bytes()
        self.assertIn(b'\r\n', raw, 'batch launchers should use CRLF')
        text = raw.decode('utf-8')
        for needle in (r'.venv\Scripts\python.exe', 'py -3.12', 'py -3',
                       'python.exe', 'SEAMEM_PYTHON', '%*',
                       'exit /b %ERRORLEVEL%', 'seamem-plugin'):
            self.assertIn(needle, text)

    def test_run_wrapper_forwards_every_subcommand_including_uninstall(self) -> None:
        text = self.read('seamem-run.cmd')
        self.assertGreaterEqual(text.count('%*'), 2)
        for subcommand in ('install', 'uninstall', 'hook', 'mcp'):
            self.assertIn(subcommand, text)
            self.assertNotIn(f'if /I "%~1"=="{subcommand}"', text)
        # Only commands that need engine dependencies are refused, and only
        # when the plugin venv is missing (same rule as the POSIX launcher).
        self.assertIn('if /I "%~1"=="build" goto :needs_venv', text)
        self.assertIn('if /I "%~1"=="deep" goto :needs_venv', text)

    def test_plugin_wrapper_delegates_and_preserves_exit_codes(self) -> None:
        text = self.read('seamem-plugin.cmd')
        self.assertIn('call "%~dp0seamem-run.cmd" %*', text)
        self.assertIn('exit /b %ERRORLEVEL%', text)
        self.assertIn('uninstall', text)


class InstallEntryTests(unittest.TestCase):
    def text(self, name: str) -> str:
        return (ROOT / name).read_text(encoding='utf-8')

    def test_install_ps1_mirrors_install_sh(self) -> None:
        text = self.text('install.ps1')
        for harness in ('claude-code', 'codex', 'deepseek', 'dsh'):
            self.assertIn(harness, text)
        for needle in ('SEAMEM_INSTALL_UV', 'py -3.12', 'python',
                       'SEAMEM_PYTHON', r'.venv\Scripts\python.exe',
                       r'bin\seamem-run.cmd', "install', $Harness", '@Forward',
                       'ExecutionPolicy', 'uninstall'):
            self.assertIn(needle, text)

    def test_get_ps1_fetches_into_seamem_src_and_runs_the_installer(self) -> None:
        text = self.text('get.ps1')
        for needle in ('$git.Source', 'clone --depth 1', 'SEAMEM_SRC', 'SEAMEM_REPO',
                       '.seamem\\src', 'plugin\\install.ps1', 'SEAMEM_INSTALL_UV',
                       'ExecutionPolicy', 'claude-code', 'codex', 'deepseek', 'dsh'):
            self.assertIn(needle, text)

    def test_uninstall_ps1_mirrors_the_cli(self) -> None:
        text = self.text('uninstall.ps1')
        for needle in ('uninstall', 'seamem-run.cmd', '--dry-run', '--purge-state',
                       'all', 'claude-code', 'codex', 'deepseek', 'dsh',
                       'ExecutionPolicy', 'exit $LASTEXITCODE'):
            self.assertIn(needle, text)

    def test_install_ps1_documents_the_uninstall_commands(self) -> None:
        text = self.text('install.ps1')
        self.assertIn(r'.\bin\seamem-run.cmd uninstall codex', text)
        self.assertIn(r'.\uninstall.ps1 codex', text)

    @unittest.skipUnless(shutil.which('pwsh'), 'pwsh is not installed')
    def test_powershell_scripts_parse(self) -> None:
        for name in ('install.ps1', 'get.ps1', 'uninstall.ps1'):
            path = ROOT / name
            escaped = str(path).replace("'", "''")
            command = f"[void][scriptblock]::Create((Get-Content -Raw -LiteralPath '{escaped}'))"
            done = subprocess.run([shutil.which('pwsh'), '-NoProfile', '-Command', command],
                                  capture_output=True, text=True, check=False)
            self.assertEqual(done.returncode, 0, f'{name}: {done.stderr}')


class StaticTemplateTests(unittest.TestCase):
    """Static plugin templates stay POSIX; only generated configs use .cmd."""

    def test_mcp_template_stays_posix(self) -> None:
        payload = json.loads((ROOT / '.mcp.json').read_text(encoding='utf-8'))
        command = payload['mcpServers']['seamem']['command']
        self.assertEqual(command, '${CLAUDE_PLUGIN_ROOT}/bin/seamem-run')
        self.assertNotIn('.cmd', command)

    def test_claude_hooks_template_stays_posix(self) -> None:
        groups = json.loads((ROOT / 'hooks' / 'hooks.json').read_text(encoding='utf-8'))
        commands = [hook['command']
                    for entries in groups['hooks'].values()
                    for entry in entries
                    for hook in entry['hooks']]
        self.assertTrue(commands)
        for command in commands:
            self.assertIn('${CLAUDE_PLUGIN_ROOT}/bin/seamem-run', command)
            self.assertNotIn('.cmd', command)

    def test_codex_hooks_template_stays_posix(self) -> None:
        groups = json.loads((ROOT / 'hooks' / 'codex-hooks.json').read_text(encoding='utf-8'))
        commands = [hook['command']
                    for entries in groups['hooks'].values()
                    for entry in entries
                    for hook in entry['hooks']]
        self.assertTrue(commands)
        for command in commands:
            self.assertIn('${PLUGIN_ROOT}/bin/seamem-run', command)
            self.assertNotIn('.cmd', command)

    def test_codex_mcp_template_wraps_the_posix_launcher_in_sh(self) -> None:
        server = json.loads((ROOT / '.mcp.codex.json').read_text(encoding='utf-8'))[
            'mcpServers']['seamem']
        self.assertEqual(server['command'], 'sh')
        self.assertEqual(server['args'][0], '-c')
        self.assertIn('bin/seamem-run', server['args'][1])
        self.assertNotIn('.cmd', server['args'][1])

    def test_generated_codex_config_is_the_windows_surface(self) -> None:
        with windows():
            block = installer._codex_block(ROOT, str(ROOT / 'project'))
        self.assertIn('seamem-run.cmd', block)
        # The static templates are deliberately not rewritten.
        self.assertNotIn('.cmd', (ROOT / '.mcp.json').read_text(encoding='utf-8'))

    def test_windows_doc_documents_static_and_generated_surfaces(self) -> None:
        text = (ROOT / 'docs' / 'WINDOWS.md').read_text(encoding='utf-8')
        for needle in ('Generated configs', 'Static templates', '.mcp.json',
                       'hooks/hooks.json', 'hooks/codex-hooks.json',
                       '.mcp.codex.json', 'Git Bash', 'PowerShell', 'PATHEXT',
                       'cmd /c', 'Manual smoke', 'seamem-run.cmd', 'uninstall'):
            self.assertIn(needle, text)

    def test_gitattributes_pins_line_endings(self) -> None:
        text = (ROOT.parent / '.gitattributes').read_text(encoding='utf-8')
        for line in ('*.cmd text eol=crlf', '*.bat text eol=crlf',
                     '*.ps1 text eol=crlf', '*.sh text eol=lf',
                     '/plugin/bin/seamem-run text eol=lf',
                     '/plugin/bin/seamem-plugin text eol=lf'):
            self.assertIn(line, text)


if __name__ == '__main__':
    unittest.main()
