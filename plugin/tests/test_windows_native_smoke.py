"""Native Windows smoke: launcher presence, PowerShell syntax, venv/layout.

CI runs the Windows-safe unit subset separately. This module adds the checks
that only make sense on ``os.name == 'nt'``. It deliberately does not assert the
POSIX ``/bin/seamem-run`` entries in the static Claude Code hook and MCP
templates: native Windows relies on ``.cmd``/shell resolution there, and that
path remains a beta/manual-smoke item. A real install -> hook/MCP -> watcher ->
uninstall cycle is also manual smoke, not part of this module.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PLUGIN = Path(__file__).resolve().parents[1]
SRC = PLUGIN / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import bootstrap, config, lifecycle, service  # noqa: E402

WINDOWS = os.name == 'nt'
POWERSHELL = shutil.which('powershell') or shutil.which('pwsh')


@unittest.skipUnless(WINDOWS, 'native Windows smoke runs only on Windows')
class WindowsNativeSmokeTests(unittest.TestCase):
    def test_venv_python_uses_the_windows_layout(self) -> None:
        self.assertEqual(bootstrap.venv_python(PLUGIN),
                         PLUGIN / '.venv' / 'Scripts' / 'python.exe')

    def test_default_state_home_is_under_userprofile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            environment = {key: value for key, value in os.environ.items()
                           if key not in ('HOME', 'USERPROFILE', 'SEAMEM_HOME')}
            environment['USERPROFILE'] = tmp
            with mock.patch.dict(os.environ, environment, clear=True):
                self.assertEqual(lifecycle.state_home(), Path(tmp) / '.seamem')

    def test_windows_launcher_files_exist(self) -> None:
        expected = ('get.ps1', 'install.ps1', 'uninstall.ps1',
                    Path('bin') / 'seamem-run.cmd')
        missing = [str(name) for name in expected if not (PLUGIN / name).is_file()]
        if missing:
            self.skipTest('Windows port files are not in this checkout: '
                          + ', '.join(missing))
        for name in ('get.ps1', 'install.ps1', 'uninstall.ps1'):
            self.assertTrue((PLUGIN / name).read_text(encoding='utf-8').strip(),
                            f'{name} is empty')
        for name in ('get.ps1', 'install.ps1'):
            self.assertIn('python', (PLUGIN / name).read_text(encoding='utf-8').lower())

    @unittest.skipIf(POWERSHELL is None, 'PowerShell is not installed')
    def test_powershell_installers_parse(self) -> None:
        scripts = [PLUGIN / name for name in ('get.ps1', 'install.ps1', 'uninstall.ps1')]
        scripts = [path for path in scripts if path.is_file()]
        if not scripts:
            self.skipTest('PowerShell installers are not in this checkout')
        for path in scripts:
            with self.subTest(script=path.name):
                literal = str(path).replace("'", "''")
                command = ("$null = [scriptblock]::Create((Get-Content -LiteralPath '"
                           f"{literal}' -Raw)); Write-Output 'parsed'")
                result = subprocess.run(
                    [POWERSHELL, '-NoProfile', '-NonInteractive', '-Command', command],
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('parsed', result.stdout)

    def test_cmd_launcher_prints_help(self) -> None:
        launcher = PLUGIN / 'bin' / 'seamem-run.cmd'
        if not launcher.is_file():
            self.skipTest('seamem-run.cmd is not in this checkout')
        result = subprocess.run(['cmd', '/d', '/c', str(launcher), '--help'],
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ('install', 'uninstall', 'doctor', 'mcp'):
            self.assertIn(command, result.stdout)

    def test_windows_service_layout_when_supported(self) -> None:
        if 'windows' not in service.SUPPORTED:
            self.skipTest('Windows Task Scheduler support is not in this checkout')
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / 'project'
            project.mkdir()
            state = Path(tmp) / 'state'
            with mock.patch.dict(os.environ, {
                    'HOME': tmp, 'USERPROFILE': tmp, 'SEAMEM_HOME': str(state),
                    'SEAMEM_SERVICE_PLATFORM': 'windows'}, clear=False):
                cfg = config.load(str(project), 'codex')
                name = service.task_name(cfg)
                self.assertTrue(name.startswith('seamem-watch-'))
                self.assertEqual(service.service_path(cfg), Path(name))
                command = service.watch_command(PLUGIN, project)
                self.assertTrue(command[0].lower().endswith('seamem-run.cmd'))
                self.assertEqual(command[1:], ['watch', '--harness', 'codex',
                                               '--interval', '5',
                                               '--project', str(project.resolve())])


if __name__ == '__main__':
    unittest.main()
