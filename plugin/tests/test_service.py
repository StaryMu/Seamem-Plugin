"""Watch-service tests: launchd/systemd paths, plans, ledger records and uninstall.

Every path lives under a temporary HOME; ``subprocess.run`` is mocked so no real
``launchctl`` or ``systemctl`` is ever invoked.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import bootstrap, cli, config, install as installer, lifecycle, service  # noqa: E402


def _completed(code: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=code, stdout='ok', stderr='')


class ServiceCase(unittest.TestCase):
    """Temp HOME/state plus a fake plugin checkout with a venv interpreter."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / 'home'
        self.state = self.tmp / 'state'
        self.project = self.tmp / 'project'
        self.home.mkdir()
        self.project.mkdir()
        self.plugin = self.tmp / 'plugin'
        (self.plugin / '.claude-plugin').mkdir(parents=True)
        (self.plugin / '.claude-plugin' / 'plugin.json').write_text(
            json.dumps({'name': 'seamem', 'version': '0.3.1'}), encoding='utf-8')
        (self.plugin / 'bin').mkdir()
        (self.plugin / 'bin' / 'seamem-plugin').write_text('#!/usr/bin/env python3\n', encoding='utf-8')
        (self.plugin / 'bin' / 'seamem-run').write_text('#!/bin/sh\n', encoding='utf-8')
        (self.plugin / '.venv' / 'bin').mkdir(parents=True)
        self.venv_python = self.plugin / '.venv' / 'bin' / 'python'
        self.venv_python.write_text('#!/bin/sh\n', encoding='utf-8')
        self.venv_python.chmod(0o755)
        environment = {
            'HOME': str(self.home), 'USERPROFILE': str(self.home),
            'SEAMEM_HOME': str(self.state), 'SEAMEM_PLUGIN_ROOT': str(self.plugin),
            'CODEX_HOME': str(self.home / '.codex'), 'SEAMEM_SERVICE_PLATFORM': 'darwin',
        }
        patcher = mock.patch.dict(os.environ, environment, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.cfg = config.load(str(self.project), 'codex')
        self.digest = config.project_id(self.project)

    def mock_commands(self):
        return mock.patch.object(service.subprocess, 'run', return_value=_completed())

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def macos_plist(self) -> Path:
        return self.home / 'Library' / 'LaunchAgents' / f'com.seamem.watch.{self.digest}.plist'

    def linux_unit(self) -> Path:
        return self.home / '.config' / 'systemd' / 'user' / f'seamem-watch-{self.digest}.service'


class MacServiceTests(ServiceCase):
    def test_apply_writes_plist_and_loads_it(self) -> None:
        with self.mock_commands() as run:
            result = service.install_service(self.cfg, self.plugin, apply=True)
        path = self.macos_plist()
        self.assertTrue(result['supported'])
        self.assertTrue(result['applied'])
        self.assertTrue(result['loaded'])
        self.assertEqual(Path(result['path']), path)
        payload = plistlib.loads(path.read_bytes())
        self.assertEqual(payload['Label'], f'com.seamem.watch.{self.digest}')
        self.assertEqual(payload['ProgramArguments'], [
            os.path.realpath(bootstrap.venv_python(self.plugin)),
            os.path.realpath(self.plugin / 'bin' / 'seamem-plugin'),
            'watch', '--harness', 'codex', '--interval', '5', '--project', os.path.realpath(self.project)])
        self.assertTrue(payload['RunAtLoad'])
        self.assertTrue(payload['KeepAlive'])
        self.assertEqual(Path(payload['StandardOutPath']).parent, Path(self.cfg.state_dir) / 'logs')
        self.assertEqual(Path(payload['StandardErrorPath']).parent, Path(self.cfg.state_dir) / 'logs')
        self.assertEqual(run.call_args_list[0].args[0],
                         ['launchctl', 'bootout', f'gui/{os.getuid()}/com.seamem.watch.{self.digest}'])
        self.assertEqual(run.call_args_list[-1].args[0],
                         ['launchctl', 'bootstrap', f'gui/{os.getuid()}', str(path)])
        self.assertEqual(run.call_args_list[-1].kwargs,
                         {'capture_output': True, 'text': True, 'timeout': 60, 'check': False})
        item = next(row for row in lifecycle.load().items if row.role == 'watch-service')
        self.assertEqual((item.harness, item.mode, item.applied), ('codex', 'service', True))
        self.assertEqual(item.path, str(path))

    def test_apply_refuses_when_the_plugin_venv_is_missing(self) -> None:
        self.venv_python.unlink()
        with self.mock_commands() as run:
            result = service.install_service(self.cfg, self.plugin, apply=True)
        self.assertFalse(result['applied'])
        self.assertIsNone(result['path'])
        self.assertIn('bootstrap', result['detail'])
        self.assertFalse(self.macos_plist().exists())
        self.assertEqual(lifecycle.load().items, [])
        run.assert_not_called()

    def test_dry_run_plans_without_writing_or_loading(self) -> None:
        with self.mock_commands() as run:
            result = service.install_service(self.cfg, self.plugin, apply=True, dry_run=True)
        self.assertTrue(result['dry_run'])
        self.assertFalse(result['applied'])
        self.assertIn('launchctl', result['commands'][0])
        self.assertFalse(self.macos_plist().exists())
        self.assertEqual(lifecycle.load().items, [])
        run.assert_not_called()

    def test_sandbox_mode_writes_only_under_dest(self) -> None:
        dest = self.tmp / 'dest'
        with self.mock_commands() as run:
            result = service.install_service(self.cfg, self.plugin, apply=False, dest=dest)
        path = dest / f'com.seamem.watch.{self.digest}.plist'
        self.assertFalse(result['applied'])
        self.assertEqual(Path(result['path']), path)
        self.assertTrue(path.is_file())
        self.assertFalse(self.macos_plist().exists())
        self.assertEqual(lifecycle.load().items, [])
        run.assert_not_called()

    def test_uninstall_boots_out_and_removes(self) -> None:
        with self.mock_commands():
            service.install_service(self.cfg, self.plugin, apply=True)
        path = self.macos_plist()
        with self.mock_commands() as run:
            result = service.uninstall_service(self.cfg, self.plugin)
        self.assertEqual(result['action'], 'removed-service')
        self.assertFalse(path.exists())
        run.assert_called_once_with(['launchctl', 'bootout', f'gui/{os.getuid()}', str(path)],
                                    capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(lifecycle.load().items, [])

    def test_foreign_file_is_left_untouched(self) -> None:
        path = self.macos_plist()
        path.parent.mkdir(parents=True)
        path.write_text('not ours\n', encoding='utf-8')
        with self.mock_commands() as run:
            result = service.uninstall_service(self.cfg, self.plugin)
        self.assertEqual(result['action'], 'left-untouched')
        self.assertTrue(path.is_file())
        run.assert_not_called()

    def test_unknown_platform_returns_unsupported_and_writes_nothing(self) -> None:
        # Windows is covered by test_service_windows.py; this pins the fallback
        # for platforms SeaMem has no native service integration for.
        with mock.patch.dict(os.environ, {'SEAMEM_SERVICE_PLATFORM': 'plan9'}), \
                self.mock_commands() as run:
            result = service.install_service(self.cfg, self.plugin, apply=True)
        self.assertFalse(result['supported'])
        self.assertFalse(result['applied'])
        self.assertIsNone(result['path'])
        self.assertIn('not supported', result['detail'])
        self.assertFalse((self.home / 'Library').exists())
        self.assertEqual(lifecycle.load().items, [])
        run.assert_not_called()


class LinuxServiceTests(ServiceCase):
    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch.dict(os.environ, {'SEAMEM_SERVICE_PLATFORM': 'linux'})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_apply_writes_unit_and_enables(self) -> None:
        with self.mock_commands() as run:
            result = service.install_service(self.cfg, self.plugin, apply=True)
        path = self.linux_unit()
        self.assertEqual(Path(result['path']), path)
        text = path.read_text(encoding='utf-8')
        self.assertIn(f'ExecStart="{os.path.realpath(bootstrap.venv_python(self.plugin))}"', text)
        self.assertIn(os.path.realpath(self.plugin / 'bin' / 'seamem-plugin'), text)
        self.assertIn('--project', text)
        self.assertIn('Restart=always', text)
        self.assertIn(f'StandardOutput=append:{Path(self.cfg.state_dir) / "logs"}', text)
        calls = [call.args[0] for call in run.call_args_list]
        self.assertEqual(calls[0], ['systemctl', '--user', 'daemon-reload'])
        self.assertEqual(calls[1], ['systemctl', '--user', 'enable', '--now',
                                    f'seamem-watch-{self.digest}.service'])
        item = next(row for row in lifecycle.load().items if row.role == 'watch-service')
        self.assertEqual((item.mode, item.path), ('service', str(path)))

    def test_uninstall_disables_and_removes(self) -> None:
        with self.mock_commands():
            service.install_service(self.cfg, self.plugin, apply=True)
        path = self.linux_unit()
        with self.mock_commands() as run:
            result = service.uninstall_service(self.cfg, self.plugin)
        self.assertEqual(result['action'], 'removed-service')
        self.assertFalse(path.exists())
        calls = [call.args[0] for call in run.call_args_list]
        self.assertEqual(calls[0], ['systemctl', '--user', 'disable', '--now',
                                    f'seamem-watch-{self.digest}.service'])
        self.assertEqual(calls[1], ['systemctl', '--user', 'daemon-reload'])
        self.assertEqual(lifecycle.load().items, [])


class CliServiceTests(ServiceCase):
    def setUp(self) -> None:
        super().setUp()
        boot = mock.patch.object(installer.bootstrap, 'bootstrap',
                                 return_value={'ok': True, 'detail': 'mocked environment'})
        self.bootstrap = boot.start()
        self.addCleanup(boot.stop)

    def test_install_watch_apply_is_full_auto(self) -> None:
        with self.mock_commands() as run:
            result = installer.install('codex', project=str(self.project), watch=True, apply=True)
        path = self.macos_plist()
        self.assertTrue(path.is_file())
        self.assertTrue(result['service']['loaded'])
        self.assertIn('watch service loaded', result['summary'][-1])
        self.assertTrue(any('launchctl' in call.args[0][0] for call in run.call_args_list))
        self.assertTrue(any(row.role == 'watch-service' for row in lifecycle.load().items))

    def test_install_watch_without_apply_prepares_the_sandbox(self) -> None:
        with self.mock_commands() as run:
            result = installer.install('codex', project=str(self.project), watch=True)
        path = Path(result['service']['path'])
        self.assertTrue(path.is_file())
        self.assertIn(str(self.state / 'sandbox' / 'codex'), str(path))
        self.assertFalse(self.macos_plist().exists())
        self.assertIn('rerun with --apply', result['summary'][-1])
        self.assertFalse(any(row.role == 'watch-service' for row in lifecycle.load().items))
        run.assert_not_called()

    def test_default_install_has_no_service(self) -> None:
        with self.mock_commands() as run:
            result = installer.install('codex', project=str(self.project))
        self.assertIsNone(result['service'])
        self.assertFalse(self.macos_plist().exists())
        self.assertEqual(result['summary'][-1], 'auto-ingest: seamem-plugin watch --harness codex')
        run.assert_not_called()

    def test_bootstrap_failure_blocks_every_write(self) -> None:
        self.bootstrap.return_value = {'ok': False, 'detail': bootstrap.uv_missing_detail()}
        with self.mock_commands() as run:
            with self.assertRaises(RuntimeError):
                installer.install('codex', project=str(self.project), watch=True, apply=True)
        self.assertFalse((self.home / '.codex').exists())
        self.assertFalse(self.macos_plist().exists())
        self.assertEqual(lifecycle.load().items, [])
        run.assert_not_called()

    def test_watch_is_codex_only(self) -> None:
        with self.assertRaises(ValueError):
            installer.install('claude-code', project=str(self.project), watch=True)

    def test_cli_uninstall_removes_the_service(self) -> None:
        with self.mock_commands():
            self.run_cli('install', 'codex', '--watch', '--apply', '--project', str(self.project))
        self.assertTrue(self.macos_plist().is_file())
        with self.mock_commands() as run:
            code, out, _ = self.run_cli('uninstall', 'codex')
        self.assertEqual(code, 0)
        self.assertFalse(self.macos_plist().exists())
        self.assertIn('"service"', out)
        calls = [call.args[0] for call in run.call_args_list]
        self.assertTrue(any(call[:2] == ['launchctl', 'bootout'] for call in calls))
        self.assertFalse(any(row.role == 'watch-service' for row in lifecycle.load().items))


if __name__ == '__main__':
    unittest.main()
