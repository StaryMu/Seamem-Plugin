"""Native Windows watch-service tests: Task Scheduler argv, lifecycle and uninstall.

Every ``schtasks`` call is mocked through ``subprocess.run``; no real Task
Scheduler is touched and no Windows host is required.  The fixture deliberately
uses spaces and Chinese characters in both the plugin and project paths so the
command-line quoting is exercised.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import (bootstrap, cli, config, dsh_install,  # noqa: E402
                           install as installer, lifecycle, platform_commands, service)


def _completed(code: int = 0, stdout: str = '', stderr: str = '') -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=code, stdout=stdout, stderr=stderr)


class WindowsServiceCase(unittest.TestCase):
    """Temp HOME/state plus a plugin checkout whose paths contain spaces/Unicode."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / 'home'
        self.state = self.tmp / 'state'
        self.project = self.tmp / 'My Project 项目'
        self.plugin = self.tmp / 'My Plugin 插件'
        self.home.mkdir()
        self.project.mkdir()
        (self.plugin / '.claude-plugin').mkdir(parents=True)
        (self.plugin / '.claude-plugin' / 'plugin.json').write_text(
            json.dumps({'name': 'seamem', 'version': '0.3.1'}), encoding='utf-8')
        (self.plugin / 'bin').mkdir()
        (self.plugin / 'bin' / 'seamem-plugin').write_text('#!/usr/bin/env python3\n', encoding='utf-8')
        (self.plugin / 'bin' / 'seamem-run').write_text('#!/bin/sh\n', encoding='utf-8')
        (self.plugin / 'bin' / 'seamem-run.cmd').write_text('@echo off\n', encoding='utf-8')
        self.venv_python = bootstrap.venv_python(self.plugin)
        self.venv_python.parent.mkdir(parents=True, exist_ok=True)
        self.venv_python.write_text('#!/bin/sh\n', encoding='utf-8')
        self.venv_python.chmod(0o755)
        environment = {
            'HOME': str(self.home), 'USERPROFILE': str(self.home),
            'SEAMEM_HOME': str(self.state), 'SEAMEM_PLUGIN_ROOT': str(self.plugin),
            'CODEX_HOME': str(self.home / '.codex'), 'SEAMEM_SERVICE_PLATFORM': 'windows',
        }
        patcher = mock.patch.dict(os.environ, environment, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.cfg = config.load(str(self.project), 'codex')
        self.digest = config.project_id(self.project)
        self.name = f'seamem-watch-{self.digest}'
        self.plugin_real = str(self.plugin.resolve())
        self.project_real = str(self.project.resolve())
        self.launcher = str(self.plugin.resolve() / 'bin' / 'seamem-run.cmd')

    def schtasks(self, *, query_code: int = 0, query_xml: str | None = None,
                 end_code: int = 0, create_code: int = 0, create_stdout: str = '',
                 run_code: int = 0, run_stdout: str = '', delete_code: int = 0) -> Any:
        """Patch ``subprocess.run`` with a fake that only answers schtasks verbs."""

        def fake(command, **kwargs):
            argv = list(command)
            verb = argv[1] if len(argv) > 1 else ''
            if verb == '/Query':
                return _completed(query_code, query_xml or '')
            if verb == '/End':
                return _completed(end_code, 'INFO: the task is not running')
            if verb == '/Create':
                return _completed(create_code, create_stdout or 'SUCCESS: created')
            if verb == '/Run':
                return _completed(run_code, run_stdout or 'SUCCESS: ran')
            if verb == '/Delete':
                return _completed(delete_code, 'SUCCESS: deleted')
            raise AssertionError(f'unexpected command: {argv}')

        return mock.patch.object(service.subprocess, 'run', side_effect=fake)

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def install(self, harness: str = 'codex') -> dict[str, Any]:
        cfg = self.cfg if harness == 'codex' else config.load(str(self.project), harness)
        with self.schtasks():
            return service.install_service(cfg, self.plugin, harness=harness, apply=True)


class WatchCommandTests(WindowsServiceCase):
    def test_windows_uses_the_cmd_launcher(self) -> None:
        command = service.watch_command(self.plugin, self.project)
        self.assertEqual(command, [self.launcher, 'watch', '--harness', 'codex',
                                   '--interval', '5', '--project', self.project_real])
        self.assertTrue(command[0].endswith('seamem-run.cmd'))
        self.assertIn('windows', service.SUPPORTED)

    def test_windows_launcher_comes_from_platform_commands(self) -> None:
        resolved = self.plugin.resolve()
        with mock.patch.object(platform_commands, 'is_windows', return_value=True):
            launcher = platform_commands.launcher_path(resolved)
            self.assertEqual(launcher.name, 'seamem-run.cmd')
            self.assertEqual(str(launcher), self.launcher)
        self.assertEqual(service.watch_command(self.plugin, self.project)[0], self.launcher)

    def test_posix_command_arrays_are_unchanged(self) -> None:
        resolved = self.plugin.resolve()
        for system in ('darwin', 'linux'):
            with self.subTest(system=system), mock.patch.dict(
                    os.environ, {'SEAMEM_SERVICE_PLATFORM': system}), \
                    mock.patch.object(platform_commands, 'is_windows', return_value=False):
                expected = [str(platform_commands.venv_python(resolved)),
                            str(platform_commands.plugin_path(resolved)),
                            'watch', '--harness', 'codex', '--interval', '5',
                            '--project', self.project_real]
                self.assertEqual(service.watch_command(self.plugin, self.project), expected)

    def test_task_name_is_stable_and_project_specific(self) -> None:
        self.assertEqual(service.task_name(self.cfg), self.name)
        self.assertEqual(service.task_name(self.cfg), self.name)
        self.assertTrue(self.name.startswith('seamem-watch-'))
        other = config.load(str(self.tmp / 'Other Project 另一个项目'), 'codex')
        self.assertNotEqual(service.task_name(other), self.name)
        dsh = config.load(str(self.project), 'dsh')
        self.assertEqual(service.task_name(dsh, 'dsh'),
                         f'seamem-watch-{service._digest(dsh, "dsh")}')
        self.assertNotEqual(service.task_name(dsh, 'dsh'), self.name)

    def test_service_path_returns_the_task_name(self) -> None:
        self.assertEqual(service.service_path(self.cfg), Path(self.name))


class PlatformCommandIntegrationTests(WindowsServiceCase):
    def test_dsh_config_uses_the_platform_launcher(self) -> None:
        with mock.patch.object(platform_commands, 'is_windows', return_value=True):
            windows_payload = dsh_install.dsh_payload(self.plugin, self.project_real)
            windows_block = dsh_install.dsh_block(self.plugin, self.project_real)
            windows_plugin = dsh_install.dsh_plugin_block(self.plugin, self.project_real)
        windows_launcher = str(self.plugin / 'bin' / 'seamem-run.cmd')
        self.assertEqual(windows_payload['config']['command'], windows_launcher)
        encoded = json.dumps(windows_launcher, ensure_ascii=False)
        self.assertIn(encoded, windows_block)
        self.assertIn(encoded, windows_plugin)
        with mock.patch.object(platform_commands, 'is_windows', return_value=False):
            posix_payload = dsh_install.dsh_payload(self.plugin, self.project_real)
        self.assertEqual(posix_payload['config']['command'],
                         str(self.plugin / 'bin' / 'seamem-run'))


class WindowsInstallTests(WindowsServiceCase):
    def test_apply_creates_logon_task_with_exact_quoted_command(self) -> None:
        with self.schtasks() as run:
            result = service.install_service(self.cfg, self.plugin, apply=True)
        self.assertTrue(result['supported'])
        self.assertTrue(result['applied'])
        self.assertTrue(result['loaded'])
        self.assertEqual(result['platform'], 'windows')
        self.assertEqual(result['path'], self.name)
        self.assertEqual(result['name'], self.name)
        self.assertEqual(result['command'], [self.launcher, 'watch', '--harness', 'codex',
                                             '--interval', '5', '--project', self.project_real])
        task_line = (f'"{self.launcher}" watch --harness codex --interval 5 '
                     f'--project "{self.project_real}"')
        self.assertEqual([call.args[0] for call in run.call_args_list], [
            ['schtasks', '/End', '/TN', self.name],
            ['schtasks', '/Create', '/TN', self.name, '/TR', task_line,
             '/SC', 'ONLOGON', '/RL', 'LIMITED', '/F'],
            ['schtasks', '/Run', '/TN', self.name],
        ])
        item = next(row for row in lifecycle.load().items if row.role == 'watch-service')
        self.assertEqual((item.harness, item.mode, item.applied, item.path),
                         ('codex', 'service', True, self.name))
        self.assertEqual(item.marker, {'kind': 'schtasks', 'label': self.name})
        self.assertFalse((self.home / 'Library').exists())
        self.assertFalse((self.home / '.config' / 'systemd').exists())

    def test_reinstall_is_idempotent_and_keeps_one_ledger_item(self) -> None:
        with self.schtasks():
            first = service.install_service(self.cfg, self.plugin, apply=True)
        with self.schtasks() as run:
            second = service.install_service(self.cfg, self.plugin, apply=True)
        self.assertTrue(first['applied'])
        self.assertTrue(second['applied'])
        creates = [call.args[0] for call in run.call_args_list if call.args[0][1] == '/Create']
        self.assertEqual(len(creates), 1)
        self.assertIn('/F', creates[0])
        items = [row for row in lifecycle.load().items if row.role == 'watch-service']
        self.assertEqual(len(items), 1)

    def test_dry_run_plans_without_calling_schtasks(self) -> None:
        with self.schtasks() as run:
            result = service.install_service(self.cfg, self.plugin, apply=True, dry_run=True)
        self.assertTrue(result['dry_run'])
        self.assertFalse(result['applied'])
        self.assertEqual(result['path'], self.name)
        self.assertTrue(any('/Create' in command for command in result['commands']))
        run.assert_not_called()
        self.assertEqual(lifecycle.load().items, [])

    def test_sandbox_writes_a_runnable_cmd_plan_under_dest(self) -> None:
        dest = self.tmp / 'sandbox with space 沙盒'
        with self.schtasks() as run:
            result = service.install_service(self.cfg, self.plugin, apply=False, dest=dest)
        path = dest / f'{self.name}.cmd'
        self.assertEqual(Path(result['path']), path)
        self.assertFalse(result['applied'])
        body = path.read_text(encoding='utf-8')
        self.assertIn('schtasks /Create', body)
        # The batch line carries the launcher and project inside the quoted /TR
        # argument; inner quotes use the CRT \" form that schtasks parses.
        self.assertIn(self.launcher, body)
        self.assertIn(self.project_real, body)
        self.assertIn('/TR "', body)
        self.assertIn(self.name, body)
        run.assert_not_called()
        self.assertEqual(lifecycle.load().items, [])

    def test_missing_venv_refuses_live_install(self) -> None:
        self.venv_python.unlink()
        with self.schtasks() as run:
            result = service.install_service(self.cfg, self.plugin, apply=True)
        self.assertFalse(result['applied'])
        self.assertIsNone(result['path'])
        self.assertIn('bootstrap', result['detail'])
        run.assert_not_called()
        self.assertEqual(lifecycle.load().items, [])

    def test_create_failure_writes_no_ledger_item(self) -> None:
        with self.schtasks(create_code=1, create_stdout='ERROR: Access is denied.'):
            result = service.install_service(self.cfg, self.plugin, apply=True)
        self.assertFalse(result['applied'])
        self.assertFalse(result['loaded'])
        self.assertIsNone(result['path'])
        self.assertIn('failed', result['detail'])
        self.assertEqual(lifecycle.load().items, [])

    def test_start_failure_still_records_the_task_for_uninstall(self) -> None:
        with self.schtasks(run_code=1, run_stdout='ERROR: The task is not responding.'):
            result = service.install_service(self.cfg, self.plugin, apply=True)
        self.assertTrue(result['applied'])
        self.assertFalse(result['loaded'])
        self.assertIn('start failed', result['detail'])
        self.assertTrue(any(row.path == self.name for row in lifecycle.load().items))

    def test_already_running_counts_as_loaded(self) -> None:
        with self.schtasks(run_code=1, run_stdout='ERROR: The task is currently running.'):
            result = service.install_service(self.cfg, self.plugin, apply=True)
        self.assertTrue(result['loaded'])


class WindowsUninstallTests(WindowsServiceCase):
    def test_uninstall_deletes_only_our_task(self) -> None:
        self.install()
        xml = (f'<Task><RegistrationInfo><URI>\\{self.name}</URI></RegistrationInfo>'
               f'<Actions><Exec><Command>{self.launcher}</Command></Exec></Actions></Task>')
        with self.schtasks(query_code=0, query_xml=xml) as run:
            result = service.uninstall_service(self.cfg, self.plugin)
        self.assertEqual(result['action'], 'removed-service')
        self.assertTrue(result['applied'])
        self.assertEqual(result['path'], self.name)
        self.assertEqual(result['name'], self.name)
        self.assertEqual([call.args[0] for call in run.call_args_list], [
            ['schtasks', '/Query', '/TN', self.name, '/XML'],
            ['schtasks', '/End', '/TN', self.name],
            ['schtasks', '/Delete', '/TN', self.name, '/F'],
        ])
        self.assertEqual(lifecycle.load().items, [])

    def test_uninstall_is_idempotent_for_a_missing_task(self) -> None:
        self.install()
        with self.schtasks(query_code=1, query_xml='ERROR: cannot find the task') as run:
            first = service.uninstall_service(self.cfg, self.plugin)
        self.assertEqual(first['action'], 'absent')
        self.assertFalse(first['applied'])
        self.assertEqual([call.args[0][1] for call in run.call_args_list], ['/Query'])
        with self.schtasks(query_code=1) as run:
            second = service.uninstall_service(self.cfg, self.plugin)
        self.assertEqual(second['action'], 'absent')
        self.assertEqual([call.args[0][1] for call in run.call_args_list], ['/Query'])
        self.assertEqual(lifecycle.load().items, [])

    def test_uninstall_leaves_a_foreign_task_untouched(self) -> None:
        self.install()
        xml = '<Task><Actions><Exec><Command>C:\\foreign.exe</Command></Exec></Actions></Task>'
        with self.schtasks(query_code=0, query_xml=xml) as run:
            result = service.uninstall_service(self.cfg, self.plugin)
        self.assertEqual(result['action'], 'left-untouched')
        self.assertFalse(result['applied'])
        self.assertEqual([call.args[0][1] for call in run.call_args_list], ['/Query'])
        self.assertEqual(lifecycle.load().items, [])

    def test_uninstall_delete_failure_is_not_reported_as_success(self) -> None:
        self.install()
        xml = f'<Task><URI>{self.name}</URI></Task>'
        with self.schtasks(query_code=0, query_xml=xml, delete_code=1) as run:
            result = service.uninstall_service(self.cfg, self.plugin)
        self.assertEqual(result['action'], 'remove-failed')
        self.assertFalse(result['applied'])
        self.assertEqual([call.args[0][1] for call in run.call_args_list],
                         ['/Query', '/End', '/Delete'])

    def test_uninstall_recorded_infers_schtasks_from_the_task_name(self) -> None:
        self.install()
        ledger = lifecycle.load()
        ledger.items[0].marker = None
        ledger.updated_at = lifecycle.now()
        lifecycle.save(ledger)
        with self.schtasks(query_code=0,
                           query_xml=f'<Task><URI>{self.name}</URI></Task>') as run:
            result = service.uninstall_recorded('codex')
        self.assertEqual(result['removed'], [self.name])
        self.assertTrue(any(call.args[0][1] == '/Delete' for call in run.call_args_list))
        self.assertEqual(lifecycle.load().items, [])

    def test_uninstall_dry_run_plans_without_calling_schtasks(self) -> None:
        self.install()
        with self.schtasks() as run:
            result = service.uninstall_service(self.cfg, self.plugin, dry_run=True)
        self.assertEqual(result['action'], 'remove-task')
        self.assertFalse(result['applied'])
        self.assertEqual([command[1] for command in result['commands']], ['/End', '/Delete'])
        run.assert_not_called()
        self.assertEqual(len(lifecycle.load().items), 1)

    def test_uninstall_recorded_handles_windows_tasks_for_every_harness(self) -> None:
        for harness in ('codex', 'dsh', 'claude-code'):
            with self.subTest(harness=harness):
                cfg = config.load(str(self.project), harness)
                name = service.task_name(cfg, harness)
                with self.schtasks():
                    service.install_service(cfg, self.plugin, harness=harness, apply=True)
                with self.schtasks(query_code=0, query_xml=f'<Task><URI>{name}</URI></Task>') as run:
                    result = service.uninstall_recorded(harness)
                self.assertEqual(result['removed'], [name])
                deletes = [call.args[0] for call in run.call_args_list
                           if call.args[0][1] == '/Delete']
                self.assertEqual(deletes, [['schtasks', '/Delete', '/TN', name, '/F']])
                self.assertEqual(lifecycle.load().items, [])

    def test_cli_uninstall_removes_windows_tasks_for_every_harness(self) -> None:
        with mock.patch.object(installer, '_codex_binary', return_value=None), \
                mock.patch.object(dsh_install, 'find_dsh_binary', return_value=None):
            for harness in ('codex', 'dsh', 'claude-code'):
                with self.subTest(harness=harness):
                    cfg = config.load(str(self.project), harness)
                    name = service.task_name(cfg, harness)
                    with self.schtasks():
                        service.install_service(cfg, self.plugin, harness=harness, apply=True)
                    with self.schtasks(query_code=0,
                                       query_xml=f'<Task><URI>{name}</URI></Task>') as run:
                        code, out, err = self.run_cli('uninstall', harness)
                    self.assertEqual(code, 0, err)
                    deletes = [call.args[0] for call in run.call_args_list
                               if call.args[0][1] == '/Delete']
                    self.assertEqual(deletes, [['schtasks', '/Delete', '/TN', name, '/F']])
                    payload = json.loads(out)
                    self.assertEqual(payload['service']['removed'], [name])
                    self.assertEqual(lifecycle.load().items, [])


if __name__ == '__main__':
    unittest.main()
