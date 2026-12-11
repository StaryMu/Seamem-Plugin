"""DSH install tests: sandbox, YAML apply/backup, uninstall, service, doctor."""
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

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import (cli, config, dsh_install, install as installer,  # noqa: E402
                           lifecycle, service)


def resolved(path: str | Path) -> str:
    return os.path.realpath(os.fspath(path))


def _completed() -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout='ok', stderr='')


class DshInstallCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / 'home'
        self.state = self.tmp / 'state'
        self.project = self.tmp / 'project'
        self.dsh_home = self.tmp / 'dsh'
        self.plugin = self.tmp / 'plugin'
        self.home.mkdir()
        self.project.mkdir()
        for folder in (self.plugin / '.claude-plugin', self.plugin / 'bin',
                       self.plugin / '.venv' / 'bin'):
            folder.mkdir(parents=True)
        (self.plugin / '.claude-plugin' / 'plugin.json').write_text(
            json.dumps({'name': 'seamem', 'version': '0.3.1'}), encoding='utf-8')
        for name in ('seamem-run', 'seamem-plugin'):
            target = self.plugin / 'bin' / name
            target.write_text('#!/bin/sh\n', encoding='utf-8')
            target.chmod(0o755)
        python = self.plugin / '.venv' / 'bin' / 'python'
        python.write_text('#!/bin/sh\n', encoding='utf-8')
        python.chmod(0o755)
        environment = {
            'HOME': str(self.home), 'USERPROFILE': str(self.home),
            'SEAMEM_HOME': str(self.state), 'SEAMEM_PLUGIN_ROOT': str(self.plugin),
            'DSH_HOME': str(self.dsh_home), 'CODEX_HOME': str(self.home / '.codex'),
            'SEAMEM_SERVICE_PLATFORM': 'darwin',
        }
        patcher = mock.patch.dict(os.environ, environment, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        boot = mock.patch.object(installer.bootstrap, 'bootstrap',
                                 return_value={'ok': True, 'detail': 'mocked'})
        self.bootstrap = boot.start()
        self.addCleanup(boot.stop)

    @property
    def config_path(self) -> Path:
        return self.dsh_home / 'profiles' / 'desktop' / 'cordis.patch.yml'

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def seed_config(self, text: str) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(text, encoding='utf-8')

    def mock_commands(self):
        return mock.patch.object(service.subprocess, 'run', return_value=_completed())

    def entry(self) -> dict:
        values = yaml.safe_load(self.config_path.read_text(encoding='utf-8'))
        return next(item for item in values if item.get('id') == 'mcp-seamem')


class SandboxTests(DshInstallCase):
    def test_sandbox_writes_a_yaml_list_and_reports_merge_path(self) -> None:
        result = installer.install('dsh', no_apply=True, project=str(self.project))
        patch = Path(result['dest']) / 'seamem-dsh.patch.yml'
        self.assertTrue(patch.is_file())
        values = yaml.safe_load(patch.read_text(encoding='utf-8'))
        self.assertIsInstance(values, list)
        entry = values[0]
        self.assertEqual(entry['id'], 'mcp-seamem')
        self.assertEqual(entry['name'], '@deepseek-ai/dsh-mcp-client')
        self.assertEqual(entry['config']['command'], str(self.plugin / 'bin' / 'seamem-run'))
        self.assertEqual(entry['config']['cwd'], resolved(self.project))
        self.assertEqual(entry['config']['env'],
                         {'SEAMEM_PROJECT': resolved(self.project), 'SEAMEM_HARNESS': 'dsh'})
        self.assertFalse(entry['config']['failOnStartupError'])
        self.assertIn(str(self.config_path), result['summary'][0])
        self.assertIn('no live harness config was modified', result['summary'][1])
        self.assertFalse(self.dsh_home.exists())
        self.assertTrue(all(resolved(row['path']).startswith(resolved(self.tmp))
                            for row in result['plan']))


class ApplyTests(DshInstallCase):
    def test_apply_appends_after_existing_entries_with_backup(self) -> None:
        original = '- id: mcp-other\n  name: other-server\n'
        self.seed_config(original)
        result = installer.install('dsh', project=str(self.project))
        text = self.config_path.read_text(encoding='utf-8')
        values = yaml.safe_load(text)
        self.assertEqual([item['id'] for item in values], ['mcp-other', 'mcp-seamem'])
        self.assertEqual(values[0]['name'], 'other-server')
        self.assertIn(dsh_install.DSH_START, text)
        self.assertIn(dsh_install.DSH_END, text)
        backups = list(self.config_path.parent.glob('cordis.patch.yml.*.bak'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding='utf-8'), original)
        self.assertIn('backup:', result['summary'][0])
        item = next(row for row in lifecycle.load().items if row.role == 'live-config')
        self.assertEqual((item.harness, item.mode, item.created), ('dsh', 'block', False))
        self.assertEqual(item.marker, {'start': dsh_install.DSH_START,
                                       'end': dsh_install.DSH_END})
        self.assertEqual(self.entry()['config']['cwd'], resolved(self.project))

    def test_apply_creates_a_yaml_list_when_the_file_is_missing(self) -> None:
        result = installer.install('dsh', project=str(self.project))
        self.assertTrue(self.config_path.is_file())
        text = self.config_path.read_text(encoding='utf-8')
        self.assertIn('create', result['summary'][0])
        self.assertEqual([item['id'] for item in yaml.safe_load(text)], ['mcp-seamem'])
        item = next(row for row in lifecycle.load().items if row.role == 'live-config')
        self.assertTrue(item.created)
        self.assertIsNone(item.backup)

    def test_duplicate_entries_are_left_untouched(self) -> None:
        original = '- id: mcp-seamem\n  name: user-owned\n'
        self.seed_config(original)
        result = installer.install('dsh', project=str(self.project))
        self.assertEqual(self.config_path.read_text(encoding='utf-8'), original)
        self.assertIn('already present', result['summary'][0])
        self.assertNotIn(dsh_install.DSH_START,
                         self.config_path.read_text(encoding='utf-8'))
        self.assertFalse(list(self.config_path.parent.glob('cordis.patch.yml.*.bak')))

    def test_failed_validation_restores_the_backup_and_raises(self) -> None:
        original = '- id: mcp-other\n  name: other-server\n'
        self.seed_config(original)
        boom = yaml.YAMLError('boom')
        with mock.patch.object(dsh_install.yaml, 'safe_load',
                               side_effect=[[{'id': 'mcp-other'}], boom]):
            with self.assertRaises(ValueError) as caught:
                installer.install('dsh', project=str(self.project))
        self.assertIn('failed YAML validation', str(caught.exception))
        self.assertEqual(self.config_path.read_text(encoding='utf-8'), original)
        backups = list(self.config_path.parent.glob('cordis.patch.yml.*.bak'))
        self.assertEqual(backups[0].read_text(encoding='utf-8'), original)


class PluginPackageTests(DshInstallCase):
    def seed_profile(self) -> None:
        package = self.plugin / 'dsh-plugin'
        package.mkdir()
        (package / 'index.mjs').write_text('export const name = "seamem";\n', encoding='utf-8')
        profile = self.dsh_home / 'profiles' / 'desktop'
        profile.mkdir(parents=True)
        (profile / 'package.json').write_text(json.dumps({
            'name': 'dsh-profile-desktop', 'private': True, 'dependencies': {},
            'dsh': {'profile': {'bundles': ['@deepseek-ai/dsh-base']}},
        }), encoding='utf-8')

    def test_live_install_registers_the_cordis_plugin_and_its_config(self) -> None:
        self.seed_profile()
        with mock.patch.object(dsh_install, 'find_dsh_binary', return_value='/usr/bin/dsh'), \
                mock.patch.object(dsh_install.subprocess, 'run', return_value=_completed()) as run:
            result = installer.install('dsh', project=str(self.project))
        commands = [call.args[0] for call in run.call_args_list]
        self.assertTrue(any(command[:4] == ['/usr/bin/dsh', 'plugin', '--profile', 'desktop']
                            and command[4] == 'add' for command in commands))
        values = yaml.safe_load(self.config_path.read_text(encoding='utf-8'))
        self.assertEqual([item['id'] for item in values], ['mcp-seamem', 'seamem-dsh-memory'])
        self.assertEqual(values[1]['config']['project'], resolved(self.project))
        self.assertEqual(values[1]['config']['command'], str(self.plugin / 'bin' / 'seamem-run'))
        self.assertIn('installed', result['summary'][0])

    def test_install_replaces_an_empty_patch_list(self) -> None:
        self.seed_config('# comment\n[]\n')
        installer.install('dsh', project=str(self.project))
        text = self.config_path.read_text(encoding='utf-8')
        self.assertNotIn('[]', text)
        self.assertTrue(text.startswith('# comment\n'))
        self.assertEqual([item['id'] for item in yaml.safe_load(text)], ['mcp-seamem'])

    def test_uninstall_removes_both_managed_blocks(self) -> None:
        self.seed_profile()
        with mock.patch.object(dsh_install, 'find_dsh_binary', return_value='/usr/bin/dsh'), \
                mock.patch.object(dsh_install.subprocess, 'run', return_value=_completed()):
            installer.install('dsh', project=str(self.project))
        self.assertEqual([item['id'] for item in yaml.safe_load(
            self.config_path.read_text(encoding='utf-8'))], ['mcp-seamem', 'seamem-dsh-memory'])
        with mock.patch.object(dsh_install, 'find_dsh_binary', return_value='/usr/bin/dsh'), \
                mock.patch.object(dsh_install.subprocess, 'run', return_value=_completed()):
            code, out, _ = self.run_cli('uninstall', 'dsh')
        self.assertEqual(code, 0)
        text = self.config_path.read_text(encoding='utf-8')
        self.assertNotIn('mcp-seamem', text)
        self.assertNotIn('seamem-dsh-memory', text)
        self.assertIn(yaml.safe_load(text), (None, []))

    def test_uninstall_removes_the_cordis_package(self) -> None:
        self.seed_profile()
        profile = self.dsh_home / 'profiles' / 'desktop'
        (profile / 'package.json').write_text(json.dumps({
            'name': 'dsh-profile-desktop', 'private': True,
            'dependencies': {'@seamem/dsh-plugin': 'link:/tmp/plugin'},
        }), encoding='utf-8')
        with mock.patch.object(dsh_install, 'find_dsh_binary', return_value='/usr/bin/dsh'), \
                mock.patch.object(dsh_install.subprocess, 'run', return_value=_completed()) as run:
            code, out, _ = self.run_cli('uninstall', 'dsh')
        self.assertEqual(code, 0)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertIn(['/usr/bin/dsh', 'plugin', '--profile', 'desktop', 'remove',
                       '@seamem/dsh-plugin'], commands)
        self.assertIn('"dsh"', out)


class UninstallTests(DshInstallCase):
    def test_uninstall_removes_only_the_marked_block(self) -> None:
        self.seed_config('- id: mcp-other\n  name: other-server\n')
        installer.install('dsh', project=str(self.project))
        code, out, _ = self.run_cli('uninstall', 'dsh')
        self.assertEqual(code, 0)
        self.assertIn('removed-block', out)
        text = self.config_path.read_text(encoding='utf-8')
        self.assertTrue(self.config_path.is_file())
        self.assertEqual(yaml.safe_load(text), [{'id': 'mcp-other', 'name': 'other-server'}])
        self.assertNotIn(dsh_install.DSH_START, text)
        backups = list(self.config_path.parent.glob('cordis.patch.yml.*.bak'))
        self.assertTrue(any('mcp-seamem' in row.read_text(encoding='utf-8') for row in backups))
        self.assertFalse([item for item in lifecycle.load().items if item.harness == 'dsh'])

    def test_uninstall_restores_text_without_a_trailing_newline(self) -> None:
        original = '- id: mcp-other\n  name: other-server'
        self.seed_config(original)
        installer.install('dsh', project=str(self.project))
        self.assertTrue(self.config_path.read_text(encoding='utf-8').startswith(original + '\n'))
        lifecycle.uninstall('dsh')
        self.assertEqual(self.config_path.read_text(encoding='utf-8'), original)

    def test_uninstall_leaves_unrelated_neighbours_byte_exact(self) -> None:
        self.seed_config('- id: first\n  name: one\n')
        installer.install('dsh', project=str(self.project))
        with self.config_path.open('a', encoding='utf-8') as stream:
            stream.write('- id: last\n  name: two\n')
        lifecycle.uninstall('dsh')
        values = yaml.safe_load(self.config_path.read_text(encoding='utf-8'))
        self.assertEqual(values, [{'id': 'first', 'name': 'one'},
                                  {'id': 'last', 'name': 'two'}])


class ServiceTests(DshInstallCase):
    def test_watch_apply_loads_a_dsh_specific_launch_agent(self) -> None:
        with self.mock_commands() as run:
            result = installer.install('dsh', project=str(self.project),
                                       watch=True, apply=True)
        cfg = config.load(str(self.project), 'dsh')
        digest = service._digest(cfg, 'dsh')
        path = self.home / 'Library' / 'LaunchAgents' / f'com.seamem.watch.{digest}.plist'
        self.assertTrue(path.is_file())
        self.assertNotEqual(digest, config.project_id(self.project))
        payload = plistlib.loads(path.read_bytes())
        self.assertEqual(payload['Label'], f'com.seamem.watch.{digest}')
        self.assertIn('dsh', payload['ProgramArguments'])
        self.assertIn('watch', payload['ProgramArguments'])
        self.assertEqual(result['service']['command'], payload['ProgramArguments'])
        self.assertTrue(result['service']['applied'])
        self.assertTrue(result['service']['loaded'])
        self.assertIn('watch service loaded', result['summary'][-1])
        self.assertTrue(any(call.args[0][:2] == ['launchctl', 'bootstrap']
                            for call in run.call_args_list))
        item = next(row for row in lifecycle.load().items if row.role == 'watch-service')
        self.assertEqual((item.harness, item.path), ('dsh', str(path)))

    def test_watch_without_apply_prepares_a_dsh_sandbox_unit(self) -> None:
        with self.mock_commands() as run:
            result = installer.install('dsh', project=str(self.project), watch=True)
        path = Path(result['service']['path'])
        self.assertTrue(path.is_file())
        self.assertIn(os.path.join('sandbox', 'dsh'), str(path))
        self.assertFalse((self.home / 'Library').exists())
        self.assertIn('rerun with --apply', result['summary'][-1])
        run.assert_not_called()

    def test_linux_unit_name_includes_the_harness_hash(self) -> None:
        with mock.patch.dict(os.environ, {'SEAMEM_SERVICE_PLATFORM': 'linux'}), \
                self.mock_commands():
            result = installer.install('dsh', project=str(self.project),
                                       watch=True, apply=True)
        cfg = config.load(str(self.project), 'dsh')
        digest = service._digest(cfg, 'dsh')
        path = self.home / '.config' / 'systemd' / 'user' / f'seamem-watch-{digest}.service'
        self.assertTrue(path.is_file())
        self.assertEqual(Path(result['service']['path']), path)
        text = path.read_text(encoding='utf-8')
        self.assertIn('"--harness" "dsh"', text)
        self.assertIn('Description=SeaMem dsh ingest watcher', text)
        self.assertNotEqual(digest, config.project_id(self.project))


class DoctorTests(DshInstallCase):
    def test_doctor_reports_the_dsh_config_path(self) -> None:
        installer.install('dsh', project=str(self.project))
        code, out, _ = self.run_cli('doctor', '--harness', 'dsh', '--json',
                                    '--project', str(self.project))
        report = json.loads(out)
        self.assertEqual(report['harness'], 'dsh')
        self.assertEqual(report['harness_config'], str(self.config_path))
        self.assertTrue(report['checks']['dsh_config']['ok'])
        self.assertEqual(report['checks']['dsh_config']['path'], str(self.config_path))
        self.assertIn(code, (0, 1))
        self.assertEqual(resolved(Path.home()), resolved(self.home))


if __name__ == '__main__':
    unittest.main()
