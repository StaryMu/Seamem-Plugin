"""One-shot installer tests: every write stays inside a temp HOME/SEAMEM_HOME."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import bootstrap, cli, config, install as installer, lifecycle  # noqa: E402


def resolved(path: str | Path) -> str:
    """Absolute path with symlinks resolved (macOS /tmp -> /private/tmp)."""
    return os.path.realpath(os.fspath(path))


class SandboxCase(unittest.TestCase):
    """Shared temp HOME plus a mocked bootstrap (never download in tests)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / 'home'
        self.state = self.tmp / 'state'
        self.project = self.tmp / 'project'
        self.fake_root = self.tmp / 'fake-plugin'
        self.home.mkdir()
        self.project.mkdir()
        (self.fake_root / '.claude-plugin').mkdir(parents=True)
        (self.fake_root / '.claude-plugin' / 'plugin.json').write_text(
            json.dumps({'name': 'seamem', 'version': '0.2.0'}), encoding='utf-8')
        (self.fake_root / 'bin').mkdir()
        (self.fake_root / 'bin' / 'seamem-run').write_text('#!/bin/sh\n', encoding='utf-8')
        (self.fake_root / 'requirements.txt').write_text('', encoding='utf-8')
        environment = {
            'HOME': str(self.home), 'USERPROFILE': str(self.home),
            'SEAMEM_HOME': str(self.state), 'SEAMEM_PLUGIN_ROOT': str(self.fake_root),
            'CODEX_HOME': str(self.home / '.codex'),
        }
        patcher = mock.patch.dict(os.environ, environment, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for key in ('SEAMEM_ENGINE_ROOT', 'SEAMEM_HOOK_PROFILE', 'SEAMEM_DISABLED_HOOKS'):
            os.environ.pop(key, None)
        boot = mock.patch.object(installer.bootstrap, 'bootstrap',
                                 return_value={'ok': True, 'detail': 'mocked environment'})
        self.bootstrap = boot.start()
        self.addCleanup(boot.stop)

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def project_config(self) -> Path:
        return Path(config.state_dir_for(self.project)) / 'config.json'

    def assert_inside_temp(self, paths: list[str]) -> None:
        root = resolved(self.tmp)
        for path in paths:
            target = resolved(path)
            self.assertTrue(target == root or Path(root) in Path(target).parents,
                            f'{path} escaped {self.tmp}')

    def assert_no_production(self, result: dict) -> None:
        # HOME is redirected to the temp home in setUp, so the only safe target
        # is the temp sandbox. Compare resolved paths: on macOS TMPDIR may live
        # behind a symlink, and an unresolved prefix check would be wrong.
        root = resolved(self.tmp)
        for row in result.get('plan', []):
            target = resolved(row['path'])
            self.assertTrue(target == root or Path(root) in Path(target).parents,
                            f'{row["path"]} escaped the sandbox {self.tmp}')
        self.assertEqual(resolved(Path.home()), resolved(self.home))


class OneShotTests(SandboxCase):
    def test_bare_claude_code_one_shot(self) -> None:
        settings = self.home / '.claude' / 'settings.json'
        settings.parent.mkdir(parents=True)
        settings.write_text('{"keep": 1}\n', encoding='utf-8')
        result = installer.install('claude-code', project=str(self.project))
        self.assertTrue(result['applied'])
        self.assertTrue(result['live'])
        self.assertEqual(settings.read_text(encoding='utf-8'), '{"keep": 1}\n')
        link = self.home / '.claude' / 'skills' / 'seamem'
        self.assertTrue(link.is_symlink())
        self.assertEqual(Path(os.path.realpath(link)), Path(os.path.realpath(self.fake_root)))
        self.assertTrue(json.loads(self.project_config().read_text(encoding='utf-8'))['enabled'])
        item = next(row for row in lifecycle.load().items if row.role == 'skill-link')
        self.assertEqual((item.mode, item.applied), ('symlink', True))
        self.assertEqual(len(result['summary']), 3)
        self.assertIn('uninstall claude-code', result['summary'][2])
        self.assertIn('restart Claude Code', result['summary'][1])
        self.bootstrap.assert_called_once()
        self.assert_inside_temp(result['written'])
        self.assert_no_production(result)

    def test_live_install_sets_the_global_auto_enable_default(self) -> None:
        self.assertFalse(config.auto_enable_new_projects())
        installer.install('codex', project=str(self.project))
        self.assertTrue(config.auto_enable_new_projects())
        self.assertTrue(config.settings_path().is_file())

    def test_explicit_auto_enable_off_survives_install(self) -> None:
        config.set_auto_enable(False)
        installer.install('codex', project=str(self.project))
        self.assertFalse(config.auto_enable_new_projects())

    def test_bare_codex_one_shot(self) -> None:
        result = installer.install('codex', project=str(self.project))
        config_path = self.home / '.codex' / 'config.toml'
        self.assertIn('[mcp_servers.seamem]', config_path.read_text(encoding='utf-8'))
        self.assertTrue(list((self.home / '.codex').glob('config.toml.*.bak')))
        self.assertTrue(json.loads(self.project_config().read_text(encoding='utf-8'))['enabled'])
        item = next(row for row in lifecycle.load().items if row.role == 'live-config')
        self.assertEqual((item.mode, item.applied), ('block', True))
        self.assertIsNotNone(item.marker)
        self.assertEqual(len(result['summary']), 4)
        self.assertIn('restart Codex', result['summary'][1])
        self.assertIn('uninstall codex', result['summary'][2])
        self.assertEqual(result['summary'][3],
                         'auto-ingest: seamem-plugin watch --harness codex')
        self.bootstrap.assert_called_once()

    def test_auto_enable_cli_roundtrip(self) -> None:
        for state, expected in (('on', True), ('off', False), ('status', False)):
            code, out, _ = self.run_cli('auto-enable', state)
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(payload['auto_enable_new_projects'], expected)
            self.assertEqual(config.auto_enable_new_projects(), expected)

    def test_bare_install_defaults_to_the_cwd_project(self) -> None:
        previous = os.getcwd()
        os.chdir(self.project)
        self.addCleanup(os.chdir, previous)
        result = installer.install('codex')
        self.assertEqual(result['project'], str(self.project.resolve()))
        self.assertTrue(json.loads(self.project_config().read_text(encoding='utf-8'))['enabled'])

    def test_bare_deepseek_one_shot(self) -> None:
        result = installer.install('deepseek', project=str(self.project))
        snippet = self.state / 'sandbox' / 'deepseek' / 'deepseek.json'
        self.assertTrue(snippet.is_file())
        self.assertEqual(json.loads(snippet.read_text(encoding='utf-8'))['base_url'],
                         installer.PROXY_BASE_URL)
        self.assertTrue(json.loads(self.project_config().read_text(encoding='utf-8'))['enabled'])
        self.assertIn('proxy --upstream', result['summary'][0])
        self.assertIn('--port 8765', result['summary'][0])
        self.assertFalse((self.home / '.deepseek').exists())
        self.assertFalse((self.home / '.codewhale').exists())

    def test_apply_alias_behaves_like_default(self) -> None:
        result = installer.install('codex', apply=True, project=str(self.project))
        self.assertTrue(result['applied'])
        self.assertTrue((self.home / '.codex' / 'config.toml').is_file())

    def test_no_apply_writes_only_the_sandbox(self) -> None:
        result = installer.install('codex', no_apply=True)
        dest = Path(result['dest'])
        self.assertTrue((dest / 'config.toml').is_file())
        self.assertTrue((dest / 'SEAMEM-AGENTS-SNIPPET.md').is_file())
        self.assertFalse(result['live'])
        self.assertFalse(result['applied'])
        self.assertFalse((self.home / '.codex').exists())
        self.assertFalse(self.project_config().exists())
        self.assertIn('sandbox only', result['summary'][0])
        self.assertIn('auto-ingest: seamem-plugin watch --harness codex', result['summary'])
        self.bootstrap.assert_not_called()

    def test_dry_run_writes_nothing(self) -> None:
        result = installer.install('codex', dry_run=True, project=str(self.project))
        self.assertTrue(result['dry_run'])
        self.assertEqual(result['written'], [])
        self.assertFalse((self.home / '.codex').exists())
        self.assertFalse(self.state.exists())
        self.assertFalse(self.project_config().exists())
        self.bootstrap.assert_not_called()
        actions = {(row['role'], row['action']) for row in result['plan']}
        self.assertIn(('environment', 'bootstrap'), actions)
        self.assertIn(('live-config', 'create'), actions)
        self.assertIn(('project-config', 'create'), actions)

    def test_bootstrap_failure_is_one_actionable_line(self) -> None:
        self.bootstrap.return_value = {'ok': False,
                                       'detail': bootstrap.uv_missing_detail('uv')}
        with self.assertRaises(RuntimeError) as caught:
            installer.install('codex', project=str(self.project))
        self.assertIn('uv is required', str(caught.exception))
        self.assertIn('curl -LsSf https://astral.sh/uv/install.sh | sh', str(caught.exception))
        self.assertNotIn('\n', str(caught.exception))
        self.assertFalse((self.home / '.codex').exists())

    def test_bootstrap_skipped_when_venv_and_tokenizer_exist(self) -> None:
        (self.fake_root / '.venv' / 'bin').mkdir(parents=True)
        (self.fake_root / '.venv' / 'bin' / 'python').write_text('#!/bin/sh\n')
        (self.fake_root / '.cache' / 'tiktoken').mkdir(parents=True)
        (self.fake_root / '.cache' / 'tiktoken' / ('a' * 40)).write_text('blob')
        self.bootstrap.reset_mock()
        installer.install('codex', project=str(self.project))
        self.bootstrap.assert_not_called()

    def test_claude_refuses_a_non_symlink_at_the_skill_path(self) -> None:
        link = self.home / '.claude' / 'skills' / 'seamem'
        link.parent.mkdir(parents=True)
        link.write_text('user data\n', encoding='utf-8')
        with self.assertRaises(RuntimeError) as caught:
            installer.install('claude-code', project=str(self.project))
        self.assertIn('move it away', str(caught.exception))
        self.assertEqual(link.read_text(encoding='utf-8'), 'user data\n')
        self.assertFalse(self.project_config().exists())

    def test_claude_refuses_a_foreign_skill_symlink(self) -> None:
        other = self.tmp / 'other-skill'
        other.mkdir()
        link = self.home / '.claude' / 'skills' / 'seamem'
        link.parent.mkdir(parents=True)
        link.symlink_to(other, target_is_directory=True)
        with self.assertRaises(RuntimeError) as caught:
            installer.install('claude-code', project=str(self.project))
        self.assertIn('points elsewhere', str(caught.exception))
        self.assertEqual(os.readlink(link), str(other))
        self.assertFalse(self.project_config().exists())

    def test_explicit_dest_is_honored_with_no_apply(self) -> None:
        dest = self.tmp / 'custom-sandbox'
        result = installer.install('claude-code', dest=str(dest), no_apply=True)
        self.assertEqual(Path(result['dest']), dest)
        self.assertTrue((dest / 'plugin').exists())
        readme = (dest / 'SEAMEM-README.txt').read_text(encoding='utf-8')
        self.assertIn('NOT enabled', readme)
        self.assertIn('seamem-plugin install claude-code', readme)

    def test_print_agents_snippet_writes_nothing(self) -> None:
        text = installer.agents_snippet(project='/tmp/example')
        self.assertIn('seamem_search', text)
        code, out, _ = self.run_cli('install', 'codex', '--print-agents-snippet', '--project', '/tmp/example')
        self.assertEqual(code, 0)
        self.assertIn('seamem_search', out)
        self.assertFalse(self.state.exists())
        self.assertFalse((self.home / '.codex').exists())
        self.bootstrap.assert_not_called()

    def test_deepseek_json_config_apply(self) -> None:
        target = self.tmp / 'harness.json'
        original = json.dumps({'model': 'deepseek-chat'}, indent=2) + '\n'
        target.write_text(original, encoding='utf-8')
        result = installer.install('deepseek', project=str(self.project), config=str(target))
        payload = json.loads(target.read_text(encoding='utf-8'))
        self.assertEqual(payload['base_url'], installer.PROXY_BASE_URL)
        self.assertEqual(payload['model'], 'deepseek-chat')
        backups = list(self.tmp.glob('harness.json.*.bak'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding='utf-8'), original)
        self.assertTrue(result['applied'])
        self.assertIn(str(target), result['summary'][0])
        self.assertIn(str(backups[0]), result['summary'][0])
        self.assertEqual(len(result['summary']), 3)
        item = next(row for row in lifecycle.load().items if row.role == 'live-config')
        self.assertEqual((item.mode, item.key), ('key', 'base_url'))

    def test_deepseek_no_apply_ignores_config(self) -> None:
        target = self.tmp / 'harness.json'
        original = '{"model": "x"}\n'
        target.write_text(original, encoding='utf-8')
        result = installer.install('deepseek', no_apply=True, config=str(target))
        self.assertEqual(target.read_text(encoding='utf-8'), original)
        self.assertFalse(list(self.tmp.glob('harness.json.*.bak')))
        self.assertTrue(Path(result['dest']).joinpath('deepseek.json').is_file())

    def test_deepseek_missing_config_file_is_refused(self) -> None:
        missing = self.tmp / 'missing.json'
        with self.assertRaises(ValueError):
            installer.install('deepseek', project=str(self.project), config=str(missing))
        self.assertFalse(missing.exists())

    def test_deepseek_refuses_residue_paths(self) -> None:
        target = self.home / '.deepseek' / 'config.json'
        target.parent.mkdir(parents=True)
        target.write_text('{}', encoding='utf-8')
        with self.assertRaises(ValueError):
            installer.install('deepseek', project=str(self.project), config=str(target))
        self.assertEqual(target.read_text(encoding='utf-8'), '{}')

    def test_config_only_applies_to_deepseek(self) -> None:
        with self.assertRaises(ValueError):
            installer.install('codex', config=str(self.tmp / 'x.json'))

    def test_install_persists_the_harness(self) -> None:
        for harness in ('codex', 'dsh'):
            with self.subTest(harness=harness):
                dest = self.tmp / f'persist-{harness}'
                result = installer.install(harness, dest=str(dest), project=str(self.project), apply=True)
                self.assertEqual(result['harness'], harness)
                saved = json.loads(self.project_config().read_text(encoding='utf-8'))
                self.assertEqual(saved.get('harness'), harness)

    def test_codex_install_registers_the_codex_plugin(self) -> None:
        repo = installer.plugin_root().parent
        (repo / '.agents' / 'plugins').mkdir(parents=True, exist_ok=True)
        (repo / '.agents' / 'plugins' / 'marketplace.json').write_text(
            json.dumps({'name': 'seamem', 'plugins': []}), encoding='utf-8')
        with mock.patch.object(installer, '_codex_binary', return_value='/usr/bin/codex'), \
                mock.patch.object(installer, '_run_codex', return_value=(True, 'ok')) as run:
            result = installer.install('codex', project=str(self.project))
        commands = [call.args[0] for call in run.call_args_list]
        self.assertIn(['/usr/bin/codex', 'plugin', 'marketplace', 'add', str(repo)], commands)
        self.assertIn(['/usr/bin/codex', 'plugin', 'add', 'seamem@seamem'], commands)
        self.assertTrue(any('/hooks' in note for note in result['notes']))

    def test_unknown_harness_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            installer.install('vscode')

    def test_result_shape(self) -> None:
        result = installer.install('codex', project=str(self.project))
        for key in ('harness', 'applied', 'dry_run', 'live', 'dest', 'plugin_root', 'project',
                    'paths', 'written', 'plan', 'commands', 'notes', 'next_steps', 'summary',
                    'state_file'):
            self.assertIn(key, result)
        for entry in result['paths']:
            self.assertEqual(set(entry), {'path', 'role', 'applied'})
        config_text = (self.home / '.codex' / 'config.toml').read_text(encoding='utf-8')
        self.assertIn(f'SEAMEM_PROJECT = "{self.project}"', config_text)


class CliOutputTests(SandboxCase):
    def test_bare_install_prints_next_steps(self) -> None:
        code, out, _ = self.run_cli('install', 'codex', '--project', str(self.project))
        self.assertEqual(code, 0, out)
        lines = out.strip().splitlines()
        self.assertEqual(len(lines), 4, out)
        self.assertTrue(lines[0].startswith('changed: '))
        self.assertIn('restart Codex', lines[1])
        self.assertEqual(lines[2], 'undo: seamem-plugin uninstall codex')
        self.assertEqual(lines[3], 'auto-ingest: seamem-plugin watch --harness codex')
        self.assertTrue((self.home / '.codex' / 'config.toml').is_file())

    def test_dry_run_prints_plan_json(self) -> None:
        code, out, _ = self.run_cli('install', 'codex', '--dry-run', '--project', str(self.project))
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertTrue(payload['dry_run'])
        self.assertEqual(payload['written'], [])
        self.assertIn('auto-ingest: seamem-plugin watch --harness codex', payload['next_steps'])
        self.assertFalse((self.home / '.codex').exists())
        self.assertFalse(self.state.exists())


class BootstrapTests(unittest.TestCase):
    """Bootstrap never needs the network unless a real runner is invoked."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.plugin = Path(self._tmp.name) / 'plugin'
        self.plugin.mkdir()
        shutil.copy2(ROOT / 'requirements.txt', self.plugin / 'requirements.txt')

    def test_missing_runner_is_reported_not_raised(self) -> None:
        with mock.patch.object(bootstrap.shutil, 'which', return_value=None):
            result = bootstrap.bootstrap(self.plugin, python='uv-not-installed')
        self.assertEqual(set(result), {'python', 'ok', 'detail'})
        self.assertFalse(result['ok'])
        self.assertIn('Python 3.12+', result['detail'])
        self.assertIn('curl -LsSf https://astral.sh/uv/install.sh | sh', result['detail'])
        self.assertNotIn('\n', result['detail'])
        self.assertFalse((self.plugin / '.venv').exists())

    def test_python_venv_fallback_without_uv(self) -> None:
        calls: list[list[str]] = []
        interpreter = bootstrap.venv_python(self.plugin)
        python312 = self.plugin / 'python3.12'
        python312.write_text('#!/bin/sh\n', encoding='utf-8')
        python312.chmod(0o755)

        def fake_run(command, *, cwd, timeout=1800.0):
            calls.append([str(part) for part in command])
            if 'venv' in command:
                interpreter.parent.mkdir(parents=True, exist_ok=True)
                interpreter.write_text('#!/bin/sh\n', encoding='utf-8')
                interpreter.chmod(0o755)
            return 0, '', ''

        def fake_which(name):
            return str(python312) if name in ('python3.13', 'python3.12', 'python3') else None

        with mock.patch.object(bootstrap.shutil, 'which', side_effect=fake_which), \
                mock.patch.object(bootstrap, '_python_version', return_value=(3, 12)), \
                mock.patch.object(bootstrap, '_run', side_effect=fake_run), \
                mock.patch.object(bootstrap, 'seed_tokenizer', return_value=(True, 'seeded')):
            result = bootstrap.bootstrap(self.plugin, python='auto')
        self.assertTrue(result['ok'], result['detail'])
        self.assertEqual(calls[0][1:3], ['-m', 'venv'])
        self.assertEqual(calls[0][-1], str(self.plugin / '.venv'))
        self.assertEqual(calls[1][1:4], ['-m', 'pip', 'install'])
        self.assertIn(str(self.plugin / 'requirements.txt'), calls[1])
        self.assertFalse(any('uv' == Path(part).name for part in calls[0]))

    def test_bootstrap_command_plan(self) -> None:
        calls: list[list[str]] = []
        interpreter = bootstrap.venv_python(self.plugin)

        def fake_run(command, *, cwd, timeout=1800.0):
            calls.append([str(part) for part in command])
            if 'venv' in command:
                interpreter.parent.mkdir(parents=True, exist_ok=True)
                interpreter.write_text('#!/bin/sh\n', encoding='utf-8')
                interpreter.chmod(0o755)
            return 0, '', ''

        with mock.patch.object(bootstrap.shutil, 'which', return_value='/usr/bin/uv'), \
                mock.patch.object(bootstrap, '_run', side_effect=fake_run):
            result = bootstrap.bootstrap(self.plugin, python='uv')
        self.assertTrue(result['ok'], result['detail'])
        self.assertEqual(result['python'], str(interpreter))
        self.assertEqual(calls[0][1:4], ['python', 'install', '3.12'])
        self.assertEqual(calls[1][1:4], ['venv', '--python', '3.12'])
        self.assertEqual(calls[1][4], str(self.plugin / '.venv'))
        self.assertIn('pip', calls[2])
        self.assertIn('-r', calls[2])
        self.assertIn(str(self.plugin / 'requirements.txt'), calls[2])
        self.assertTrue(any('import tiktoken' in part for part in calls[3]))
        self.assertTrue(interpreter.is_file())

    def test_bootstrap_reuses_existing_venv(self) -> None:
        interpreter = bootstrap.venv_python(self.plugin)
        interpreter.parent.mkdir(parents=True)
        interpreter.write_text('#!/bin/sh\n', encoding='utf-8')
        interpreter.chmod(0o755)
        calls: list[list[str]] = []

        def fake_run(command, *, cwd, timeout=1800.0):
            calls.append([str(part) for part in command])
            return 0, '', ''

        with mock.patch.object(bootstrap.shutil, 'which', return_value='/usr/bin/uv'), \
                mock.patch.object(bootstrap, '_run', side_effect=fake_run):
            result = bootstrap.bootstrap(self.plugin, python='uv')
        self.assertTrue(result['ok'])
        self.assertIn('existing venv reused', result['detail'])
        self.assertFalse(any('venv' in call for call in calls if call[0] == '/usr/bin/uv'))

    @unittest.skipUnless(shutil.which('uv'), 'uv is not installed')
    def test_real_uv_bootstrap_when_opted_in(self) -> None:
        if os.environ.get('SEAMEM_RUN_UV_BOOTSTRAP') != '1':
            self.skipTest('set SEAMEM_RUN_UV_BOOTSTRAP=1 to run the network bootstrap')
        result = bootstrap.bootstrap(self.plugin, python='uv')
        self.assertTrue(result['ok'], result['detail'])


if __name__ == '__main__':
    unittest.main()
