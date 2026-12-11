"""Install ledger, uninstall, doctor, enable/disable and proxy CLI tests."""
from __future__ import annotations

import contextlib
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

import seamem_plugin  # noqa: E402
from seamem_plugin import cli, config, install as installer, lifecycle  # noqa: E402


class LifecycleCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / 'home'
        self.state = self.tmp / 'state'
        self.home.mkdir()
        environment = {
            'HOME': str(self.home), 'USERPROFILE': str(self.home),
            'SEAMEM_HOME': str(self.state), 'SEAMEM_PLUGIN_ROOT': str(ROOT),
            'CODEX_HOME': str(self.home / '.codex'),
        }
        patcher = mock.patch.dict(os.environ, environment, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for key in ('SEAMEM_ENGINE_ROOT', 'SEAMEM_HOOK_PROFILE', 'SEAMEM_DISABLED_HOOKS',
                    'SEAMEM_PROXY_INGEST'):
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

    def codex_config(self) -> Path:
        return self.home / '.codex' / 'config.toml'

    def make_plugin(self) -> Path:
        root = self.tmp / 'fake-plugin'
        (root / '.claude-plugin').mkdir(parents=True)
        (root / '.claude-plugin' / 'plugin.json').write_text(
            json.dumps({'name': 'seamem', 'version': '0.2.0'}), encoding='utf-8')
        (root / 'hooks').mkdir()
        (root / 'hooks' / 'hooks.json').write_text(json.dumps({'hooks': {}}), encoding='utf-8')
        (root / '.mcp.json').write_text(json.dumps({'mcpServers': {}}), encoding='utf-8')
        (root / '.venv' / 'bin').mkdir(parents=True)
        python = root / '.venv' / 'bin' / 'python'
        python.write_text('#!/bin/sh\n', encoding='utf-8')
        python.chmod(0o755)
        (root / '.cache' / 'tiktoken').mkdir(parents=True)
        (root / '.cache' / 'tiktoken' / ('a' * 40)).write_text('blob', encoding='utf-8')
        return root


class LedgerTests(LifecycleCase):
    def test_state_round_trip_records_every_documented_field(self) -> None:
        item = lifecycle.Item(harness='codex', role='live-config', path=str(self.codex_config()),
                              applied=True, backup=str(self.codex_config().with_suffix('.bak')),
                              version='0.2.0', timestamp='2026-01-01T00:00:00Z',
                              marker={'start': '# >>>', 'end': '# <<<'}, mode='block')
        lifecycle.save(lifecycle.Ledger(items=[item], version='0.2.0'))
        loaded = lifecycle.load()
        self.assertEqual(loaded.items[0], item)
        raw = json.loads(self.state.joinpath('install-state.json').read_text(encoding='utf-8'))
        self.assertEqual(raw['schema'], lifecycle.SCHEMA)
        self.assertEqual(raw['items'][0]['harness'], 'codex')

    def test_install_records_live_item_with_backup_and_marker(self) -> None:
        installer.install('codex')
        item = next(row for row in lifecycle.load().items if row.role == 'live-config')
        self.assertEqual(item.harness, 'codex')
        self.assertTrue(Path(item.path).is_absolute())
        self.assertTrue(item.applied)
        self.assertTrue(item.backup and Path(item.backup).is_file())
        self.assertEqual(item.version, installer.plugin_version(ROOT))
        self.assertTrue(item.timestamp)
        self.assertEqual(item.mode, 'block')
        self.assertIn('seamem', item.marker['start'])

    def test_upsert_keeps_created_and_backup_provenance(self) -> None:
        first = lifecycle.Item(harness='codex', role='config', path='/tmp/x', mode='file',
                               backup='/tmp/x.bak', separator='\n\n', created=True)
        second = lifecycle.Item(harness='codex', role='config', path='/tmp/x', mode='block',
                                applied=True, created=False)
        ledger = lifecycle.Ledger(items=[first])
        ledger.upsert(second)
        self.assertEqual(ledger.items[0].mode, 'file')
        self.assertEqual(ledger.items[0].backup, '/tmp/x.bak')
        self.assertEqual(ledger.items[0].separator, '\n\n')
        self.assertTrue(ledger.items[0].applied)


class UninstallTests(LifecycleCase):
    def test_uninstall_removes_block_and_restores_clean_file(self) -> None:
        codex = self.home / '.codex'
        codex.mkdir(parents=True)
        original = 'model = "x"\n'
        self.codex_config().write_text(original, encoding='utf-8')
        installer.install('codex')
        self.assertIn('[mcp_servers.seamem]', self.codex_config().read_text(encoding='utf-8'))

        result = lifecycle.uninstall('codex')
        self.assertEqual(self.codex_config().read_text(encoding='utf-8'), original)
        self.assertTrue(result['backups'])
        self.assertTrue(all(Path(row).is_file() for row in result['backups']))
        self.assertFalse([item for item in lifecycle.load().items if item.harness == 'codex'])

    def test_uninstall_claude_removes_the_skill_symlink(self) -> None:
        project = self.tmp / 'project'
        project.mkdir()
        installer.install('claude-code', project=str(project))
        link = self.home / '.claude' / 'skills' / 'seamem'
        self.assertTrue(link.is_symlink())
        result = lifecycle.uninstall('claude-code')
        self.assertFalse(link.is_symlink())
        self.assertIn(str(link), result['removed'])
        self.assertEqual(result['remaining'], [])

    def test_uninstall_never_touches_unrecorded_files(self) -> None:
        codex = self.home / '.codex'
        codex.mkdir(parents=True)
        self.codex_config().write_text('model = "x"\n', encoding='utf-8')
        sentinel = codex / 'AGENTS.md'
        sentinel.write_text('user rules\n', encoding='utf-8')
        notes = codex / 'notes.txt'
        notes.write_text('keep\n', encoding='utf-8')
        installer.install('codex')

        lifecycle.uninstall('all')

        self.assertEqual(sentinel.read_text(encoding='utf-8'), 'user rules\n')
        self.assertEqual(notes.read_text(encoding='utf-8'), 'keep\n')
        remaining = (codex / 'config.toml').read_text(encoding='utf-8')
        self.assertIn('model = "x"', remaining)
        self.assertNotIn('[mcp_servers.seamem]', remaining)
        self.assertTrue(list(codex.glob('config.toml.*.bak')))

    def test_uninstall_keeps_user_content_around_the_block(self) -> None:
        codex = self.home / '.codex'
        codex.mkdir(parents=True)
        config = self.codex_config()
        config.write_text('model = "x"\n', encoding='utf-8')
        installer.install('codex')
        config.write_text('user = 1\n' + config.read_text(encoding='utf-8'), encoding='utf-8')

        lifecycle.uninstall('codex')

        remaining = config.read_text(encoding='utf-8')
        self.assertIn('user = 1', remaining)
        self.assertIn('model = "x"', remaining)
        self.assertNotIn('[mcp_servers.seamem]', remaining)

    def test_uninstall_dry_run_writes_nothing(self) -> None:
        installer.install('codex')
        before = self.codex_config().read_text(encoding='utf-8')
        ledger_before = lifecycle.load()

        result = lifecycle.uninstall('codex', dry_run=True)

        self.assertTrue(result['dry_run'])
        self.assertEqual(self.codex_config().read_text(encoding='utf-8'), before)
        self.assertEqual(lifecycle.load().items, ledger_before.items)

    def test_uninstall_deletes_a_file_it_created(self) -> None:
        installer.install('codex')
        config = self.codex_config()
        self.assertTrue(config.is_file())
        lifecycle.uninstall('codex')
        self.assertFalse(config.exists())

    def test_deepseek_toml_apply_and_uninstall_restore(self) -> None:
        target = self.tmp / 'harness.toml'
        original = 'model = "deepseek-chat"\n'
        target.write_text(original, encoding='utf-8')
        result = installer.install('deepseek', config=str(target))
        self.assertTrue(result['applied'])
        content = target.read_text(encoding='utf-8')
        self.assertIn('base_url = "http://127.0.0.1:8765/v1"', content)
        self.assertIn('model = "deepseek-chat"', content)
        self.assertIn(str(target), result['summary'][0])
        self.assertIn('backup:', result['summary'][0])
        lifecycle.uninstall('deepseek')
        self.assertEqual(target.read_text(encoding='utf-8'), original)

    def test_deepseek_apply_requires_an_existing_config(self) -> None:
        missing = self.tmp / 'missing.json'
        with self.assertRaises(ValueError):
            installer.install('deepseek', config=str(missing))
        self.assertFalse(missing.exists())

    def test_uninstall_key_restores_previous_value(self) -> None:
        target = self.tmp / 'harness.json'
        target.write_text(json.dumps({'base_url': 'https://api.deepseek.com/v1'}), encoding='utf-8')
        installer.install('deepseek', config=str(target))
        self.assertEqual(json.loads(target.read_text())['base_url'], installer.PROXY_BASE_URL)

        lifecycle.uninstall('deepseek')

        self.assertEqual(json.loads(target.read_text())['base_url'], 'https://api.deepseek.com/v1')
        self.assertTrue(list(self.tmp.glob('harness.json.*.bak')))

    def test_purge_state_removes_only_the_state_home(self) -> None:
        installer.install('codex')
        self.assertTrue(self.state.exists())
        result = lifecycle.uninstall('all', purge_state=True)
        self.assertTrue(result['purged'])
        self.assertFalse(self.state.exists())
        self.assertTrue(self.home.exists())

    def test_unknown_harness_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            lifecycle.uninstall('vscode')

    def test_corrupt_ledger_raises_instead_of_touching_paths(self) -> None:
        self.state.mkdir(parents=True)
        (self.state / 'install-state.json').write_text('{not json', encoding='utf-8')
        with self.assertRaises(lifecycle.StateError):
            lifecycle.load()
        with self.assertRaises(lifecycle.StateError):
            lifecycle.uninstall('codex')


class DoctorTests(LifecycleCase):
    def prepare(self) -> Path:
        root = self.make_plugin()
        (self.state / 'projects' / 'p' / 'shards' / 'codex' / 's' / 'e').mkdir(parents=True)
        (self.state / 'projects' / 'p' / 'shards' / 'codex' / 's' / 'e' / 'manifest.json').write_text(
            '{}', encoding='utf-8')
        plugins = self.home / '.claude' / 'plugins'
        plugins.mkdir(parents=True)
        (plugins / 'installed_plugins.json').write_text(json.dumps({'version': 2, 'plugins': {
            'claude-mem@thedotmack': [{'scope': 'user'}], 'ecc@ecc': [], 'other@x': []}}),
            encoding='utf-8')
        return root

    def test_healthy_report_includes_all_checks(self) -> None:
        root = self.prepare()
        project = self.tmp / 'project'
        project.mkdir()
        state_dir = Path(config.state_dir_for(project))
        state_dir.mkdir(parents=True)
        (state_dir / 'config.json').write_text(
            json.dumps({'enabled': True, 'hook_profile': 'minimal'}), encoding='utf-8')

        report = cli.doctor(root, project=str(project))

        self.assertTrue(report['ok'], report)
        self.assertTrue(report['checks']['venv']['ok'])
        self.assertTrue(report['checks']['tokenizer']['ok'])
        self.assertEqual(report['checks']['shards']['count'], 1)
        self.assertTrue(report['checks']['project']['enabled'])
        self.assertEqual(report['checks']['project']['profile'], 'minimal')
        self.assertTrue(report['checks']['coinstalled']['claude_mem'])
        self.assertIn('claude-mem@thedotmack', report['checks']['coinstalled']['plugins'])
        self.assertFalse(report['checks']['engine']['required'])

    def test_doctor_is_read_only_and_does_not_create_state(self) -> None:
        root = self.make_plugin()
        report = cli.doctor(root)
        self.assertFalse(self.state.exists())
        self.assertFalse(report['checks']['state']['exists'])

    def test_broken_manifest_fails_only_when_required(self) -> None:
        root = self.make_plugin()
        (root / '.claude-plugin' / 'plugin.json').write_text('{broken', encoding='utf-8')
        with mock.patch.object(cli, 'PLUGIN_ROOT', root):
            code, out, _ = self.run_cli('doctor', '--json')
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out)['ok'])

    def test_doctor_json_cli_returns_zero_when_healthy(self) -> None:
        root = self.prepare()
        with mock.patch.object(cli, 'PLUGIN_ROOT', root):
            code, out, _ = self.run_cli('doctor', '--json')
        self.assertEqual(code, 0, out)
        self.assertIn('checks', json.loads(out))

    def test_corrupt_ledger_is_a_required_failure(self) -> None:
        root = self.prepare()
        (self.state / 'install-state.json').write_text('{broken', encoding='utf-8')
        report = cli.doctor(root)
        self.assertFalse(report['ok'])
        self.assertTrue(report['checks']['install_state']['required'])


class CommandTests(LifecycleCase):
    def test_cli_install_dry_run_prints_plan_and_writes_nothing(self) -> None:
        dest = self.tmp / 'sandbox'
        code, out, _ = self.run_cli('install', 'codex', '--dry-run', '--apply', '--dest', str(dest))
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertTrue(payload['dry_run'])
        self.assertEqual(payload['written'], [])
        self.assertFalse(dest.exists())
        self.assertFalse(self.state.exists())
        self.assertFalse((self.home / '.codex').exists())

    def test_cli_bare_deepseek_writes_sandbox_snippet(self) -> None:
        project = self.tmp / 'project'
        project.mkdir()
        code, out, err = self.run_cli('install', 'deepseek', '--project', str(project))
        self.assertEqual(code, 0, err)
        self.assertEqual(len(out.strip().splitlines()), 3, out)
        self.assertTrue((self.state / 'sandbox' / 'deepseek' / 'deepseek.json').is_file())

    def test_cli_uninstall_dry_run(self) -> None:
        installer.install('codex')
        before = self.codex_config().read_text(encoding='utf-8')
        code, out, _ = self.run_cli('uninstall', 'codex', '--dry-run')
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)['dry_run'])
        self.assertEqual(self.codex_config().read_text(encoding='utf-8'), before)

    def test_enable_and_disable_round_trip(self) -> None:
        project = self.tmp / 'project'
        project.mkdir()
        code, out, _ = self.run_cli('enable', '--project', str(project))
        self.assertEqual(code, 0, out)
        payload = json.loads(out)
        self.assertTrue(payload['enabled'])
        self.assertIn('state_dir', payload)
        self.assertIn('hook_profile', payload)
        path = Path(payload['state_dir']) / 'config.json'
        self.assertTrue(json.loads(path.read_text(encoding='utf-8'))['enabled'])

        code, out, _ = self.run_cli('disable', '--project', str(project))
        self.assertEqual(code, 0, out)
        self.assertFalse(json.loads(path.read_text(encoding='utf-8'))['enabled'])

    def test_enable_dry_run_writes_nothing(self) -> None:
        project = self.tmp / 'project'
        project.mkdir()
        code, out, _ = self.run_cli('enable', '--project', str(project), '--dry-run')
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertTrue(payload['dry_run'])
        self.assertFalse(Path(payload['state_dir']).exists())

    def test_proxy_lazy_calls_serve_with_ingest_flag(self) -> None:
        calls: dict = {}
        fake = types.ModuleType('seamem_plugin.proxy')

        def serve(upstream, *, host='127.0.0.1', port=8765, inject=True, ingest=False):
            calls.update(upstream=upstream, host=host, port=port, inject=inject, ingest=ingest)

        fake.serve = serve
        os.environ['SEAMEM_PROXY_INGEST'] = '1'
        with mock.patch.dict(sys.modules, {'seamem_plugin.proxy': fake}):
            code, _, _ = self.run_cli('proxy', '--upstream', 'http://up/v1', '--port', '9001')
        self.assertEqual(code, 0)
        self.assertEqual(calls, {'upstream': 'http://up/v1', 'host': '127.0.0.1',
                                 'port': 9001, 'inject': True, 'ingest': True})

    def test_proxy_no_inject_flag(self) -> None:
        calls: dict = {}
        fake = types.ModuleType('seamem_plugin.proxy')

        def serve(upstream, *, host='127.0.0.1', port=8765, inject=True, ingest=False):
            calls.update(upstream=upstream, host=host, port=port, inject=inject, ingest=ingest)

        fake.serve = serve
        with mock.patch.dict(sys.modules, {'seamem_plugin.proxy': fake}):
            code, _, _ = self.run_cli('proxy', '--upstream', 'http://up/v1', '--no-inject')
        self.assertEqual(code, 0)
        self.assertFalse(calls['inject'])
        self.assertFalse(calls['ingest'])

    def test_deepseek_install_uses_shared_plan_when_available(self) -> None:
        fake = types.ModuleType('seamem_plugin.deepseek')
        fake.install_plan = lambda root, *, config_path=None, upstream=None: {
            'sandbox': {'payload': {'harness': 'deepseek', 'base_url': 'http://shared-plan/v1'}}}
        dest = self.tmp / 'deepseek'
        with mock.patch.dict(sys.modules, {'seamem_plugin.deepseek': fake}):
            installer.install('deepseek', dest=str(dest))
        payload = json.loads((dest / 'deepseek.json').read_text(encoding='utf-8'))
        self.assertEqual(payload['base_url'], 'http://shared-plan/v1')


if __name__ == '__main__':
    unittest.main()
