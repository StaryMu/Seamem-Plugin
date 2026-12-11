"""The installer must never overwrite or remove a path it does not own."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import tomllib
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from seamem_plugin import config as seamem_config, install, lifecycle, store  # noqa: E402


def resolved(path: str | Path) -> str:
    """Absolute path with symlinks resolved (macOS /tmp -> /private/tmp)."""
    return os.path.realpath(os.fspath(path))


def file_mode(path: str | Path) -> int:
    return stat.S_IMODE(Path(path).stat().st_mode)


class NonDestructiveInstallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.home = self.base / 'home'
        self.home.mkdir()
        self.environment = mock.patch.dict(os.environ, {
            'HOME': str(self.home),
            'USERPROFILE': str(self.home),
            'SEAMEM_HOME': str(self.base / 'state'),
            'CODEX_HOME': str(self.home / '.codex'),
            'SEAMEM_PLUGIN_ROOT': str(Path(__file__).resolve().parents[1]),
        })
        self.environment.start()
        self.bootstrap = mock.patch.object(
            install.bootstrap, 'bootstrap',
            return_value={'ok': True, 'detail': 'mocked environment'}).start()

    def tearDown(self) -> None:
        mock.patch.stopall()
        self.temporary.cleanup()

    def assert_not_production(self, result: dict) -> None:
        # HOME is redirected to the temp home in setUp; every planned path must
        # stay inside the temp sandbox. Resolve symlinks so TMPDIR behind a
        # symlink cannot produce a false mismatch.
        root = resolved(self.base)
        for row in result['plan']:
            target = resolved(row['path'])
            self.assertTrue(target == root or Path(root) in Path(target).parents, row['path'])

    def test_existing_agents_md_is_preserved(self) -> None:
        project = self.base / 'project'
        project.mkdir()
        agents = project / 'AGENTS.md'
        original = '# My rules\n\nKeep this line.\n'
        agents.write_text(original, encoding='utf-8')

        result = install.install('codex', dest=str(project), no_apply=True)

        self.assertEqual(agents.read_text(encoding='utf-8'), original)
        snippet = project / 'SEAMEM-AGENTS-SNIPPET.md'
        self.assertTrue(snippet.is_file())
        self.assertIn('seamem_search', snippet.read_text(encoding='utf-8'))
        self.assertFalse((project / 'AGENTS.seamem.md').exists())
        self.assertTrue((project / 'config.toml').is_file())
        self.assert_not_production(result)

    def test_managed_block_updates_in_place_with_backup(self) -> None:
        project = self.base / 'managed'
        install.install('codex', dest=str(project), no_apply=True)
        config = project / 'config.toml'
        first = config.read_text(encoding='utf-8')
        self.assertIn('[mcp_servers.seamem]', first)

        result = install.install('codex', dest=str(project), project='/tmp/other', no_apply=True)

        second = config.read_text(encoding='utf-8')
        self.assertIn('/tmp/other', second)
        self.assertIn('[mcp_servers.seamem]', second)
        self.assertTrue(list(project.glob('config.toml.*.bak')))
        self.assertTrue(any(row['action'] == 'replace-block' for row in result['plan']))

    def test_foreign_config_toml_is_not_clobbered(self) -> None:
        project = self.base / 'foreign'
        project.mkdir()
        config = project / 'config.toml'
        original = 'model = "keep-me"\n'
        config.write_text(original, encoding='utf-8')

        install.install('codex', dest=str(project), no_apply=True)

        self.assertEqual(config.read_text(encoding='utf-8'), original)
        self.assertTrue((project / 'config.seamem.toml').is_file())

    def test_readme_never_overwrites_a_user_readme(self) -> None:
        project = self.base / 'with-readme'
        project.mkdir()
        readme = project / 'README.txt'
        readme.write_text('user readme\n', encoding='utf-8')

        install.install('claude-code', dest=str(project), no_apply=True)

        self.assertEqual(readme.read_text(encoding='utf-8'), 'user readme\n')
        self.assertTrue((project / 'SEAMEM-README.txt').is_file())

    def test_apply_never_writes_agents_md(self) -> None:
        codex = self.home / '.codex'
        codex.mkdir()
        (codex / 'config.toml').write_text('model = "x"\n', encoding='utf-8')
        sentinel = codex / 'instructions.md'
        sentinel.write_text('user instructions\n', encoding='utf-8')

        with mock.patch.object(install, 'install_codex_plugin', return_value='plugin: mocked'):
            install.install('codex')

        self.assertFalse((codex / 'AGENTS.md').exists())
        self.assertFalse((codex / 'AGENTS.zh-CN.md').exists())
        self.assertEqual(sentinel.read_text(encoding='utf-8'), 'user instructions\n')
        live = (codex / 'config.toml').read_text(encoding='utf-8')
        self.assertIn('[mcp_servers.seamem]', live)
        self.assertIn('model = "x"', live)
        self.assertEqual(sorted(row.name for row in codex.iterdir()),
                         sorted(['config.toml', 'instructions.md'] + [row.name for row in codex.glob('config.toml.*.bak')]))

    def test_user_lines_survive_apply_and_block_replacement(self) -> None:
        codex = self.home / '.codex'
        codex.mkdir()
        config = codex / 'config.toml'
        config.write_text('[mcp_servers.other]\ncommand = "other"\n', encoding='utf-8')

        install.install('codex', project='/tmp/a')
        install.install('codex', project='/tmp/b')

        live = config.read_text(encoding='utf-8')
        self.assertIn('[mcp_servers.other]', live)
        self.assertIn('command = "other"', live)
        self.assertIn('/tmp/b', live)
        self.assertNotIn('/tmp/a', live)
        self.assertEqual(live.count('[mcp_servers.seamem]'), 1)

    def test_no_production_path_is_targeted_when_home_is_temp(self) -> None:
        self.assertEqual(resolved(Path.home()), resolved(self.home))
        result = install.install('codex')
        self.assert_not_production(result)
        root = resolved(self.base)
        for path in result['written']:
            target = resolved(path)
            self.assertTrue(target == root or Path(root) in Path(target).parents, path)

    def test_deepseek_config_is_not_reformatted_without_a_backup(self) -> None:
        config = self.base / 'ds.json'
        original = json.dumps({'model': 'm', 'nested': {'a': 1}}, indent=4) + '\n'
        config.write_text(original, encoding='utf-8')
        install.install('deepseek', config=str(config))
        backups = list(self.base.glob('ds.json.*.bak'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding='utf-8'), original)


    def test_deepseek_toml_block_lands_before_the_first_table(self) -> None:
        target = self.base / 'harness.toml'
        original = 'model = "deepseek-chat"\n\n[api]\ntimeout = 30\n'
        target.write_text(original, encoding='utf-8')

        install.install('deepseek', config=str(target))

        content = target.read_text(encoding='utf-8')
        parsed = tomllib.loads(content)
        self.assertEqual(parsed['base_url'], install.PROXY_BASE_URL)
        self.assertNotIn('base_url', parsed['api'])
        self.assertEqual(parsed['api'], {'timeout': 30})
        self.assertLess(content.index('# >>> seamem'), content.index('[api]'))
        lifecycle.uninstall('deepseek')
        self.assertEqual(target.read_text(encoding='utf-8'), original)

    def test_config_guard_refuses_harness_owned_paths(self) -> None:
        targets = [self.home / name / 'config.toml'
                   for name in ('.claude', '.codex', '.deepseek', '.codewhale')]
        targets += [self.base / name for name in (
            'settings.json', 'CLAUDE.md', 'AGENTS.md', 'AGENTS.zh-CN.md', 'MEMORY.md',
            'instructions.md')]
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('keep\n', encoding='utf-8')
            with self.subTest(target=str(target)):
                with self.assertRaises(ValueError) as caught:
                    install.install('deepseek', config=str(target))
                self.assertIn('refusing', str(caught.exception))
                self.assertEqual(target.read_text(encoding='utf-8'), 'keep\n')
        self.bootstrap.assert_not_called()
        self.assertFalse((self.base / 'state').exists())

    def test_json_uninstall_restores_four_space_config_byte_for_byte(self) -> None:
        target = self.base / 'nested.json'
        original = json.dumps({'model': 'm', 'nested': {'a': 1, 'b': [1, 2]}}, indent=4) + '\n'
        target.write_text(original, encoding='utf-8')

        install.install('deepseek', config=str(target))
        install.install('deepseek', config=str(target))
        self.assertEqual(json.loads(target.read_text(encoding='utf-8'))['base_url'],
                         install.PROXY_BASE_URL)
        lifecycle.uninstall('deepseek')
        self.assertEqual(target.read_text(encoding='utf-8'), original)

    def test_state_and_secret_paths_are_private(self) -> None:
        target = self.base / 'ds.json'
        target.write_text('{"model": "m"}\n', encoding='utf-8')
        project = self.base / 'project'
        project.mkdir()

        install.install('deepseek', project=str(project), config=str(target))

        state = Path(os.environ['SEAMEM_HOME'])
        project_dir = Path(seamem_config.state_dir_for(project))
        for directory in (state, state / 'sandbox', project_dir):
            self.assertEqual(file_mode(directory), 0o700, directory)
        for path in (project_dir / 'config.json', state / 'install-state.json',
                     *self.base.glob('ds.json.*.bak')):
            self.assertEqual(file_mode(path), 0o600, path)
        with store.Store(self.base / 'dbdir' / 'index.sqlite'):
            pass
        self.assertEqual(file_mode(self.base / 'dbdir'), 0o700)
        self.assertEqual(file_mode(self.base / 'dbdir' / 'index.sqlite'), 0o600)

    def test_purge_state_refuses_harness_config_directories(self) -> None:
        for name in ('.claude', '.codex', '.deepseek', '.codewhale'):
            target = self.home / name
            target.mkdir(parents=True, exist_ok=True)
            (target / 'sentinel').write_text('keep\n', encoding='utf-8')
            with mock.patch.dict(os.environ, {'SEAMEM_HOME': str(target)}):
                with self.assertRaises(ValueError):
                    lifecycle.uninstall('all', purge_state=True)
            self.assertTrue((target / 'sentinel').is_file())

    def test_purge_state_refuses_unmarked_temp_home(self) -> None:
        target = self.base / 'random-state'
        target.mkdir()
        with mock.patch.dict(os.environ, {'SEAMEM_HOME': str(target)}):
            with self.assertRaises(ValueError):
                lifecycle.uninstall('all', purge_state=True)
        self.assertTrue(target.exists())

    def test_purge_state_removes_a_marked_temp_home(self) -> None:
        target = self.base / 'custom-state'
        target.mkdir()
        (target / seamem_config.STATE_MARKER).write_text('', encoding='utf-8')
        with mock.patch.dict(os.environ, {'SEAMEM_HOME': str(target)}):
            result = lifecycle.uninstall('all', purge_state=True)
        self.assertTrue(result['purged'])
        self.assertFalse(target.exists())


class PrivateDirectoryTests(unittest.TestCase):
    def test_existing_state_dir_is_tightened(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / 'existing'
            directory.mkdir()
            os.chmod(directory, 0o755)
            seamem_config.ensure_private_dir(directory)
            self.assertEqual(file_mode(directory), 0o700)


if __name__ == '__main__':
    unittest.main()
