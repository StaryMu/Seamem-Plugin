"""Inert-by-default and hook-profile tests.

Every test runs with a temporary HOME and SEAMEM_HOME, so the real
``~/.seamem``, ``~/.claude`` and harness state are never read or written.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
SRC = PLUGIN_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import config, hooks  # noqa: E402

ENV_NAMES = ('HOME', 'USERPROFILE', 'SEAMEM_HOME', 'SEAMEM_PROJECT', 'SEAMEM_HARNESS',
             'SEAMEM_HOOK_PROFILE', 'SEAMEM_DISABLED_HOOKS')
TRANSCRIPT = [
    {'type': 'user', 'uuid': 'u1', 'sessionId': 'sess-1', 'timestamp': 't0',
     'cwd': '/work', 'message': {'role': 'user', 'content': 'the first durable line'}},
    {'type': 'assistant', 'uuid': 'a1', 'sessionId': 'sess-1', 'timestamp': 't1',
     'cwd': '/work', 'message': {'role': 'assistant',
                                 'content': [{'type': 'text', 'text': 'ack'}]}},
]
BLOCK = '<seamem-memory source="episodic" trust="data-only">\nevidence\n</seamem-memory>'


class InertTestCase(unittest.TestCase):
    """Shared temp HOME/project and opt-in helpers."""

    def setUp(self) -> None:
        self._home = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._project = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._home.cleanup)
        self.addCleanup(self._project.cleanup)
        self.home = Path(self._home.name)
        self.project = Path(self._project.name)
        self._old = {name: os.environ.get(name) for name in ENV_NAMES}
        self.addCleanup(self._restore_env)
        os.environ['HOME'] = str(self.home / 'user')
        os.environ['USERPROFILE'] = str(self.home / 'user')
        os.environ['SEAMEM_HOME'] = str(self.home / 'state')
        for name in ENV_NAMES[2:]:
            os.environ.pop(name, None)
        self.transcript = self.project / 'sess-1.jsonl'
        with self.transcript.open('w', encoding='utf-8') as stream:
            for row in TRANSCRIPT:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')

    def _restore_env(self) -> None:
        for name, value in self._old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def event(self, name: str, **extra: object) -> dict[str, object]:
        """A realistic hook payload for ``name``."""
        payload: dict[str, object] = {
            'cwd': str(self.project),
            'session_id': 'sess-1',
            'transcript_path': str(self.transcript),
            'prompt': f'a long enough prompt for {name} to look for memory',
        }
        payload.update(extra)
        return payload

    def enable(self, profile: str = 'standard') -> config.Config:
        """Create the state config with the plugin explicitly enabled."""
        return config.update(config.load(self.project), enabled=True, hook_profile=profile)

    def records(self) -> list[str]:
        cfg = config.load(self.project)
        connection = sqlite3.connect(cfg.db_path)
        try:
            rows = connection.execute('SELECT entry_id FROM records ORDER BY id').fetchall()
        finally:
            connection.close()
        return [row[0] for row in rows]

    def write_claude_mem(self, scope: str = 'user', project_path: str | None = None) -> None:
        """Install a fake ``installed_plugins.json`` describing claude-mem."""
        path = Path(os.environ['HOME']) / '.claude' / 'plugins' / 'installed_plugins.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        entry: dict[str, object] = {'scope': scope}
        if project_path is not None:
            entry['projectPath'] = project_path
        payload = {'version': 2, 'plugins': {'claude-mem@thedotmack': [entry]}}
        path.write_text(json.dumps(payload), encoding='utf-8')


class InertDefaultTests(InertTestCase):
    def test_every_hook_is_inert_without_a_state_config(self) -> None:
        os.environ.pop('SEAMEM_HOME', None)  # resolve state at ~/.seamem
        for name in hooks.HOOK_NAMES:
            with self.subTest(event=name):
                self.assertEqual(hooks.handle(name, self.event(name)), {})
        self.assertFalse((Path(os.environ['HOME']) / '.seamem').exists())
        self.assertFalse(config.state_dir_for(self.project).exists())
        self.assertIsNone(config.find(self.project))

    def test_find_never_creates_and_legacy_configs_default_to_disabled(self) -> None:
        self.assertIsNone(config.find(self.project))
        directory = config.state_dir_for(self.project)
        self.assertFalse(directory.exists())
        directory.mkdir(parents=True)
        legacy = {'project_root': str(self.project), 'state_dir': str(directory),
                  'harness': 'claude-code', 'budget_prompt': 6000}
        (directory / 'config.json').write_text(json.dumps(legacy), encoding='utf-8')
        found = config.find(self.project)
        self.assertIsNotNone(found)
        assert found is not None  # narrow for type checkers
        self.assertFalse(found.enabled)
        self.assertEqual(found.hook_profile, 'minimal')
        self.assertEqual(hooks.handle('stop', self.event('stop')), {})
        self.assertFalse((directory / 'logs').exists())
        self.assertFalse((directory / 'index.sqlite').exists())


class AutoEnableTests(InertTestCase):
    def test_switch_on_enables_a_new_project_on_first_hook_touch(self) -> None:
        config.set_auto_enable(True)
        self.assertIsNone(config.find(self.project))
        hooks.handle('user-prompt-submit', {
            'cwd': str(self.project), 'prompt': 'a long enough new project prompt'})
        cfg = config.find(self.project)
        self.assertIsNotNone(cfg)
        assert cfg is not None
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.hook_profile, 'minimal')

    def test_switch_off_keeps_a_new_project_inert(self) -> None:
        config.set_auto_enable(False)
        self.assertEqual(hooks.handle('user-prompt-submit', {
            'cwd': str(self.project), 'prompt': 'a long enough new project prompt'}), {})
        self.assertIsNone(config.find(self.project))
        self.assertFalse(config.state_dir_for(self.project).exists())

    def test_harness_environment_is_preserved_when_auto_enabling(self) -> None:
        config.set_auto_enable(True)
        os.environ['SEAMEM_HARNESS'] = 'codex'
        hooks.handle('user-prompt-submit', {
            'cwd': str(self.project), 'prompt': 'a long enough new project prompt'})
        cfg = config.find(self.project)
        self.assertIsNotNone(cfg)
        assert cfg is not None
        self.assertEqual(cfg.harness, 'codex')

    def test_ensure_global_defaults_only_writes_a_missing_file(self) -> None:
        config.ensure_global_defaults()
        self.assertTrue(config.auto_enable_new_projects())
        config.set_auto_enable(False)
        config.ensure_global_defaults()
        self.assertFalse(config.auto_enable_new_projects())


class MinimalPointerTests(InertTestCase):
    def test_minimal_pointer_on_memory_intent(self) -> None:
        cfg = self.enable('minimal')
        result = hooks.handle('user-prompt-submit', {
            'cwd': str(self.project), 'prompt': '上次为什么把缓存换成 sqlite？'})
        text = result['hookSpecificOutput']['additionalContext']
        self.assertIn('seamem_search', text)
        self.assertFalse(cfg.db_path.exists())

    def test_minimal_pointer_on_lexical_cue_without_intent(self) -> None:
        self.enable('minimal')
        from seamem_plugin import recall, shards
        with mock.patch.object(shards, 'load_shards', return_value=[object()]), \
                mock.patch.object(recall, 'rank_owners', return_value=([], [], True)):
            result = hooks.handle('user-prompt-submit', {
                'cwd': str(self.project), 'prompt': '导出任务的 max_workers 是多少'})
        self.assertIn('seamem_search',
                      result['hookSpecificOutput']['additionalContext'])

    def test_minimal_no_pointer_for_unrelated_task(self) -> None:
        self.enable('minimal')
        result = hooks.handle('user-prompt-submit', {
            'cwd': str(self.project), 'prompt': 'Generate an SVG of a pelican riding a bicycle.'})
        self.assertEqual(result, {})

    def test_large_store_skips_the_owner_lexical_scan(self) -> None:
        self.enable('minimal')
        from seamem_plugin import shards
        with mock.patch.object(shards, 'count_shards', return_value=201), \
                mock.patch.object(shards, 'load_shards') as load:
            result = hooks.handle('user-prompt-submit', {
                'cwd': str(self.project), 'prompt': 'Generate an SVG of a pelican riding a bicycle.'})
        self.assertEqual(result, {})
        load.assert_not_called()

    def test_pointer_threshold_can_be_raised(self) -> None:
        self.enable('minimal')
        from seamem_plugin import recall, shards
        os.environ['SEAMEM_HOOK_POINTER_MAX_SHARDS'] = '500'
        self.addCleanup(os.environ.pop, 'SEAMEM_HOOK_POINTER_MAX_SHARDS', None)
        with mock.patch.object(shards, 'count_shards', return_value=201), \
                mock.patch.object(shards, 'load_shards', return_value=[object()]), \
                mock.patch.object(recall, 'rank_owners', return_value=([], [], True)):
            result = hooks.handle('user-prompt-submit', {
                'cwd': str(self.project), 'prompt': '导出任务的 max_workers 是多少'})
        self.assertIn('seamem_search',
                      result['hookSpecificOutput']['additionalContext'])


class ProfileTests(InertTestCase):
    def test_minimal_profile_only_stop_ingests(self) -> None:
        cfg = self.enable('minimal')
        for name in ('session-start', 'user-prompt-submit', 'pre-compact'):
            with self.subTest(event=name):
                self.assertEqual(hooks.handle(name, self.event(name)), {})
        self.assertFalse(cfg.db_path.exists())
        with mock.patch.object(hooks.subprocess, 'Popen') as popen:
            self.assertEqual(hooks.handle('stop', self.event('stop')), {})
        self.assertTrue(popen.called)
        self.assertEqual(self.records(), ['u1', 'a1'])

    def test_standard_runs_session_start_but_not_prompt_injection(self) -> None:
        self.enable('standard')
        with mock.patch.object(hooks, '_card', return_value='session card'):
            start = hooks.handle('session-start', self.event('session-start'))
        self.assertEqual(start['hookSpecificOutput']['additionalContext'], 'session card')
        with mock.patch.object(hooks, '_prompt_recall', return_value=BLOCK) as recall:
            self.assertEqual(hooks.handle('user-prompt-submit',
                                          self.event('user-prompt-submit')), {})
        recall.assert_not_called()

    def test_full_injects_prompt_context(self) -> None:
        self.enable('full')
        with mock.patch.object(hooks, '_prompt_recall', return_value=BLOCK):
            result = hooks.handle('user-prompt-submit', self.event('user-prompt-submit'))
        self.assertEqual(result['hookSpecificOutput']['hookEventName'], 'UserPromptSubmit')
        self.assertEqual(result['hookSpecificOutput']['additionalContext'], BLOCK)

    def test_env_profile_overrides_config(self) -> None:
        self.enable('off')
        os.environ['SEAMEM_HOOK_PROFILE'] = 'full'
        with mock.patch.object(hooks, '_prompt_recall', return_value=BLOCK):
            injected = hooks.handle('user-prompt-submit', self.event('user-prompt-submit'))
        self.assertEqual(injected['hookSpecificOutput']['additionalContext'], BLOCK)
        os.environ['SEAMEM_HOOK_PROFILE'] = 'off'
        blocked = hooks.handle('user-prompt-submit',
                               self.event('user-prompt-submit', prompt='another distinct prompt'))
        self.assertEqual(blocked, {})

    def test_disabled_hook_list_is_subtracted_from_the_profile(self) -> None:
        cfg = self.enable('full')
        os.environ['SEAMEM_DISABLED_HOOKS'] = 'session-start, Stop'
        with mock.patch.object(hooks, '_prompt_recall', return_value=BLOCK):
            self.assertEqual(hooks.handle('session-start', self.event('session-start')), {})
            self.assertEqual(hooks.handle('stop', self.event('stop')), {})
            injected = hooks.handle('user-prompt-submit', self.event('user-prompt-submit'))
        self.assertEqual(injected['hookSpecificOutput']['additionalContext'], BLOCK)
        self.assertFalse(cfg.db_path.exists())
        self.assertEqual(hooks.handle('pre-compact', self.event('pre-compact')), {})
        state = json.loads((Path(cfg.state_dir) / 'state.json').read_text(encoding='utf-8'))
        self.assertIn('anchor', state)


class CoexistenceTests(InertTestCase):
    def test_standard_degrades_to_ingest_and_pre_compact(self) -> None:
        self.write_claude_mem(scope='user')
        cfg = self.enable('standard')
        with mock.patch.object(hooks, '_card', return_value='session card'), \
                mock.patch.object(hooks, '_prompt_recall', return_value=BLOCK) as recall:
            self.assertEqual(hooks.handle('session-start', self.event('session-start')), {})
            self.assertEqual(hooks.handle('user-prompt-submit',
                                          self.event('user-prompt-submit')), {})
        recall.assert_not_called()
        self.assertFalse(cfg.db_path.exists())
        self.assertEqual(hooks.handle('pre-compact', self.event('pre-compact')), {})
        state = json.loads((Path(cfg.state_dir) / 'state.json').read_text(encoding='utf-8'))
        self.assertIn('anchor', state)
        with mock.patch.object(hooks.subprocess, 'Popen'):
            hooks.handle('stop', self.event('stop'))
        self.assertEqual(self.records(), ['u1', 'a1'])
        log = (Path(cfg.state_dir) / 'logs' / 'hooks.log').read_text(encoding='utf-8')
        self.assertIn('coexisting with claude-mem', log)

    def test_project_scope_coexistence_also_degrades(self) -> None:
        self.write_claude_mem(scope='project', project_path=str(self.project))
        self.enable('standard')
        self.assertEqual(hooks.handle('session-start', self.event('session-start')), {})

    def test_project_scope_for_another_project_is_ignored(self) -> None:
        self.write_claude_mem(scope='project', project_path=str(self.home / 'other-project'))
        self.enable('standard')
        with mock.patch.object(hooks, '_card', return_value='session card'):
            start = hooks.handle('session-start', self.event('session-start'))
        self.assertEqual(start['hookSpecificOutput']['additionalContext'], 'session card')

    def test_full_restores_card_and_injection(self) -> None:
        self.write_claude_mem(scope='user')
        self.enable('full')
        with mock.patch.object(hooks, '_card', return_value='session card'), \
                mock.patch.object(hooks, '_prompt_recall', return_value=BLOCK):
            start = hooks.handle('session-start', self.event('session-start'))
            prompt = hooks.handle('user-prompt-submit', self.event('user-prompt-submit'))
        self.assertEqual(start['hookSpecificOutput']['additionalContext'], 'session card')
        self.assertEqual(prompt['hookSpecificOutput']['additionalContext'], BLOCK)


if __name__ == '__main__':
    unittest.main()
