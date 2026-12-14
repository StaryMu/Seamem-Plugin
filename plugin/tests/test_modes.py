"""Three-mode selection: config defaults, CLI, MCP routing and hook policy."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import (  # noqa: E402
    cli, config, hooks, install as installer, lifecycle, mcp,
)


class ModeCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.project = self.tmp / 'project'
        self.project.mkdir()
        self.home = self.tmp / 'home'
        self.state = self.tmp / 'state'
        self.home.mkdir()
        self.plugin_root = self.tmp / 'fake-plugin'
        (self.plugin_root / '.claude-plugin').mkdir(parents=True)
        (self.plugin_root / '.claude-plugin' / 'plugin.json').write_text(
            json.dumps({'name': 'seamem', 'version': '0.2.0'}), encoding='utf-8')
        (self.plugin_root / 'bin').mkdir()
        environment = {
            'HOME': str(self.home), 'USERPROFILE': str(self.home),
            'SEAMEM_HOME': str(self.state), 'SEAMEM_PROJECT': str(self.project),
            'SEAMEM_PLUGIN_ROOT': str(self.plugin_root),
            'CODEX_HOME': str(self.home / '.codex'),
        }
        patcher = mock.patch.dict(os.environ, environment, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for key in ('SEAMEM_HOOK_PROFILE', 'SEAMEM_DISABLED_HOOKS',
                    'SEAMEM_DEEP_BASE_URL', 'SEAMEM_DEEP_API_KEY', 'SEAMEM_DEEP_MODEL'):
            os.environ.pop(key, None)
        self.boot = mock.patch.object(installer.bootstrap, 'bootstrap',
                                      return_value={'ok': True, 'detail': 'mocked'})
        self.bootstrap = self.boot.start()
        self.addCleanup(self.boot.stop)

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def configured(self, *, mode: str = 'fast', enabled: bool = True) -> config.Config:
        return config.update(config.load(self.project), enabled=enabled, mode=mode)

    def config_path(self) -> Path:
        return Path(config.state_dir_for(self.project)) / 'config.json'

    def make_transcript(self, name: str = 'sess-modes.jsonl') -> Path:
        path = self.project / name
        path.write_text(json.dumps({
            'type': 'user', 'message': {'role': 'user', 'content': 'first memory line'},
            'uuid': 'u1', 'sessionId': 'sess-modes', 'timestamp': 't0',
            'cwd': str(self.project)}) + '\n', encoding='utf-8')
        return path


class ConfigModeTests(ModeCase):
    def test_fresh_config_defaults_to_fast(self) -> None:
        loaded = config.load(self.project)
        self.assertFalse(loaded.enabled)
        self.assertEqual(loaded.mode, 'fast')

    def test_unknown_mode_is_rejected(self) -> None:
        loaded = config.load(self.project)
        with self.assertRaises(ValueError):
            config.update(loaded, mode='turbo')

    def test_unknown_stored_mode_falls_back_to_fast(self) -> None:
        loaded = config.load(self.project)
        path = Path(loaded.state_dir) / 'config.json'
        raw = json.loads(path.read_text(encoding='utf-8'))
        raw['mode'] = 'turbo'
        path.write_text(json.dumps(raw), encoding='utf-8')
        self.assertEqual(config.find(self.project).mode, 'fast')

    def test_update_forces_enabled_false_when_mode_is_off(self) -> None:
        loaded = config.load(self.project)
        updated = config.update(loaded, enabled=True, mode='off')
        self.assertFalse(updated.enabled)
        self.assertEqual(updated.mode, 'off')
        stored = config.find(self.project)
        self.assertFalse(stored.enabled)
        self.assertEqual(stored.mode, 'off')

    def test_stored_off_mode_normalizes_enabled_false(self) -> None:
        loaded = config.load(self.project)
        path = Path(loaded.state_dir) / 'config.json'
        raw = json.loads(path.read_text(encoding='utf-8'))
        raw['enabled'] = True
        raw['mode'] = 'off'
        path.write_text(json.dumps(raw), encoding='utf-8')
        current = config.find(self.project)
        self.assertIsNotNone(current)
        self.assertFalse(current.enabled)
        self.assertEqual(current.mode, 'off')

    def test_auto_enable_uses_global_default_mode(self) -> None:
        config.set_auto_enable(True)
        settings = config.settings_path()
        values = json.loads(settings.read_text(encoding='utf-8'))
        values['default_mode'] = 'paper'
        settings.write_text(json.dumps(values), encoding='utf-8')
        loaded = config.find_or_enable(self.project)
        self.assertIsNotNone(loaded)
        self.assertTrue(loaded.enabled)
        self.assertEqual(loaded.mode, 'paper')

    def test_auto_enable_off_keeps_project_off(self) -> None:
        config.set_auto_enable(True)
        settings = config.settings_path()
        values = json.loads(settings.read_text(encoding='utf-8'))
        values['default_mode'] = 'off'
        settings.write_text(json.dumps(values), encoding='utf-8')
        loaded = config.find_or_enable(self.project)
        self.assertIsNotNone(loaded)
        self.assertFalse(loaded.enabled)
        self.assertEqual(loaded.mode, 'off')


class ConfigRecoveryTests(ModeCase):
    def test_load_recovers_from_a_non_object_config(self) -> None:
        config.load(self.project)
        path = self.config_path()
        path.write_text('[]', encoding='utf-8')
        recovered = config.load(self.project)
        self.assertEqual((recovered.enabled, recovered.mode), (False, 'fast'))
        self.assertTrue(list(path.parent.glob('config.json.corrupt-*')))
        self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['mode'], 'fast')

    def test_load_recovers_from_invalid_json(self) -> None:
        config.load(self.project)
        path = self.config_path()
        path.write_text('{not json', encoding='utf-8')
        recovered = config.load(self.project)
        self.assertEqual((recovered.enabled, recovered.mode), (False, 'fast'))
        quarantined = list(path.parent.glob('config.json.corrupt-*'))
        self.assertTrue(quarantined)
        self.assertEqual(quarantined[0].read_text(encoding='utf-8'), '{not json')


class CliModeTests(ModeCase):
    def test_install_dry_run_reports_requested_mode(self) -> None:
        code, out, err = self.run_cli('install', 'claude-code', '--project', str(self.project),
                                      '--no-apply', '--dry-run', '--mode', 'paper')
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload['mode'], 'paper')

    def test_enable_persists_fast_paper_and_off(self) -> None:
        for mode in ('fast', 'paper'):
            with self.subTest(mode=mode):
                code, out, err = self.run_cli('enable', '--project', str(self.project),
                                              '--mode', mode)
                self.assertEqual(code, 0, err)
                payload = json.loads(out)
                self.assertEqual((payload['enabled'], payload['mode']), (True, mode))
                current = config.find(self.project)
                self.assertEqual((current.enabled, current.mode), (True, mode))
        code, out, err = self.run_cli('enable', '--project', str(self.project), '--mode', 'off')
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual((payload['enabled'], payload['mode']), (False, 'off'))
        current = config.find(self.project)
        self.assertEqual((current.enabled, current.mode), (False, 'off'))

    def test_enable_without_mode_on_a_disabled_project_uses_fast(self) -> None:
        config.update(config.load(self.project), mode='off')
        self.assertFalse(config.find(self.project).enabled)
        code, out, err = self.run_cli('enable', '--project', str(self.project))
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual((payload['enabled'], payload['mode']), (True, 'fast'))
        self.assertEqual(config.find(self.project).mode, 'fast')

    def test_disable_turns_mode_off(self) -> None:
        self.configured(mode='paper')
        code, out, err = self.run_cli('disable', '--project', str(self.project))
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual((payload['enabled'], payload['mode']), (False, 'off'))

    def test_install_without_mode_preserves_existing_paper(self) -> None:
        self.configured(mode='paper')
        code, out, err = self.run_cli('install', 'claude-code', '--project', str(self.project),
                                      '--no-apply', '--dry-run')
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)['mode'], 'paper')

    def test_dry_run_writes_no_state_and_reports_minimal(self) -> None:
        code, out, err = self.run_cli('enable', '--project', str(self.project), '--dry-run')
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload['hook_profile'], 'minimal')
        self.assertFalse(config.state_dir_for(self.project).exists())
        self.assertFalse(self.config_path().exists())

    def test_dry_run_off_writes_nothing(self) -> None:
        code, out, err = self.run_cli('enable', '--project', str(self.project),
                                      '--mode', 'off', '--dry-run')
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual((payload['enabled'], payload['mode']), (False, 'off'))
        self.assertFalse(config.state_dir_for(self.project).exists())

    def test_dry_run_profile_uses_existing_config(self) -> None:
        config.update(config.load(self.project), enabled=True, hook_profile='full')
        code, out, err = self.run_cli('enable', '--project', str(self.project), '--dry-run')
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)['hook_profile'], 'full')


class InstallModeTests(ModeCase):
    def test_enable_project_returns_none_for_off_and_root_for_paper_fast(self) -> None:
        plan = lifecycle.InstallPlan('claude-code', '0.0.0', False)
        self.assertIsNone(installer._enable_project(str(self.project), plan, False,
                                                    'claude-code', 'off'))
        stored = config.find(self.project)
        self.assertEqual((stored.enabled, stored.mode), (False, 'off'))
        for mode in ('paper', 'fast'):
            with self.subTest(mode=mode):
                plan = lifecycle.InstallPlan('claude-code', '0.0.0', False)
                result = installer._enable_project(str(self.project), plan, False,
                                                   'claude-code', mode)
                self.assertEqual(result, str(self.project.resolve()))
                stored = config.find(self.project)
                self.assertEqual((stored.enabled, stored.mode), (True, mode))

    def test_install_passes_the_paper_flag_to_bootstrap(self) -> None:
        installer.install('claude-code', project=str(self.project), mode='paper')
        self.bootstrap.assert_called_once()
        self.assertTrue(self.bootstrap.call_args.kwargs['paper'])
        self.bootstrap.reset_mock()
        installer.install('claude-code', project=str(self.project), mode='fast')
        self.bootstrap.assert_called_once()
        self.assertFalse(self.bootstrap.call_args.kwargs['paper'])

    def test_install_off_reports_disabled_and_skips_the_watch_service(self) -> None:
        with mock.patch.object(installer.service, 'install_for_project') as install_service:
            result = installer.install('codex', project=str(self.project), watch=True,
                                       apply=True, mode='off')
        install_service.assert_not_called()
        self.assertIsNone(result['project'])
        self.assertEqual(result['mode'], 'off')
        self.assertIsNone(result['service'])
        self.assertTrue(any('project disabled' in line for line in result['summary']))
        self.assertTrue(any('watch skipped' in line for line in result['summary']))
        self.assertTrue(any('project disabled' in note for note in result['notes']))
        stored = config.find(self.project)
        self.assertEqual((stored.enabled, stored.mode), (False, 'off'))

    def test_sandbox_install_off_leaves_the_existing_project_unchanged(self) -> None:
        self.configured(mode='paper')
        for dry_run in (True, False):
            with self.subTest(dry_run=dry_run):
                result = installer.install('claude-code', project=str(self.project),
                                           no_apply=True, mode='off', dry_run=dry_run)
                stored = config.find(self.project)
                self.assertEqual((stored.enabled, stored.mode), (True, 'paper'))
                self.assertIsNone(result['project'])
                self.assertEqual(result['mode'], 'off')
                messages = [*result['summary'], *result['notes']]
                self.assertFalse(any('project disabled' in message for message in messages))
                self.assertFalse(any('watch skipped' in message for message in messages))
                self.assertTrue(any('left unchanged (sandbox)' in message
                                    for message in result['summary']))


class McpModeTests(ModeCase):
    def test_fast_mode_uses_bm25_path(self) -> None:
        self.configured(mode='fast')
        with mock.patch.object(mcp, '_seamem_recall_deep') as deep:
            text, is_error = mcp._seamem_search({'query': 'sqlite migration'})
        deep.assert_not_called()
        self.assertFalse(is_error)
        self.assertIn('trace', text)

    def test_paper_mode_routes_to_paper_recall(self) -> None:
        self.configured(mode='paper')
        with mock.patch.object(mcp, '_seamem_recall_deep',
                               return_value=('{"answer": "paper"}', False)) as deep:
            text, is_error = mcp._seamem_search({'query': 'sqlite migration'})
        self.assertFalse(is_error)
        self.assertEqual(text, '{"answer": "paper"}')
        self.assertEqual(deep.call_args.args[0]['question'], 'sqlite migration')
        self.assertIs(deep.call_args.args[0]['allow_large'], False)

    def test_disabled_project_is_not_searched(self) -> None:
        self.configured(mode='off')
        text, is_error = mcp._seamem_search({'query': 'sqlite migration'})
        self.assertTrue(is_error)
        self.assertIn('project_disabled', text)

    def test_all_four_tools_refuse_when_the_project_is_off(self) -> None:
        self.configured(mode='off')
        calls = {
            'seamem_search': {'query': 'sqlite migration'},
            'seamem_recall_deep': {'question': 'what did we decide?'},
            'seamem_remember': {'text': 'decision: keep sqlite'},
            'seamem_stats': {},
        }
        for name, arguments in calls.items():
            with self.subTest(tool=name):
                result = mcp._tools_call({'name': name, 'arguments': arguments})
                self.assertTrue(result.get('isError'), result)
                text = result['content'][0]['text']
                self.assertEqual(json.loads(text)['error'], 'project_disabled')
        cfg = config.find(self.project)
        self.assertFalse(Path(cfg.db_path).exists())
        self.assertFalse((Path(cfg.state_dir) / 'shards').exists())

    def test_remember_with_auto_enable_off_creates_no_project_state(self) -> None:
        config.set_auto_enable(False)
        result = mcp._tools_call({'name': 'seamem_remember',
                                  'arguments': {'text': 'note one'}})
        self.assertTrue(result.get('isError'))
        self.assertIn('project not initialized', result['content'][0]['text'])
        self.assertFalse(config.state_dir_for(self.project).exists())

    def test_remember_with_auto_enable_on_creates_an_enabled_project(self) -> None:
        config.set_auto_enable(True)
        result = mcp._tools_call({'name': 'seamem_remember',
                                  'arguments': {'text': 'note one'}})
        self.assertNotIn('isError', result)
        stored = config.find(self.project)
        self.assertIsNotNone(stored)
        self.assertTrue(stored.enabled)
        self.assertEqual(stored.mode, 'fast')
        self.assertTrue(Path(stored.db_path).is_file())

    def test_remember_still_works_for_an_enabled_project(self) -> None:
        self.configured(mode='fast')
        result = mcp._tools_call({'name': 'seamem_remember',
                                  'arguments': {'text': 'note one'}})
        self.assertNotIn('isError', result)
        payload = json.loads(result['content'][0]['text'])
        self.assertTrue(payload['stored'])
        self.assertTrue(Path(config.find(self.project).db_path).is_file())

    def test_paper_deep_unavailable_points_at_fast_switch(self) -> None:
        self.configured(mode='paper')
        text, is_error = mcp._seamem_recall_deep({'question': 'what did we decide?'})
        self.assertTrue(is_error)
        payload = json.loads(text)
        self.assertEqual(payload['error'], 'deep_recall_unavailable')
        self.assertIsNone(payload['available_tool'])
        self.assertIn('SEAMEM_DEEP_BASE_URL', payload['detail'])
        self.assertIn('enable --mode fast', payload['detail'])

    def test_mcp_deep_ignores_the_process_wide_large_override(self) -> None:
        self.configured(mode='fast')
        import types
        fake = types.SimpleNamespace(is_configured=lambda: True,
                                     recall=mock.Mock(return_value={'mode': 'deep'}))
        with mock.patch.object(mcp, '_sibling', return_value=fake), \
                mock.patch.dict(os.environ, {'SEAMEM_DEEP_ALLOW_LARGE': '1'}, clear=False):
            mcp._seamem_recall_deep({'question': 'why sqlite?'})
        self.assertIs(fake.recall.call_args.kwargs['allow_large'], False)

    def test_mcp_deep_can_opt_in_per_call(self) -> None:
        self.configured(mode='fast')
        import types
        fake = types.SimpleNamespace(is_configured=lambda: True,
                                     recall=mock.Mock(return_value={'mode': 'deep'}))
        with mock.patch.object(mcp, '_sibling', return_value=fake), \
                mock.patch.dict(os.environ, {'SEAMEM_DEEP_ALLOW_LARGE': '0'}, clear=False):
            mcp._seamem_recall_deep({'question': 'why sqlite?', 'allow_large': True})
        self.assertIs(fake.recall.call_args.kwargs['allow_large'], True)

    def test_stats_reports_mode(self) -> None:
        self.configured(mode='paper')
        text, is_error = mcp._seamem_stats({})
        self.assertFalse(is_error)
        self.assertEqual(json.loads(text)['mode'], 'paper')


class HookModeTests(ModeCase):
    def test_paper_mode_injects_pointer_not_fast_evidence(self) -> None:
        self.configured(mode='paper')
        result = hooks._user_prompt_submit({'prompt': 'what did we decide about the database?', 'cwd': str(self.project)})
        context = result.get('hookSpecificOutput', {}).get('additionalContext', '')
        self.assertIn('seamem_search', context)
        self.assertIn('SeaMem', context)

    def test_paper_session_start_does_not_inject_the_fast_card(self) -> None:
        config.update(config.load(self.project), enabled=True, mode='paper',
                      hook_profile='full')
        transcript = self.make_transcript()
        with mock.patch.object(hooks, '_card', return_value='FAST SESSION CARD') as card:
            result = hooks.handle('session-start', {
                'cwd': str(self.project), 'transcript_path': str(transcript),
                'session_id': 'sess-modes'})
        self.assertEqual(result, {})
        card.assert_not_called()
        self.assertTrue(Path(config.load(self.project).db_path).is_file())

    def test_enable_mode_off_makes_all_four_hooks_inert(self) -> None:
        code, _out, err = self.run_cli('enable', '--project', str(self.project), '--mode', 'off')
        self.assertEqual(code, 0, err)
        transcript = self.make_transcript()
        events = {
            'session-start': {'cwd': str(self.project), 'transcript_path': str(transcript),
                              'session_id': 'sess-modes'},
            'user-prompt-submit': {
                'cwd': str(self.project),
                'prompt': 'what did we decide about the database last time?'},
            'stop': {'cwd': str(self.project), 'transcript_path': str(transcript),
                     'session_id': 'sess-modes'},
            'pre-compact': {'cwd': str(self.project), 'transcript_path': str(transcript),
                            'session_id': 'sess-modes'},
        }
        for name, event in events.items():
            with self.subTest(event=name):
                self.assertEqual(hooks.handle(name, event), {})
        cfg = config.find(self.project)
        self.assertFalse(Path(cfg.db_path).exists())

    def test_off_project_has_no_hook_output(self) -> None:
        self.configured(mode='off')
        self.assertEqual(hooks._user_prompt_submit({'prompt': 'what did we decide about the database?', 'cwd': str(self.project)}), {})
        self.assertEqual(hooks._session_start({'source': 'startup', 'cwd': str(self.project)}), {})


if __name__ == '__main__':
    unittest.main()
