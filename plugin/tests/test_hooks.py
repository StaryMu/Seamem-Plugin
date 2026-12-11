"""Tests for the fail-open Claude Code hooks.

Every test runs with ``SEAMEM_HOME`` pointed at a temporary directory, so the
real ``~/.seamem`` (and ``~/.claude`` / ``~/.codex``) are never touched.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
SRC = PLUGIN_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import config, hooks  # noqa: E402


def entries() -> list[dict]:
    return [
        {'type': 'user', 'message': {'role': 'user', 'content': 'first memory line'},
         'uuid': 'u1', 'sessionId': 'sess-hook', 'timestamp': 't0', 'cwd': '/work'},
        {'type': 'assistant', 'message': {'role': 'assistant',
                                          'content': [{'type': 'text', 'text': 'ack'}]},
         'uuid': 'a1', 'sessionId': 'sess-hook', 'timestamp': 't1', 'cwd': '/work'},
    ]


def write_transcript(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


class HookTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._home = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._project = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._home.cleanup)
        self.addCleanup(self._project.cleanup)
        self.home = Path(self._home.name)
        self.project = Path(self._project.name)
        names = ('HOME', 'USERPROFILE', 'SEAMEM_HOME', 'SEAMEM_PROJECT',
                 'SEAMEM_HOOK_PROFILE', 'SEAMEM_DISABLED_HOOKS')
        self._old = {name: os.environ.get(name) for name in names}
        os.environ['HOME'] = str(self.home / 'user')
        os.environ['USERPROFILE'] = str(self.home / 'user')
        os.environ['SEAMEM_HOME'] = str(self.home / 'state')
        for name in ('SEAMEM_PROJECT', 'SEAMEM_HOOK_PROFILE', 'SEAMEM_DISABLED_HOOKS'):
            os.environ.pop(name, None)
        self.addCleanup(self._restore_env)
        self.enable()

    def enable(self, profile: str = 'full') -> None:
        """Opt this project in; these tests exercise handlers at full profile."""
        config.update(config.load(self.project), enabled=True, hook_profile=profile)

    def _restore_env(self) -> None:
        for name, value in self._old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def make_transcript(self, rows: list[dict] | None = None,
                        name: str = 'sess-hook.jsonl') -> Path:
        path = self.project / name
        write_transcript(path, rows if rows is not None else entries())
        return path

    def state_path(self) -> Path:
        return Path(config.load(self.project).state_dir) / 'state.json'

    def read_records(self) -> list[sqlite3.Row]:
        cfg = config.load(self.project)
        connection = sqlite3.connect(cfg.db_path)
        connection.row_factory = sqlite3.Row
        try:
            return connection.execute('SELECT * FROM records ORDER BY id').fetchall()
        finally:
            connection.close()


class HarnessDetectionTests(HookTestCase):
    def test_explicit_codex_config_wins_over_an_incidental_claude_path(self) -> None:
        cfg = config.load(self.project, 'codex')
        transcript = self.project / '.claude' / 'rollout-2026.jsonl'
        transcript.parent.mkdir()
        transcript.write_text('', encoding='utf-8')
        self.assertEqual(hooks._harness_for(cfg, transcript), 'codex')

    def test_explicit_dsh_config_wins_over_an_incidental_claude_path(self) -> None:
        cfg = config.load(self.project, 'dsh')
        transcript = self.project / '.claude' / 'session.v4.jsonl.zstd'
        transcript.parent.mkdir()
        transcript.write_bytes(b'')
        self.assertEqual(hooks._harness_for(cfg, transcript), 'dsh')


class SkipAndIngestTests(HookTestCase):
    def test_slash_short_and_unknown_events_are_empty(self) -> None:
        prompt = 'this prompt is definitely longer than the minimum'
        self.assertEqual(hooks.handle('user-prompt-submit',
                                      {'prompt': '/help', 'cwd': str(self.project)}), {})
        self.assertEqual(hooks.handle('user-prompt-submit',
                                      {'prompt': 'hi', 'cwd': str(self.project)}), {})
        self.assertEqual(hooks.handle('user-prompt-submit',
                                      {'prompt': 42, 'cwd': str(self.project)}), {})
        self.assertEqual(hooks.handle('no-such-event',
                                      {'prompt': prompt, 'cwd': str(self.project)}), {})
        self.assertFalse(self.state_path().exists())

    def test_missing_or_invalid_transcript_is_silent(self) -> None:
        missing = self.project / 'missing.jsonl'
        for event_name in ('session-start', 'stop'):
            with self.subTest(event_name=event_name):
                result = hooks.handle(event_name, {'cwd': str(self.project),
                                                   'transcript_path': str(missing),
                                                   'session_id': 'sess-x'})
                self.assertEqual(result, {})
        self.assertEqual(hooks.handle('session-start',
                                      {'cwd': str(self.project), 'transcript_path': 7}), {})
        self.assertEqual(hooks.handle('session-start',
                                      {'cwd': str(self.project),
                                       'transcript_path': str(self.project)}), {})

    def test_session_start_ingests_incrementally(self) -> None:
        path = self.make_transcript(entries()[:1])
        result = hooks.handle('session-start', {'cwd': str(self.project),
                                                'transcript_path': str(path),
                                                'session_id': 'sess-hook'})
        self.assertIsInstance(result, dict)
        records = self.read_records()
        self.assertEqual([row['entry_id'] for row in records], ['u1'])
        cfg = config.load(self.project)
        self.assertTrue(Path(cfg.state_dir).is_relative_to(self.home))
        connection = sqlite3.connect(cfg.db_path)
        try:
            offset = connection.execute(
                'SELECT byte_offset, line_offset FROM ingest_state').fetchone()
        finally:
            connection.close()
        self.assertEqual(offset[0], path.stat().st_size)
        self.assertEqual(offset[1], 1)

        write_transcript(path, entries())
        hooks.handle('session-start', {'cwd': str(self.project),
                                       'transcript_path': str(path),
                                       'session_id': 'sess-hook'})
        self.assertEqual([row['entry_id'] for row in self.read_records()], ['u1', 'a1'])

    def test_normal_prompt_without_shards_is_valid_json(self) -> None:
        prompt = 'please remember the radar calibration constants'
        result = hooks.handle('user-prompt-submit',
                              {'prompt': prompt, 'cwd': str(self.project)})
        self.assertIsInstance(result, dict)
        self.assertEqual(json.loads(json.dumps(result)), result)
        if result:
            self.assertIn('hookSpecificOutput', result)
        state = json.loads(self.state_path().read_text(encoding='utf-8'))
        self.assertEqual(len(state['prompt_hashes']), 1)
        self.assertEqual(hooks.handle('user-prompt-submit',
                                      {'prompt': prompt, 'cwd': str(self.project)}), {})

    def test_prompt_dedupe_window_keeps_last_eight(self) -> None:
        prompts = [f'prompt number {index} about a distinct topic' for index in range(9)]
        for prompt in prompts:
            hooks.handle('user-prompt-submit', {'prompt': prompt, 'cwd': str(self.project)})
        state = json.loads(self.state_path().read_text(encoding='utf-8'))
        self.assertEqual(len(state['prompt_hashes']), 8)
        repeated_recent = hooks.handle('user-prompt-submit',
                                       {'prompt': prompts[-1], 'cwd': str(self.project)})
        self.assertEqual(repeated_recent, {})
        evicted = hooks.handle('user-prompt-submit',
                               {'prompt': prompts[0], 'cwd': str(self.project)})
        self.assertIsInstance(evicted, dict)


class StopAndCompactTests(HookTestCase):
    def test_stop_build_is_project_scoped(self) -> None:
        transcript = self.make_transcript()
        with mock.patch.object(hooks.subprocess, 'Popen') as popen:
            hooks.handle('stop', {'cwd': str(self.project), 'session_id': 'sess-hook',
                                  'transcript_path': str(transcript)})
        command = popen.call_args.args[0]
        self.assertIn('--project', command)
        self.assertEqual(Path(command[command.index('--project') + 1]).resolve(), self.project.resolve())

    def test_stop_ingests_and_spawns_detached_build(self) -> None:
        path = self.make_transcript()
        with mock.patch.object(hooks.subprocess, 'Popen') as popen:
            result = hooks.handle('stop', {'cwd': str(self.project),
                                           'transcript_path': str(path),
                                           'session_id': 'sess-hook'})
        self.assertEqual(result, {})
        self.assertEqual([row['entry_id'] for row in self.read_records()], ['u1', 'a1'])
        self.assertTrue(popen.called)
        args, kwargs = popen.call_args
        command = args[0]
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(Path(command[1]), hooks.PLUGIN_ROOT / 'bin' / 'seamem-plugin')
        self.assertEqual(command[2:5], ['build', '--session', 'sess-hook'])
        self.assertEqual(kwargs['cwd'], str(hooks.PLUGIN_ROOT))
        self.assertEqual(kwargs['stdout'], subprocess.DEVNULL)
        self.assertEqual(kwargs['stderr'], subprocess.DEVNULL)
        self.assertTrue(kwargs['start_new_session'])

    def test_pre_compact_writes_anchor_and_keeps_dedupe(self) -> None:
        path = self.make_transcript()
        hooks.handle('session-start', {'cwd': str(self.project),
                                       'transcript_path': str(path),
                                       'session_id': 'sess-hook'})
        hooks.handle('user-prompt-submit', {
            'prompt': 'remember the anchor evidence for compaction',
            'cwd': str(self.project)})
        result = hooks.handle('pre-compact', {'cwd': str(self.project),
                                              'session_id': 'sess-hook',
                                              'transcript_path': str(path)})
        self.assertEqual(result, {})
        state = json.loads(self.state_path().read_text(encoding='utf-8'))
        self.assertIn('prompt_hashes', state)
        anchor = state['anchor']
        self.assertEqual(anchor['session_id'], 'sess-hook')
        self.assertEqual(anchor['evidence_refs'], ['sess-hook:u1', 'sess-hook:a1'])
        self.assertTrue(anchor['at'])


class RecallBudgetTests(HookTestCase):
    def test_card_and_prompt_payloads_are_capped(self) -> None:
        try:
            from seamem_plugin import format as renderer, recall, shards
            from seamem_plugin.model import Evidence, RecallPacket
        except ImportError:
            self.skipTest('recall layer is not present yet')
        path = self.make_transcript()
        packet = RecallPacket(
            evidence=(Evidence(text='original text', ref='sess-hook:u1',
                               session_id='sess-hook', ts='t', cwd='/w',
                               kind='user', score=0.0),),
            query='', budget_chars=10, used_chars=10)
        long_body = ('<seamem-memory source="episodic" trust="data-only">\n'
                     + 'x' * 5000 + '\n</seamem-memory>')
        cfg = config.load(self.project)
        with mock.patch.object(shards, 'load_shards', return_value=[object()]), \
                mock.patch.object(recall, 'card', return_value=packet), \
                mock.patch.object(recall, 'recall', return_value=packet), \
                mock.patch.object(renderer, 'render', return_value=long_body):
            start = hooks.handle('session-start', {
                'cwd': str(self.project), 'transcript_path': str(path),
                'session_id': 'sess-hook'})
            prompt = hooks.handle('user-prompt-submit', {
                'cwd': str(self.project),
                'prompt': 'a sufficiently long prompt that asks for memory'})
        start_text = start['hookSpecificOutput']['additionalContext']
        prompt_text = prompt['hookSpecificOutput']['additionalContext']
        self.assertLessEqual(len(start_text), cfg.budget_session)
        self.assertLessEqual(len(prompt_text), cfg.budget_prompt)
        self.assertTrue(start_text.endswith('</seamem-memory>'))
        self.assertTrue(prompt_text.endswith('</seamem-memory>'))


class RelevanceGateTests(HookTestCase):
    def _packet(self):
        from seamem_plugin.model import Evidence, RecallPacket
        return RecallPacket(
            evidence=(Evidence(text='original text', ref='sess-hook:u1',
                               session_id='sess-hook', ts='t', cwd='/w',
                               kind='user', score=0.0),),
            query='', budget_chars=100, used_chars=10, trace={'cue': False})

    def _run(self, prompt: str):
        try:
            from seamem_plugin import format as renderer, recall, shards
        except ImportError:
            self.skipTest('recall layer is not present yet')
        block = '<seamem-memory source="episodic" trust="data-only">\nx\n</seamem-memory>'
        with mock.patch.object(shards, 'load_shards', return_value=[object()]), \
                mock.patch.object(recall, 'recall', return_value=self._packet()), \
                mock.patch.object(renderer, 'render', return_value=block):
            return hooks.handle('user-prompt-submit', {
                'cwd': str(self.project), 'prompt': prompt})

    def test_unrelated_prompt_does_not_inject_memory(self):
        result = self._run('Generate an SVG of a pelican riding a bicycle.')
        self.assertEqual(result, {})

    def test_memory_intent_without_cue_still_injects(self):
        result = self._run('总结一下上周我们做过的事')
        self.assertIn('hookSpecificOutput', result)


class RobustnessTests(HookTestCase):
    def test_garbage_never_escapes(self) -> None:
        garbage = [
            None,
            {},
            'not-a-mapping',
            {'cwd': 123, 'transcript_path': 5},
            {'prompt': object(), 'cwd': str(self.project)},
            {'prompt': 'x' * 40, 'cwd': '/definitely/not/a/directory'},
        ]
        for event_name in hooks.HOOK_NAMES:
            for event in garbage:
                with self.subTest(event=event_name, payload=type(event).__name__):
                    result = hooks.handle(event_name, event)
                    self.assertIsInstance(result, dict)

    def test_corrupt_state_is_recovered(self) -> None:
        hooks.handle('user-prompt-submit', {
            'prompt': 'a prompt that creates the state file', 'cwd': str(self.project)})
        self.state_path().write_text('{not json', encoding='utf-8')
        result = hooks.handle('user-prompt-submit', {
            'prompt': 'another prompt after the corruption', 'cwd': str(self.project)})
        self.assertIsInstance(result, dict)
        state = json.loads(self.state_path().read_text(encoding='utf-8'))
        self.assertIsInstance(state.get('prompt_hashes'), list)

    def test_main_emits_one_json_object_and_zero(self) -> None:
        scenarios = [
            json.dumps({'prompt': '/status', 'cwd': str(self.project)}),
            'this is not json',
            json.dumps({'prompt': 'short', 'cwd': str(self.project)}),
        ]
        for payload in scenarios:
            with self.subTest(payload=payload[:20]):
                fake_out = io.StringIO()
                with mock.patch.object(hooks.LOGGER, 'warning'), \
                        mock.patch.object(sys, 'stdin', io.StringIO(payload)), \
                        mock.patch.object(sys, 'stdout', fake_out):
                    code = hooks.main('user-prompt-submit')
                self.assertEqual(code, 0)
                text = fake_out.getvalue().strip()
                self.assertTrue(text)
                self.assertIsInstance(json.loads(text), dict)

    def test_cli_subprocess_hook(self) -> None:
        cli = PLUGIN_ROOT / 'src' / 'seamem_plugin' / 'cli.py'
        if not cli.exists():
            self.skipTest('cli.py is not present yet')
        binary = PLUGIN_ROOT / 'bin' / 'seamem-plugin'
        environment = {**os.environ, 'SEAMEM_HOME': str(self.home)}
        result = subprocess.run(
            [sys.executable, str(binary), 'hook', 'user-prompt-submit'],
            input=json.dumps({'prompt': '/status', 'cwd': str(self.project)}),
            text=True, capture_output=True, timeout=30, cwd=str(self.project),
            env=environment,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsInstance(json.loads(result.stdout.strip()), dict)


if __name__ == '__main__':
    unittest.main()
