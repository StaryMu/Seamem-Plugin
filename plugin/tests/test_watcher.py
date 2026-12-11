"""Watcher tests over synthetic Codex rollouts in a temp CODEX_HOME."""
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

from seamem_plugin import cli, config, watcher  # noqa: E402
from seamem_plugin.store import Store  # noqa: E402


def _line(entry: dict) -> str:
    return json.dumps(entry, ensure_ascii=False) + '\n'


def _entries() -> list[dict]:
    return [
        {'timestamp': 't0', 'type': 'session_meta',
         'payload': {'id': 'cx-watch', 'cwd': '/work'}},
        {'timestamp': 't1', 'type': 'response_item', 'payload': {
            'type': 'message', 'role': 'user',
            'content': [{'type': 'input_text', 'text': 'fix the watcher bug'}]}},
        {'timestamp': 't2', 'type': 'event_msg', 'payload': {
            'type': 'agent_message', 'message': 'watcher fixed'}},
    ]


class WatcherCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / 'home'
        self.state = self.tmp / 'state'
        self.project = self.tmp / 'project'
        self.codex_home = self.tmp / 'codex'
        self.home.mkdir()
        self.project.mkdir()
        self.sessions = self.codex_home / 'sessions' / '2026' / '12' / '11'
        self.sessions.mkdir(parents=True)
        self.rollout = self.sessions / 'rollout-2026-12-11T00-00-00-cx-watch.jsonl'
        self.rollout.write_text(''.join(_line(entry) for entry in _entries()), encoding='utf-8')
        environment = {'HOME': str(self.home), 'USERPROFILE': str(self.home),
                       'SEAMEM_HOME': str(self.state), 'CODEX_HOME': str(self.codex_home)}
        patcher = mock.patch.dict(os.environ, environment, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.cfg = config.load(str(self.project), 'codex')

    def record_count(self) -> int:
        with Store(self.cfg.db_path) as store:
            return int(store.db.execute('SELECT COUNT(*) FROM records').fetchone()[0])

    def append(self, entry: dict) -> None:
        with self.rollout.open('a', encoding='utf-8') as stream:
            stream.write(_line(entry))


class ScanTests(WatcherCase):
    def test_scan_sessions_is_recursive_and_newest_first(self) -> None:
        older = self.sessions.parent / 'older.jsonl'
        older.write_text('', encoding='utf-8')
        os.utime(older, (1, 1))
        files = watcher.scan_sessions(self.codex_home)
        self.assertEqual(files[0], self.rollout)
        self.assertEqual(files[-1], older)

    def test_scan_sessions_without_a_sessions_dir_is_empty(self) -> None:
        self.assertEqual(watcher.scan_sessions(self.tmp / 'missing'), [])


class WatchTests(WatcherCase):
    def test_once_ingests_then_resumes_from_stored_offsets(self) -> None:
        first = watcher.watch(self.cfg, once=True, spawn=False)
        self.assertEqual(first['files_scanned'], 1)
        self.assertEqual(first['records_inserted'], 2)
        self.assertEqual(first['sessions_gained'], 1)
        self.assertEqual(first['errors'], [])
        self.assertEqual(self.record_count(), 2)

        second = watcher.watch(self.cfg, once=True, spawn=False)
        self.assertEqual(second['records_inserted'], 0)
        self.assertEqual(self.record_count(), 2)

        self.append({'timestamp': 't3', 'type': 'event_msg', 'payload': {
            'type': 'agent_message', 'message': 'one more line'}})
        third = watcher.watch(self.cfg, once=True, spawn=False)
        self.assertEqual(third['records_inserted'], 1)
        self.assertEqual(self.record_count(), 3)

    def test_spawn_uses_the_stop_hook_build_command(self) -> None:
        with mock.patch.object(watcher.subprocess, 'Popen') as popen:
            summary = watcher.watch(self.cfg, once=True, spawn=True)
        self.assertEqual(summary['sessions_built'], 1)
        self.assertEqual(summary['errors'], [])
        popen.assert_called_once()
        command = popen.call_args.args[0]
        self.assertIn('build', command)
        self.assertIn('--session', command)
        self.assertIn('cx-watch', command)
        self.assertIn('--project', command)
        self.assertIn(self.cfg.project_root, command)
        self.assertIn('--harness', command)
        self.assertIn('codex', command)
        self.assertIs(popen.call_args.kwargs['start_new_session'], True)
        self.assertEqual(popen.call_args.kwargs['stdout'], watcher.subprocess.DEVNULL)
        self.assertEqual(popen.call_args.kwargs['stderr'], watcher.subprocess.DEVNULL)

    def test_spawn_false_never_starts_a_build(self) -> None:
        with mock.patch.object(watcher.subprocess, 'Popen') as popen:
            summary = watcher.watch(self.cfg, once=True, spawn=False)
        popen.assert_not_called()
        self.assertEqual(summary['sessions_built'], 0)

    def test_max_cycles_sleeps_between_cycles(self) -> None:
        with mock.patch.object(watcher.time, 'sleep') as sleep:
            summary = watcher.watch(self.cfg, interval=0, max_cycles=2, spawn=False)
        self.assertEqual(summary['cycles'], 2)
        self.assertEqual(self.record_count(), 2)
        self.assertEqual(sleep.call_count, 1)

    def test_cli_watch_once_prints_the_summary(self) -> None:
        out = io.StringIO()
        with mock.patch.object(watcher.subprocess, 'Popen') as popen:
            with contextlib.redirect_stdout(out):
                code = cli.main(['watch', '--harness', 'codex', '--once',
                                 '--project', str(self.project)])
        self.assertEqual(code, 0)
        popen.assert_called_once()
        summary = json.loads(out.getvalue())
        self.assertEqual(summary['files_scanned'], 1)
        self.assertEqual(summary['records_inserted'], 2)
        self.assertEqual(summary['cycles'], 1)


if __name__ == '__main__':
    unittest.main()
