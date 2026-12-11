"""DSH watcher tests: zstd sessions, incremental offsets, build spawning and caps."""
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

try:
    import zstandard
except ImportError:  # pragma: no cover - environment dependent
    zstandard = None

SESSION_TIME = 1735689600000


def events(session_id: str, text: str = 'fix the DSH watcher',
           cwd: str | None = None) -> list[dict]:
    cwd = cwd or os.environ.get('SEAMEM_TEST_CWD', '/work')
    return [
        {'type': 'session', 'version': 4, 'id': session_id,
         'createdAt': SESSION_TIME, 'cwd': cwd},
        {'type': 'user/message', 'seq': 0, 'time': SESSION_TIME + 1000,
         'data': {'content': [{'type': 'text', 'text': text}]}},
        {'type': 'assistant/message', 'seq': 1, 'time': SESSION_TIME + 2000,
         'data': {'message': {'role': 'assistant', 'content': [
             {'type': 'text', 'text': 'reading the file'},
             {'type': 'tool-call', 'id': 'call_1', 'name': 'Read',
              'arguments': '{"file_path": "/work/a.py"}'},
         ]}}},
        {'type': 'tool/result', 'seq': 2, 'time': SESSION_TIME + 3000,
         'data': {'message': {'toolCallId': 'call_1',
                              'content': [{'type': 'text', 'text': 'print(1)'}]}}},
    ]


def frame(*entries: dict) -> bytes:
    compressor = zstandard.ZstdCompressor()
    return b''.join(compressor.compress((json.dumps(entry) + '\n').encode('utf-8'))
                    for entry in entries)


@unittest.skipIf(zstandard is None, 'zstandard is not installed')
class DshWatchCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / 'home'
        self.state = self.tmp / 'state'
        self.project = self.tmp / 'project'
        self.dsh_home = self.tmp / 'dsh'
        self.codex_home = self.tmp / 'codex'
        self.home.mkdir()
        self.project.mkdir()
        self.session_dir = self.dsh_home / 'sessions' / 'workspace' / 'session-dsh-test'
        self.session_dir.mkdir(parents=True)
        self.archive = self.session_dir / 'session.v4.jsonl.zstd'
        self.archive.write_bytes(frame(*events('session-dsh-test', cwd=str(self.project))))
        environment = {
            'HOME': str(self.home), 'USERPROFILE': str(self.home),
            'SEAMEM_HOME': str(self.state), 'DSH_HOME': str(self.dsh_home),
            'CODEX_HOME': str(self.codex_home),
        }
        environment['SEAMEM_TEST_CWD'] = str(self.project)
        patcher = mock.patch.dict(os.environ, environment, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.cfg = config.update(config.load(str(self.project), 'dsh'), enabled=True)

    def append(self, entry: dict) -> None:
        with self.archive.open('ab') as stream:
            stream.write(frame(entry))

    def record_count(self) -> int:
        with Store(self.cfg.db_path) as store:
            return int(store.db.execute('SELECT COUNT(*) FROM records').fetchone()[0])

    def stored_session(self) -> tuple[str, int, int]:
        with Store(self.cfg.db_path) as store:
            row = store.db.execute(
                'SELECT s.session_id, i.byte_offset, i.line_offset FROM sessions s '
                'JOIN ingest_state i ON i.session_key=s.id WHERE s.harness=?', ('dsh',)).fetchone()
        return row['session_id'], int(row['byte_offset']), int(row['line_offset'])


class ScanTests(DshWatchCase):
    def test_scan_sessions_uses_the_dsh_pattern(self) -> None:
        stray = self.dsh_home / 'sessions' / 'workspace' / 'notes.jsonl'
        stray.write_text('{}\n', encoding='utf-8')
        files = watcher.scan_sessions(self.dsh_home, 'dsh')
        self.assertEqual(files, [self.archive])
        self.assertNotIn(stray, files)

    def test_codex_pattern_still_selects_jsonl(self) -> None:
        rollout = self.codex_home / 'sessions' / '2026' / 'rollout.jsonl'
        rollout.parent.mkdir(parents=True)
        rollout.write_text('{}\n', encoding='utf-8')
        self.assertEqual(watcher.scan_sessions(self.codex_home, 'codex'), [rollout])


class WatchTests(DshWatchCase):
    def test_once_ingests_and_groups_by_session_id(self) -> None:
        summary = watcher.watch(self.cfg, harness='dsh', once=True, spawn=False)
        self.assertEqual(summary['files_scanned'], 1)
        self.assertEqual(summary['records_inserted'], 4)
        self.assertEqual(summary['sessions_gained'], 1)
        self.assertEqual(summary['sessions_built'], 0)
        self.assertEqual(summary['builds_started'], 0)
        self.assertEqual(summary['max_builds'], 2)
        self.assertEqual(summary['errors'], [])
        self.assertEqual(self.record_count(), 4)
        self.assertEqual(self.stored_session(), ('session-dsh-test', 0, 4))

        with Store(self.cfg.db_path) as store:
            rows = store.db.execute(
                'SELECT s.session_id, r.kind, r.speaker, r.text FROM records r '
                'JOIN sessions s ON s.id=r.session_key ORDER BY r.id').fetchall()
        self.assertEqual({row['session_id'] for row in rows}, {'session-dsh-test'})
        self.assertEqual([row['kind'] for row in rows],
                         ['user', 'assistant', 'tool', 'tool'])
        self.assertEqual(rows[2]['speaker'], 'Read')
        self.assertEqual(rows[3]['text'], 'print(1)')

    def test_incremental_scan_continues_from_line_offset(self) -> None:
        watcher.watch(self.cfg, harness='dsh', once=True, spawn=False)
        self.append({'type': 'user/message', 'seq': 3, 'time': SESSION_TIME + 4000,
                     'data': {'content': [{'type': 'text', 'text': 'one more line'}]}})
        second = watcher.watch(self.cfg, harness='dsh', once=True, spawn=False)
        self.assertEqual(second['records_inserted'], 1)
        self.assertEqual(second['sessions_gained'], 1)
        self.assertEqual(self.record_count(), 5)
        self.assertEqual(self.stored_session(), ('session-dsh-test', 0, 5))
        third = watcher.watch(self.cfg, harness='dsh', once=True, spawn=False)
        self.assertEqual(third['records_inserted'], 0)

    def test_spawn_uses_the_build_command_with_dsh(self) -> None:
        with mock.patch.object(watcher.subprocess, 'Popen') as popen:
            summary = watcher.watch(self.cfg, harness='dsh', once=True, spawn=True)
        self.assertEqual(summary['sessions_built'], 1)
        self.assertEqual(summary['builds_started'], 1)
        self.assertEqual(summary['errors'], [])
        command = popen.call_args.args[0]
        for part in ('build', '--session', 'session-dsh-test', '--project',
                     os.path.realpath(self.project), '--harness', 'dsh'):
            self.assertIn(part, command)

    def test_cli_ingest_dsh_archive(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(['ingest', '--path', str(self.archive),
                             '--harness', 'dsh', '--project', str(self.project)])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload['records'], 4)
        self.assertEqual(payload['inserted'], 4)
        self.assertEqual(payload['byte_offset'], 0)
        self.assertEqual(payload['line_offset'], 4)
        self.assertEqual(self.record_count(), 4)

    def test_cli_watch_dsh_once(self) -> None:
        out = io.StringIO()
        with mock.patch.object(watcher.subprocess, 'Popen') as popen:
            with contextlib.redirect_stdout(out):
                code = cli.main(['watch', '--harness', 'dsh', '--once',
                                 '--project', str(self.project), '--max-builds', '1'])
        self.assertEqual(code, 0)
        popen.assert_called_once()
        summary = json.loads(out.getvalue())
        self.assertEqual(summary['files_scanned'], 1)
        self.assertEqual(summary['records_inserted'], 4)
        self.assertEqual(summary['max_builds'], 1)
        self.assertEqual(summary['builds_started'], 1)


class BuildCapTests(DshWatchCase):
    class FakeBuild:
        def __init__(self, state: dict) -> None:
            self.state, self.polls, self.finished = state, 0, False
            state['live'] += 1
            state['peak'] = max(state['peak'], state['live'])

        def poll(self):
            self.polls += 1
            if self.polls < 2:
                return None
            if not self.finished:
                self.finished = True
                self.state['live'] -= 1
            return 0

    def test_watch_skips_sessions_outside_the_project(self) -> None:
        other = self.dsh_home / 'sessions' / 'other' / 'session.v4.jsonl.zstd'
        other.parent.mkdir(parents=True)
        other.write_bytes(frame(*events('session-other', cwd='/other')))
        summary = watcher.watch(self.cfg, harness='dsh', once=True, spawn=False)
        self.assertEqual(summary['files_scanned'], 2)
        self.assertEqual(summary['records_inserted'], 4)
        self.assertEqual(summary['sessions_gained'], 1)

    def test_max_builds_caps_concurrent_dsh_builds(self) -> None:
        for index in range(3):
            folder = self.dsh_home / 'sessions' / f's{index}'
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'session.v4.jsonl.zstd').write_bytes(
                frame(*events(f'session-{index}', f'message {index}')))
        state = {'live': 0, 'peak': 0}

        def start(*args, **kwargs):
            self.assertTrue(kwargs['start_new_session'])
            return self.FakeBuild(state)

        with mock.patch.object(watcher.subprocess, 'Popen', side_effect=start) as popen, \
                mock.patch.object(watcher.time, 'sleep'):
            summary = watcher.watch(self.cfg, harness='dsh', once=True,
                                    spawn=True, max_builds=1)
        self.assertEqual(summary['files_scanned'], 4)
        self.assertEqual(summary['sessions_gained'], 4)
        self.assertEqual(summary['builds_started'], 4)
        self.assertEqual(summary['max_builds'], 1)
        self.assertEqual(state['peak'], 1)
        self.assertEqual(popen.call_count, 4)

    def test_build_slots_exhausted_are_reported_not_blocking(self) -> None:
        folder = self.dsh_home / 'sessions' / 'second'
        folder.mkdir(parents=True)
        (folder / 'session.v4.jsonl.zstd').write_bytes(
            frame(*events('session-second', 'second message')))
        stuck = mock.Mock()
        stuck.poll.return_value = None
        with mock.patch.object(watcher.subprocess, 'Popen', return_value=stuck), \
                mock.patch.object(watcher.time, 'sleep'):
            summary = watcher.watch(self.cfg, harness='dsh', once=True,
                                    spawn=True, max_builds=1)
        self.assertEqual(summary['builds_started'], 1)
        self.assertEqual(summary['pending_builds'], 1)
        self.assertTrue(any('build slots busy' in row for row in summary['errors']))

    def test_live_builds_and_pending_survive_cycles(self) -> None:
        folder = self.dsh_home / 'sessions' / 'second'
        folder.mkdir(parents=True)
        (folder / 'session.v4.jsonl.zstd').write_bytes(
            frame(*events('session-second', 'second message')))
        stuck = mock.Mock()
        stuck.poll.return_value = None
        with mock.patch.object(watcher.subprocess, 'Popen', return_value=stuck) as popen, \
                mock.patch.object(watcher.time, 'sleep'):
            summary = watcher.watch(self.cfg, harness='dsh', max_cycles=2,
                                    spawn=True, max_builds=1)
        self.assertEqual(summary['cycles'], 2)
        self.assertEqual(popen.call_count, 1)
        self.assertEqual(summary['builds_started'], 1)
        self.assertEqual(summary['pending_builds'], 1)

    def test_max_builds_caps_codex_builds_too(self) -> None:
        for index in range(3):
            folder = self.codex_home / 'sessions' / str(index)
            folder.mkdir(parents=True)
            meta = {'type': 'session_meta', 'payload': {'id': f'cx-{index}', 'cwd': str(self.project)}}
            message = {'type': 'response_item', 'payload': {
                'type': 'message', 'role': 'user',
                'content': [{'type': 'input_text', 'text': f'help {index}'}]}}
            (folder / 'rollout.jsonl').write_text(
                '\n'.join(json.dumps(entry) for entry in (meta, message)) + '\n',
                encoding='utf-8')
        cfg = config.load(str(self.project), 'codex')
        state = {'live': 0, 'peak': 0}

        def start(*args, **kwargs):
            return self.FakeBuild(state)

        with mock.patch.object(watcher.subprocess, 'Popen', side_effect=start), \
                mock.patch.object(watcher.time, 'sleep'):
            summary = watcher.watch(cfg, harness='codex', once=True,
                                    spawn=True, max_builds=1)
        self.assertEqual(summary['files_scanned'], 3)
        self.assertEqual(summary['builds_started'], 3)
        self.assertEqual(state['peak'], 1)


if __name__ == '__main__':
    unittest.main()
