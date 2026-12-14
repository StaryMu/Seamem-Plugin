"""Deep-recall limits: cheap store stats, the pre-build guard and scoped builds.

The SQL, guard and wiring tests need no engine and never touch the network.
The two engine-backed classes build a real paper memory through the
deterministic ``FakeSender`` from ``test_deep_recall`` and skip when the engine
stack is absent.
"""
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

PLUGIN = Path(__file__).resolve().parents[1]
for entry in (PLUGIN / 'src', PLUGIN / 'tests'):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from seamem_plugin import (cli, config, deep_recall, engine_bridge, mcp,  # noqa: E402
                           paper_runtime)
from seamem_plugin.deep_backend import (ChatBackend, DeepConfigError, DeepSettings,  # noqa: E402
                                        UsageLedger)
from seamem_plugin.deep_budget import DeepError  # noqa: E402
from seamem_plugin.model import Record  # noqa: E402
from seamem_plugin.store import Store  # noqa: E402
from test_deep_recall import DEEP_ENV, RECORDS, FakeSender  # noqa: E402

SESSIONS = [
    ('s1', '2026-01-01T00:00:00Z', ['alpha one']),
    ('s2', '2026-01-02T00:00:00Z', ['beta two', 'beta three']),
    ('s3', '2026-01-03T00:00:00Z', ['gamma four']),
    ('s4', '2026-01-04T00:00:00Z', ['delta five', 'delta six', 'delta seven']),
]


def _transcript(harness: str, session_id: str, texts: list[str],
                started_at: str) -> list[Record]:
    day = started_at[:10]
    return [Record(harness, session_id, f'{session_id}-e{seq}', seq, 'user', 'user',
                   f'{day}T10:00:0{seq}Z', '/repo', text)
            for seq, text in enumerate(texts, start=1)]


def _seed(store: Store, sessions=SESSIONS, harness: str = 'claude-code') -> None:
    for session_id, started_at, texts in sessions:
        # session_key records started_at only on insert; insert_records reuses it.
        store.session_key(harness, session_id, started_at=started_at)
        store.insert_records(_transcript(harness, session_id, texts, started_at))


def _chars(texts: list[str]) -> int:
    return sum(len(text) for text in texts)


class _SpyConnection:
    def __init__(self, connection) -> None:
        self._connection = connection
        self.statements: list[tuple[str, tuple]] = []

    def execute(self, sql: str, params=()):
        self.statements.append((sql, tuple(params)))
        return self._connection.execute(sql, params)


class _SpyStore:
    def __init__(self, store: Store) -> None:
        self.db = _SpyConnection(store.db)


class RecordStatsTest(unittest.TestCase):
    """SQL aggregates over the store, scoped identically for stats and loading."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = Store(Path(self._tmp.name) / 'records.db')
        self.addCleanup(self.store.close)
        _seed(self.store)

    def test_stats_counts_records_sessions_and_chars(self) -> None:
        stats = paper_runtime.record_stats(self.store)
        self.assertEqual(stats, {'records': 7, 'sessions': 4,
                                 'chars': _chars([text for _, _, texts in SESSIONS
                                                  for text in texts])})

    def test_stats_selects_aggregates_only_never_record_text(self) -> None:
        spy = _SpyStore(self.store)
        stats = paper_runtime.record_stats(spy)
        self.assertEqual(stats['records'], 7)
        self.assertEqual(len(spy.db.statements), 1)
        sql, params = spy.db.statements[0]
        self.assertTrue(sql.startswith('SELECT COUNT(*) AS records'))
        self.assertIn('COUNT(DISTINCT r.session_key)', sql)
        self.assertIn('COALESCE(SUM(length(r.text)), 0)', sql)
        # No text column leaves SQLite: the only r.text use is inside length().
        self.assertEqual(sql.count('r.text'), 1)
        self.assertIn('length(r.text)', sql)
        self.assertNotIn('r.tokens', sql)
        self.assertEqual(params, ())

    def test_max_sessions_keeps_only_the_latest_sessions(self) -> None:
        records = paper_runtime.load_records(self.store, max_sessions=2)
        self.assertEqual({row.session_id for row in records}, {'s3', 's4'})
        self.assertEqual([(row.session_id, row.seq) for row in records],
                         [('s3', 1), ('s4', 1), ('s4', 2), ('s4', 3)])
        stats = paper_runtime.record_stats(self.store, max_sessions=2)
        self.assertEqual(stats, {'records': 4, 'sessions': 2,
                                 'chars': _chars(['gamma four', 'delta five', 'delta six',
                                                  'delta seven'])})

    def test_max_sessions_ties_break_on_session_id_descending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / 'tie.db')
            self.addCleanup(store.close)
            _seed(store, sessions=[
                ('old', '2026-03-01T00:00:00Z', ['old record']),
                ('new', '2026-03-01T00:00:00Z', ['new record']),
            ])
            records = paper_runtime.load_records(store, max_sessions=1)
        self.assertEqual([row.session_id for row in records], ['new'])

    def test_since_filters_records_by_real_timestamp(self) -> None:
        records = paper_runtime.load_records(self.store, since='2026-01-03T00:00:00Z')
        self.assertEqual({row.session_id for row in records}, {'s3', 's4'})
        date_only = paper_runtime.load_records(self.store, since='2026-01-03')
        self.assertEqual({row.session_id for row in date_only}, {'s3', 's4'})
        stats = paper_runtime.record_stats(self.store, since='2026-01-03')
        self.assertEqual(stats['records'], len(date_only))

    def test_since_with_offset_is_normalized_to_utc(self) -> None:
        records = paper_runtime.load_records(self.store, since='2026-01-03T08:00:00+08:00')
        self.assertEqual({row.session_id for row in records}, {'s3', 's4'})

    def test_both_selectors_intersect(self) -> None:
        records = paper_runtime.load_records(self.store, max_sessions=3,
                                             since='2026-01-04T00:00:00Z')
        self.assertEqual([row.session_id for row in records], ['s4'] * 3)
        records = paper_runtime.load_records(self.store, max_sessions=2,
                                             since='2026-01-03T00:00:00Z')
        self.assertEqual({row.session_id for row in records}, {'s3', 's4'})
        stats = paper_runtime.record_stats(self.store, max_sessions=3,
                                           since='2026-01-04T00:00:00Z')
        self.assertEqual(stats['records'], 3)
        self.assertEqual(stats['sessions'], 1)

    def test_full_store_default_is_unchanged(self) -> None:
        plain = paper_runtime.load_records(self.store)
        explicit = paper_runtime.load_records(self.store, max_sessions=None, since=None)
        self.assertEqual([row.entry_id for row in plain],
                         [row.entry_id for row in explicit])
        self.assertEqual(len(plain), 7)
        self.assertEqual(paper_runtime.record_stats(self.store),
                         paper_runtime.record_stats(self.store, max_sessions=None,
                                                    since=None))

    def test_stats_match_the_loaded_scope(self) -> None:
        for scope in ({'max_sessions': 1}, {'since': '2026-01-02T00:00:00Z'},
                      {'max_sessions': 3, 'since': '2026-01-03T00:00:00Z'}):
            with self.subTest(scope=scope):
                stats = paper_runtime.record_stats(self.store, **scope)
                records = paper_runtime.load_records(self.store, **scope)
                self.assertEqual(stats['records'], len(records))
                self.assertEqual(stats['chars'], sum(len(row.text) for row in records))
                self.assertEqual(stats['sessions'],
                                 len({row.session_id for row in records}))

    def test_invalid_scope_is_refused(self) -> None:
        for value in (0, -1, 'abc', True):
            with self.subTest(max_sessions=value), self.assertRaises(DeepConfigError):
                paper_runtime.load_records(self.store, max_sessions=value)
        for value in ('', '   ', 'not-a-timestamp', 5):
            with self.subTest(since=value), self.assertRaises(DeepConfigError):
                paper_runtime.record_stats(self.store, since=value)


class SizeGuardTest(unittest.TestCase):
    """The guard refuses or admits the scope before any record text is loaded."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.db = self.root / 'records.db'
        self.db.write_bytes(b'sqlite placeholder')
        self.cfg = types.SimpleNamespace(db_path=str(self.db),
                                         state_dir=str(self.root / 'state'))
        self.workdir = self.root / 'paper' / 'ctx'
        self.extra_env: dict[str, str] = {}

    def _store_patch(self):
        store = mock.MagicMock()
        store.__enter__.return_value = store
        return mock.patch.object(deep_recall, 'Store', return_value=store)

    def _enter(self, stack, stats, records):
        env = {**DEEP_ENV, 'SEAMEM_DEEP_MAX_RECORDS': '', 'SEAMEM_DEEP_MAX_CHARS': '',
               'SEAMEM_DEEP_ALLOW_LARGE': ''}
        env.update(self.extra_env)
        stack.enter_context(mock.patch.dict(os.environ, env, clear=False))
        stack.enter_context(mock.patch.object(deep_recall.config_module, 'load',
                                              return_value=self.cfg))
        stack.enter_context(self._store_patch())
        stats_mock = stack.enter_context(mock.patch.object(
            paper_runtime, 'record_stats', return_value=stats))
        load_mock = stack.enter_context(mock.patch.object(
            paper_runtime, 'load_records', return_value=records))
        memory = types.SimpleNamespace(
            record={'mode': 'built'}, workdir=self.workdir,
            fusion_config={'max_rounds': 3, 'ingest_chunk_chars': 64000}, profile={})
        query = types.SimpleNamespace(backend=types.SimpleNamespace(stages=[]),
                                      pipeline=(), chain={}, answer={}, packet=object())
        stack.enter_context(mock.patch.object(paper_runtime, 'load',
                                              return_value=types.SimpleNamespace(root=self.root)))
        build_mock = stack.enter_context(mock.patch.object(paper_runtime, 'build',
                                                           return_value=memory))
        stack.enter_context(mock.patch.object(paper_runtime, 'query', return_value=query))
        stack.enter_context(mock.patch.object(paper_runtime, 'trace_summary', return_value={}))
        stack.enter_context(mock.patch.object(paper_runtime, 'evidence_rows',
                                              return_value=[]))
        return stats_mock, load_mock, build_mock

    def _recall(self, stats, *, records=('record',), extra_env=None, stderr=None):
        self.extra_env = dict(extra_env or {})
        stream = stderr if stderr is not None else io.StringIO()
        with contextlib.ExitStack() as stack:
            stats_mock, load_mock, build_mock = self._enter(stack, stats, list(records))
            with contextlib.redirect_stderr(stream):
                result = deep_recall.recall('why sqlite?')
        return result, stats_mock, load_mock, build_mock, stream

    def test_large_record_count_is_rejected_before_loading(self) -> None:
        stats = {'records': 100_001, 'sessions': 10, 'chars': 1000}
        with contextlib.ExitStack() as stack:
            stats_mock, load_mock, _build = self._enter(stack, stats, ['record'])
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                with self.assertRaises(deep_recall.DeepRecallTooLarge) as caught:
                    deep_recall.recall('why sqlite?')
        load_mock.assert_not_called()
        message = str(caught.exception)
        self.assertIsInstance(caught.exception, deep_recall.DeepRecallUnavailable)
        self.assertIsInstance(caught.exception, DeepError)
        self.assertIn('100,001', message)
        self.assertIn('100,000', message)
        self.assertIn(deep_recall.MAX_RECORDS_ENV, message)
        self.assertIn(deep_recall.MAX_CHARS_ENV, message)
        self.assertIn('--max-sessions', message)
        self.assertIn('--since', message)
        self.assertIn(f'{deep_recall.ALLOW_LARGE_ENV}=1', message)
        self.assertIn('fast mode', message)
        self.assertIn('store stats records=100001 chars=1000 sessions=10',
                      stderr.getvalue())

    def test_large_char_count_alone_is_rejected(self) -> None:
        stats = {'records': 3, 'sessions': 1,
                 'chars': deep_recall.DEFAULT_MAX_CHARS + 1}
        with contextlib.ExitStack() as stack:
            _stats, load_mock, _build = self._enter(stack, stats, ['record'])
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(deep_recall.DeepRecallTooLarge) as caught:
                    deep_recall.recall('why sqlite?')
        load_mock.assert_not_called()
        self.assertIn('268,435,456 characters', str(caught.exception))

    def test_allow_large_bypasses_with_a_warning(self) -> None:
        stats = {'records': 100_001, 'sessions': 10, 'chars': 1000}
        stderr = io.StringIO()
        result, _stats, load_mock, _build, _ = self._recall(
            stats, extra_env={'SEAMEM_DEEP_ALLOW_LARGE': '1'}, stderr=stderr)
        self.assertEqual(result['mode'], 'deep')
        load_mock.assert_called_once()
        progress = stderr.getvalue()
        self.assertIn('warning:', progress)
        self.assertIn(deep_recall.ALLOW_LARGE_ENV, progress)
        self.assertIn('100,001', progress)

    def test_allow_large_false_overrides_the_environment(self) -> None:
        stats = {'records': 100_001, 'sessions': 10, 'chars': 1000}
        with contextlib.ExitStack() as stack:
            _stats, load_mock, _build = self._enter(stack, stats, ['record'])
            with mock.patch.dict(os.environ, {'SEAMEM_DEEP_ALLOW_LARGE': '1'}, clear=False), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(deep_recall.DeepRecallTooLarge):
                    deep_recall._enforce_build_size(stats, max_sessions=None, since=None,
                                                   allow_large=False)
        load_mock.assert_not_called()

    def test_automatic_search_error_does_not_suggest_its_disabled_override(self) -> None:
        stats = {'records': 100_001, 'sessions': 10, 'chars': 1000}
        with contextlib.ExitStack() as stack:
            self._enter(stack, stats, ['record'])
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(deep_recall.DeepRecallTooLarge) as caught:
                    deep_recall._enforce_build_size(stats, max_sessions=None, since=None,
                                                   allow_large=False)
        message = str(caught.exception)
        self.assertIn('automatic paper-mode seamem_search', message)
        self.assertNotIn(f'set {deep_recall.ALLOW_LARGE_ENV}=1 to override', message)

    def test_allow_large_true_overrides_the_environment(self) -> None:
        stats = {'records': 100_001, 'sessions': 10, 'chars': 1000}
        with mock.patch.dict(os.environ, {'SEAMEM_DEEP_ALLOW_LARGE': '0'}, clear=False), \
                contextlib.redirect_stderr(io.StringIO()):
            deep_recall._enforce_build_size(stats, max_sessions=None, since=None,
                                            allow_large=True)

    def test_allow_large_truthy_spellings(self) -> None:
        for raw, expected in (('1', True), ('true', True), ('TRUE', True),
                              ('yes', True), ('on', True), ('0', False),
                              ('false', False), ('', False)):
            with self.subTest(raw=raw), \
                    mock.patch.dict(os.environ, {'SEAMEM_DEEP_ALLOW_LARGE': raw}, clear=False):
                self.assertEqual(deep_recall._allow_large(), expected)

    def test_invalid_env_values_are_config_errors(self) -> None:
        stats = {'records': 1, 'sessions': 1, 'chars': 1}
        cases = [(deep_recall.MAX_RECORDS_ENV, '0'), (deep_recall.MAX_RECORDS_ENV, '-4'),
                 (deep_recall.MAX_RECORDS_ENV, 'lots'), (deep_recall.MAX_CHARS_ENV, '0'),
                 (deep_recall.MAX_CHARS_ENV, '2.5')]
        for name, raw in cases:
            with self.subTest(name=name, raw=raw):
                with contextlib.ExitStack() as stack:
                    self._enter(stack, stats, ['record'])
                    with mock.patch.dict(os.environ, {name: raw}, clear=False), \
                            contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(DeepConfigError):
                            deep_recall.recall('why sqlite?')

    def test_custom_limits_bound_the_guard(self) -> None:
        with contextlib.ExitStack() as stack:
            self.extra_env = {deep_recall.MAX_RECORDS_ENV: '5'}
            self._enter(stack, {'records': 5, 'sessions': 1, 'chars': 1}, ['record'])
            with mock.patch.dict(os.environ, self.extra_env, clear=False), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(deep_recall.recall('why sqlite?')['mode'], 'deep')

    def test_scope_selectors_reach_stats_load_and_build(self) -> None:
        stats = {'records': 2, 'sessions': 1, 'chars': 20}
        with contextlib.ExitStack() as stack:
            stats_mock, load_mock, build_mock = self._enter(stack, stats, ['record'])
            with contextlib.redirect_stderr(io.StringIO()):
                deep_recall.recall('why sqlite?', max_sessions=7,
                                   since='2026-01-03T08:00:00+08:00')
        normalized = '2026-01-03T00:00:00Z'
        stats_mock.assert_called_once()
        self.assertEqual(stats_mock.call_args.kwargs,
                         {'max_sessions': 7, 'since': normalized})
        load_mock.assert_called_once()
        self.assertEqual(load_mock.call_args.kwargs,
                         {'max_sessions': 7, 'since': normalized})
        kwargs = build_mock.call_args.kwargs
        self.assertEqual(kwargs['scope'], {'max_sessions': 7, 'since': normalized,
                                           'records': 2, 'sessions': 1, 'chars': 20})
        self.assertTrue(callable(kwargs['check']))

    def test_invalid_scope_is_refused_before_opening_the_store(self) -> None:
        with contextlib.ExitStack() as stack:
            store_patch = mock.patch.object(deep_recall, 'Store')
            store_mock = stack.enter_context(store_patch)
            stack.enter_context(mock.patch.dict(os.environ, DEEP_ENV, clear=False))
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(DeepConfigError):
                    deep_recall.recall('why sqlite?', max_sessions=0)
        store_mock.assert_not_called()

    def test_empty_scoped_store_names_the_scope(self) -> None:
        stats = {'records': 0, 'sessions': 0, 'chars': 0}
        with contextlib.ExitStack() as stack:
            self._enter(stack, stats, [])
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(deep_recall.DeepRecallUnavailable) as caught:
                    deep_recall.recall('why sqlite?', max_sessions=2)
        message = str(caught.exception)
        self.assertIn('max_sessions=2', message)
        self.assertIn('scope', message)

    def test_empty_full_store_keeps_the_original_message(self) -> None:
        stats = {'records': 0, 'sessions': 0, 'chars': 0}
        with contextlib.ExitStack() as stack:
            self._enter(stack, stats, [])
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(deep_recall.DeepRecallUnavailable) as caught:
                    deep_recall.recall('why sqlite?')
        self.assertIn('no stored records for this project', str(caught.exception))


def _engine_ready() -> bool:
    ok, detail = engine_bridge.engine_available()
    if not ok:
        return False
    try:
        paper_runtime.load()
    except Exception:
        return False
    return True


class _EngineCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not _engine_ready():
            raise unittest.SkipTest('engine or paper runtime unavailable')

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.project = self.root / 'project'
        self.project.mkdir()
        self.state = self.root / 'state'
        env = {'SEAMEM_HOME': str(self.state),
               'SEAMEM_ENGINE_ROOT': str(PLUGIN.parent),
               'SEAMEM_DEEP_MAX_RECORDS': '', 'SEAMEM_DEEP_MAX_CHARS': '',
               'SEAMEM_DEEP_ALLOW_LARGE': '', 'SEAMEM_DEEP_MAX_SECONDS': '',
               **DEEP_ENV}
        patcher = mock.patch.dict(os.environ, env, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sender = FakeSender()
        self.addCleanup(setattr, ChatBackend, 'default_sender', ChatBackend.default_sender)
        ChatBackend.default_sender = self.sender

    def _seed(self) -> config.Config:
        cfg = config.load(str(self.project))
        with Store(cfg.db_path) as store:
            store.session_key('claude-code', 'sess-1', started_at='2026-01-01T00:00:00Z')
            store.session_key('claude-code', 'sess-2', started_at='2026-02-01T00:00:00Z')
            store.insert_records(
                [Record('claude-code', 'sess-1', entry, seq, kind, kind,
                        f'2026-01-01T10:00:0{seq}Z', str(self.project), text)
                 for entry, seq, kind, text in RECORDS])
            store.insert_records([
                Record('claude-code', 'sess-2', 'n1', 1, 'user', 'user',
                       '2026-02-01T10:00:01Z', str(self.project),
                       'Second session alpha bravo charlie'),
                Record('claude-code', 'sess-2', 'n2', 2, 'assistant', 'assistant',
                       '2026-02-01T10:00:02Z', str(self.project),
                       'Second session delta echo foxtrot'),
            ])
        return cfg

    def _descriptor(self, result) -> dict:
        return json.loads((Path(result['state_dir']) / 'descriptor.json')
                          .read_text(encoding='utf-8'))


class ScopedBuildTest(_EngineCase):
    def setUp(self) -> None:
        super().setUp()
        self._seed()

    def test_scoped_scope_is_recorded_in_construction_and_complete(self) -> None:
        result = deep_recall.recall('Why did we switch from redis to sqlite?',
                                    project=str(self.project), budget_calls=4,
                                    max_sessions=1)
        construction = result['construction']
        self.assertEqual(construction['mode'], 'built')
        expected_chars = len('Second session alpha bravo charlie') + \
            len('Second session delta echo foxtrot')
        self.assertEqual(construction['scope'], {'max_sessions': 1, 'since': None,
                                                 'records': 2, 'sessions': 1,
                                                 'chars': expected_chars})
        complete = (Path(result['state_dir']) / 'contexts' /
                    construction['memory_key'] / 'COMPLETE.json')
        receipt = json.loads(complete.read_text(encoding='utf-8'))
        self.assertEqual(receipt['scope'], construction['scope'])
        sources = self._descriptor(result)['payload']['sources']
        self.assertEqual([row['source_id'] for row in sources], ['claude-code:sess-2'])
        # Any evidence the scoped build does return must come from that scope.
        for row in result['evidence']:
            self.assertEqual(row['ref']['source_id'], 'claude-code:sess-2')

    def test_since_scope_selects_recent_sessions(self) -> None:
        result = deep_recall.recall('Why did we switch from redis to sqlite?',
                                    project=str(self.project), budget_calls=4,
                                    since='2026-01-15T00:00:00Z')
        scope = result['construction']['scope']
        self.assertEqual(scope['since'], '2026-01-15T00:00:00Z')
        self.assertEqual(scope['sessions'], 1)
        self.assertEqual(scope['records'], 2)
        payload = self._descriptor(result)['payload']['sources']
        self.assertEqual([row['source_id'] for row in payload], ['claude-code:sess-2'])

    def test_full_store_scope_is_explicit(self) -> None:
        result = deep_recall.recall('Why did we switch from redis to sqlite?',
                                    project=str(self.project), budget_calls=4)
        chars = (sum(len(text) for _, _, _, text in RECORDS) +
                 len('Second session alpha bravo charlie') +
                 len('Second session delta echo foxtrot'))
        self.assertEqual(result['construction']['scope'],
                         {'max_sessions': None, 'since': None, 'records': 5,
                          'sessions': 2, 'chars': chars})

    def test_scoped_build_never_reuses_a_full_store_memory(self) -> None:
        full = deep_recall.recall('Why did we switch from redis to sqlite?',
                                  project=str(self.project), budget_calls=4)
        # max_sessions=2 covers every stored session: same sources, different scope.
        scoped = deep_recall.recall('Why did we switch from redis to sqlite?',
                                    project=str(self.project), budget_calls=4,
                                    max_sessions=2)
        self.assertEqual(full['construction']['mode'], 'built')
        self.assertEqual(scoped['construction']['mode'], 'built')
        self.assertNotEqual(full['construction']['memory_key'],
                            scoped['construction']['memory_key'])
        again = deep_recall.recall('Again: why sqlite?', project=str(self.project),
                                   budget_calls=4, max_sessions=2)
        self.assertEqual(again['construction']['mode'], 'restored')
        self.assertEqual(again['construction']['memory_key'],
                         scoped['construction']['memory_key'])
        self.assertEqual(again['construction']['scope'], scoped['construction']['scope'])


class BuildCheckpointTest(_EngineCase):
    """``build`` reports every documented boundary and never fakes completion."""

    def _records(self) -> list[Record]:
        return [Record('claude-code', 'sess-1', entry, seq, kind, kind,
                       f'2026-01-01T10:00:0{seq}Z', str(self.project), text)
                for entry, seq, kind, text in RECORDS]

    def _settings(self) -> DeepSettings:
        return DeepSettings.from_env(DEEP_ENV)

    def test_check_runs_at_documented_boundaries(self) -> None:
        stages: list[str] = []
        memory = paper_runtime.build(
            paper_runtime.load(), self._records(), state_dir=self.state,
            settings=self._settings(), ledger=UsageLedger(), construction_calls=32,
            check=stages.append)
        self.assertEqual(stages, ['construction/sources', 'construction/ingest',
                                  'construction/structure',
                                  'construction/descriptions'])
        chars = sum(len(text) for _, _, _, text in RECORDS)
        self.assertEqual(memory.record['scope'], {'max_sessions': None, 'since': None,
                                                  'records': 3, 'sessions': 1,
                                                  'chars': chars})
        complete = (memory.workdir / 'contexts' / memory.record['memory_key']
                    / 'COMPLETE.json')
        self.assertTrue(complete.is_file())
        self.assertEqual(json.loads(complete.read_text(encoding='utf-8'))['scope'],
                         memory.record['scope'])

    def test_failing_check_propagates_and_leaves_no_final_artifact(self) -> None:
        state_dir = self.root / 'failing-state'
        stages: list[str] = []

        def check(stage: str) -> None:
            stages.append(stage)
            if stage == 'construction/descriptions':
                raise deep_recall.DeepRecallError(f'deadline at {stage}')

        with self.assertRaises(deep_recall.DeepRecallError) as caught:
            paper_runtime.build(paper_runtime.load(), self._records(),
                                state_dir=state_dir, settings=self._settings(),
                                ledger=UsageLedger(), construction_calls=32,
                                check=check)
        self.assertIn('construction/descriptions', str(caught.exception))
        self.assertEqual(stages, ['construction/sources', 'construction/ingest',
                                  'construction/structure',
                                  'construction/descriptions'])
        root = state_dir / 'paper'
        self.assertEqual(list(root.rglob('COMPLETE.json')), [])
        self.assertEqual(list(root.rglob('descriptions.json')), [])
        descriptor = next(root.rglob('descriptor.json'))
        self.assertEqual(json.loads(descriptor.read_text(encoding='utf-8'))['context_id'],
                         descriptor.parent.name)
        self.assertEqual(json.loads(next(root.rglob('sources.json'))
                                    .read_text(encoding='utf-8'))['sources'][0]['session_id'],
                         'sess-1')

        replayed: list[str] = []
        memory = paper_runtime.build(paper_runtime.load(), self._records(),
                                     state_dir=state_dir, settings=self._settings(),
                                     ledger=UsageLedger(), construction_calls=32,
                                     check=replayed.append)
        self.assertEqual(memory.record['mode'], 'built')
        self.assertEqual(replayed, ['construction/sources', 'construction/ingest',
                                    'construction/structure',
                                    'construction/descriptions'])
        self.assertEqual(len(list(root.rglob('COMPLETE.json'))), 1)

    def test_restored_build_reports_the_recorded_scope(self) -> None:
        first = paper_runtime.build(paper_runtime.load(), self._records(),
                                    state_dir=self.state, settings=self._settings(),
                                    ledger=UsageLedger(), construction_calls=32)
        stages: list[str] = []
        again = paper_runtime.build(paper_runtime.load(), self._records(),
                                    state_dir=self.state, settings=self._settings(),
                                    ledger=UsageLedger(), construction_calls=32,
                                    check=stages.append)
        self.assertEqual(again.record['mode'], 'restored')
        self.assertEqual(stages, ['construction/sources'])
        self.assertEqual(again.record['scope'], first.record['scope'])


class WiringLimitTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_cli_parses_deep_scope_selectors(self) -> None:
        args = cli.build_parser().parse_args(
            ['deep', '--query', 'why', '--max-sessions', '7',
             '--since', '2026-01-01T00:00:00Z'])
        self.assertEqual(args.max_sessions, 7)
        self.assertEqual(args.since, '2026-01-01T00:00:00Z')
        self.assertEqual(args.func.__name__, 'cmd_deep')

    def test_cli_rejects_non_positive_max_sessions(self) -> None:
        for raw in ('0', '-2', 'abc'):
            with self.subTest(raw=raw), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    cli.build_parser().parse_args(
                        ['deep', '--query', 'why', '--max-sessions', raw])

    def test_cli_forwards_deep_scope_selectors(self) -> None:
        args = cli.build_parser().parse_args(
            ['deep', '--query', 'why', '--max-sessions', '3',
             '--since', '2026-01-02T00:00:00Z', '--json'])
        with mock.patch.object(deep_recall, 'recall', return_value={'mode': 'deep'}) as called, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.cmd_deep(args), 0)
        kwargs = called.call_args.kwargs
        self.assertEqual(kwargs['max_sessions'], 3)
        self.assertEqual(kwargs['since'], '2026-01-02T00:00:00Z')

    def test_mcp_schema_exposes_deep_scope_selectors(self) -> None:
        tools = {tool['name']: tool for tool in mcp._TOOLS}
        schema = tools['seamem_recall_deep']['inputSchema']
        self.assertEqual(schema['properties']['max_sessions']['type'], 'integer')
        self.assertEqual(schema['properties']['max_sessions']['minimum'], 1)
        self.assertEqual(schema['properties']['since']['type'], 'string')
        self.assertFalse(schema['additionalProperties'])
        self.assertEqual(schema['required'], ['question'])

    def test_mcp_forwards_deep_scope_selectors(self) -> None:
        cfg = types.SimpleNamespace(enabled=True, mode='fast')
        with mock.patch.object(mcp, 'read_config', return_value=(cfg, None)), \
                mock.patch.object(mcp, 'project_root', return_value=self.root), \
                mock.patch.object(deep_recall, 'is_configured', return_value=True), \
                mock.patch.object(deep_recall, 'recall',
                                  return_value={'mode': 'deep'}) as called:
            text, is_error = mcp._seamem_recall_deep(
                {'question': 'q', 'max_sessions': 5, 'since': '2026-01-01T00:00:00Z'})
        self.assertFalse(is_error)
        self.assertEqual(json.loads(text), {'mode': 'deep'})
        kwargs = called.call_args.kwargs
        self.assertEqual(kwargs['max_sessions'], 5)
        self.assertEqual(kwargs['since'], '2026-01-01T00:00:00Z')

    def test_mcp_forwards_absent_selectors_as_none(self) -> None:
        cfg = types.SimpleNamespace(enabled=True, mode='fast')
        with mock.patch.object(mcp, 'read_config', return_value=(cfg, None)), \
                mock.patch.object(mcp, 'project_root', return_value=self.root), \
                mock.patch.object(deep_recall, 'is_configured', return_value=True), \
                mock.patch.object(deep_recall, 'recall',
                                  return_value={'mode': 'deep'}) as called:
            mcp._seamem_recall_deep({'question': 'q'})
        self.assertIsNone(called.call_args.kwargs['max_sessions'])
        self.assertIsNone(called.call_args.kwargs['since'])

    def test_mcp_rejects_invalid_scope_selectors(self) -> None:
        cfg = types.SimpleNamespace(enabled=True, mode='fast')
        cases = ({'max_sessions': 0}, {'max_sessions': 'many'}, {'since': 5},
                 {'since': '   '})
        for extra in cases:
            with self.subTest(extra=extra), \
                    mock.patch.object(mcp, 'read_config', return_value=(cfg, None)), \
                    mock.patch.object(mcp, 'project_root', return_value=self.root), \
                    mock.patch.object(deep_recall, 'is_configured', return_value=True):
                with self.assertRaises(ValueError):
                    mcp._seamem_recall_deep({'question': 'q', **extra})


if __name__ == '__main__':
    unittest.main()
