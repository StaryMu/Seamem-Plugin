"""Deep-recall progress and soft-deadline guard tests (no network, no engine)."""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

PLUGIN = Path(__file__).resolve().parents[1]
SRC = PLUGIN / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import deep_budget, deep_recall, paper_runtime  # noqa: E402
from seamem_plugin.deep_backend import DeepConfigError  # noqa: E402

DEEP_ENV = {
    'SEAMEM_DEEP_BASE_URL': 'https://example.invalid/v1',
    'SEAMEM_DEEP_API_KEY': 'test-secret',
    'SEAMEM_DEEP_MODEL': 'test-model',
    'SEAMEM_DEEP_MAX_SECONDS': '',
}


class MaxSecondsTests(unittest.TestCase):
    def test_unset_means_no_deadline(self) -> None:
        with mock.patch.dict(os.environ, {'SEAMEM_DEEP_MAX_SECONDS': ''}, clear=False):
            self.assertIsNone(deep_recall._max_seconds())

    def test_positive_number_is_parsed(self) -> None:
        with mock.patch.dict(os.environ, {'SEAMEM_DEEP_MAX_SECONDS': '30'}, clear=False):
            self.assertEqual(deep_recall._max_seconds(), 30.0)
        with mock.patch.dict(os.environ, {'SEAMEM_DEEP_MAX_SECONDS': '0.5'}, clear=False):
            self.assertEqual(deep_recall._max_seconds(), 0.5)

    def test_bad_values_are_refused(self) -> None:
        for raw in ('abc', '0', '-5', 'nan', 'inf', '-inf'):
            with self.subTest(raw=raw), \
                    mock.patch.dict(os.environ, {'SEAMEM_DEEP_MAX_SECONDS': raw}, clear=False):
                with self.assertRaises(DeepConfigError):
                    deep_recall._max_seconds()

    def test_error_types_are_deep_errors(self) -> None:
        self.assertTrue(issubclass(deep_recall.DeepRecallError, deep_budget.DeepError))
        self.assertTrue(issubclass(deep_recall.DeepRecallUnavailable, deep_recall.DeepRecallError))


class DeadlineTests(unittest.TestCase):
    def test_check_raises_with_stage_and_elapsed(self) -> None:
        with mock.patch.object(deep_recall.time, 'monotonic', side_effect=[100.0, 112.5]):
            deadline = deep_recall._Deadline(10.0)
            with self.assertRaises(deep_recall.DeepRecallError) as caught:
                deadline.check('construction')
        message = str(caught.exception)
        self.assertIn('SEAMEM_DEEP_MAX_SECONDS=10', message)
        self.assertIn('stage: construction', message)
        self.assertIn('12.5s', message)
        self.assertIn('not interrupted', message)
        self.assertIn('rest of that phase', message)

    def test_check_passes_under_the_limit_and_when_disabled(self) -> None:
        with mock.patch.object(deep_recall.time, 'monotonic', side_effect=[100.0, 103.0]):
            deep_recall._Deadline(5.0).check('records loaded')
        with mock.patch.object(deep_recall.time, 'monotonic', side_effect=[0.0, 10_000.0]):
            deep_recall._Deadline(None).check('planner/query')


class RecallWiringTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / 'records.db'
        self.db.write_bytes(b'sqlite placeholder')
        self.cfg = types.SimpleNamespace(db_path=str(self.db),
                                         state_dir=str(Path(self._tmp.name) / 'state'))

    def _store_patch(self):
        store = mock.MagicMock()
        store.__enter__.return_value = store
        return mock.patch.object(deep_recall, 'Store', return_value=store)

    def _stats_patch(self):
        return mock.patch.object(
            paper_runtime, 'record_stats',
            return_value={'records': 1, 'sessions': 1, 'chars': 10})

    def test_records_are_loaded_before_the_deadline_check(self) -> None:
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, {**DEEP_ENV, 'SEAMEM_DEEP_MAX_SECONDS': '5'},
                             clear=False), \
                mock.patch.object(deep_recall.config_module, 'load', return_value=self.cfg), \
                self._store_patch(), \
                self._stats_patch(), \
                mock.patch.object(paper_runtime, 'load_records', return_value=['record']), \
                mock.patch.object(paper_runtime, 'load') as load, \
                mock.patch.object(deep_recall.time, 'monotonic',
                                  side_effect=[0.0, 1.0, 2.0, 9.0]), \
                contextlib.redirect_stderr(stderr):
            with self.assertRaises(deep_recall.DeepRecallError) as caught:
                deep_recall.recall('why sqlite?')
        self.assertIn('stage: records loaded', str(caught.exception))
        load.assert_not_called()
        progress = stderr.getvalue()
        self.assertIn('loading stored records', progress)
        self.assertIn('records loaded: 1', progress)

    def test_progress_names_the_paper_module_failure(self) -> None:
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, DEEP_ENV, clear=False), \
                mock.patch.object(deep_recall.config_module, 'load', return_value=self.cfg), \
                self._store_patch(), \
                self._stats_patch(), \
                mock.patch.object(paper_runtime, 'load_records', return_value=['record']), \
                mock.patch.object(paper_runtime, 'load',
                                  side_effect=paper_runtime.PaperRuntimeUnavailable('missing')), \
                contextlib.redirect_stderr(stderr):
            with self.assertRaises(deep_recall.DeepRecallUnavailable):
                deep_recall.recall('why sqlite?')
        progress = stderr.getvalue()
        self.assertIn('records loaded: 1', progress)
        self.assertIn('loading paper modules', progress)

    def test_progress_never_writes_stdout(self) -> None:
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, DEEP_ENV, clear=False), \
                mock.patch.object(deep_recall.config_module, 'load', return_value=self.cfg), \
                self._store_patch(), \
                self._stats_patch(), \
                mock.patch.object(paper_runtime, 'load_records', return_value=[]), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            with self.assertRaises(deep_recall.DeepRecallUnavailable):
                deep_recall.recall('why sqlite?')
        self.assertEqual(stdout.getvalue(), '')
        self.assertIn('records loaded: 0', stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
