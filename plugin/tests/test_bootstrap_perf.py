"""Bootstrap fast path, cache checks, timeout parsing and warning behavior.

No test here touches the network: ``_run``/``seed_tokenizer`` are mocked, the
venv interpreter is a stub file, and the tokenizer cache is a temp blob.
"""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

PLUGIN = Path(__file__).resolve().parents[1]
SRC = PLUGIN / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import bootstrap  # noqa: E402

TOKEN_NAME = 'a' * 40


class BootstrapPerfTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.plugin = Path(self._tmp.name) / 'plugin'
        self.plugin.mkdir()
        shutil.copy2(PLUGIN / 'requirements.txt', self.plugin / 'requirements.txt')
        shutil.copy2(PLUGIN / 'requirements-paper.txt', self.plugin / 'requirements-paper.txt')

    # -- fixtures ---------------------------------------------------------
    def _venv(self) -> Path:
        interpreter = bootstrap.venv_python(self.plugin)
        interpreter.parent.mkdir(parents=True)
        interpreter.write_text('#!/bin/sh\n', encoding='utf-8')
        interpreter.chmod(0o755)
        return interpreter

    def _cache(self) -> Path:
        cache = bootstrap.tokenizer_cache(self.plugin)
        cache.mkdir(parents=True)
        blob = cache / TOKEN_NAME
        blob.write_text('cached tokenizer bytes', encoding='utf-8')
        return blob

    # -- fast paths -------------------------------------------------------
    def test_existing_venv_with_imports_skips_pip_and_seed(self) -> None:
        self._venv()
        self._cache()
        calls: list[list[str]] = []

        def fake_run(command, *, cwd, timeout=1800.0):
            calls.append([str(part) for part in command])
            return 0, '', ''

        stderr = io.StringIO()
        with mock.patch.object(bootstrap, '_run', side_effect=fake_run), \
                mock.patch.object(bootstrap, 'seed_tokenizer') as seed, \
                contextlib.redirect_stderr(stderr):
            result = bootstrap.bootstrap(self.plugin)
        self.assertTrue(result['ok'], result['detail'])
        self.assertFalse(result['paper'])
        self.assertTrue(result['tokenizer'])
        self.assertIn('existing venv reused', result['detail'])
        self.assertIn('imports ok', result['detail'])
        self.assertIn('tokenizer cache hit', result['detail'])
        self.assertFalse(any('pip' in call for call in calls))
        seed.assert_not_called()
        progress = stderr.getvalue()
        self.assertIn('reusing existing venv', progress)
        self.assertIn('skipping pip install', progress)
        self.assertIn('tokenizer cache hit', progress)
        self.assertIn('done: ok', progress)

    def test_existing_venv_without_imports_repairs_with_pip(self) -> None:
        self._venv()
        self._cache()
        calls: list[list[str]] = []

        def fake_run(command, *, cwd, timeout=1800.0):
            calls.append([str(part) for part in command])
            return 0, '', ''

        with mock.patch.object(bootstrap.shutil, 'which', return_value='/usr/bin/uv'), \
                mock.patch.object(bootstrap, '_run', side_effect=fake_run), \
                mock.patch.object(bootstrap, 'verify_interpreter',
                                  side_effect=[(False, 'import check failed (exit 1): boom'),
                                               (True, 'imports ok: tiktoken, numpy, sklearn')]):
            result = bootstrap.bootstrap(self.plugin)
        self.assertTrue(result['ok'], result['detail'])
        self.assertIn('needs requirements', result['detail'])
        pip_calls = [call for call in calls if 'pip' in call]
        self.assertEqual(len(pip_calls), 1)
        self.assertIn('-r', pip_calls[0])
        self.assertIn(str(self.plugin / 'requirements.txt'), pip_calls[0])

    def test_paper_extras_present_skip_paper_pip(self) -> None:
        self._venv()
        self._cache()
        calls: list[list[str]] = []

        def fake_run(command, *, cwd, timeout=1800.0):
            calls.append([str(part) for part in command])
            return 0, '', ''

        with mock.patch.object(bootstrap.shutil, 'which', return_value='/usr/bin/uv'), \
                mock.patch.object(bootstrap, '_run', side_effect=fake_run), \
                mock.patch.object(bootstrap, 'verify_interpreter',
                                  return_value=(True, 'imports ok: tiktoken, numpy, sklearn')), \
                mock.patch.object(bootstrap, 'paper_extras_importable',
                                  return_value=(True, 'paper extras importable: openai, ...')):
            result = bootstrap.bootstrap(self.plugin, paper=True)
        self.assertTrue(result['ok'], result['detail'])
        self.assertTrue(result['paper'])
        self.assertIn('paper extras already importable', result['detail'])
        self.assertFalse(any('requirements-paper.txt' in call for call in calls))

    def test_missing_paper_extras_run_paper_pip(self) -> None:
        self._venv()
        self._cache()
        calls: list[list[str]] = []

        def fake_run(command, *, cwd, timeout=1800.0):
            calls.append([str(part) for part in command])
            return 0, '', ''

        with mock.patch.object(bootstrap.shutil, 'which', return_value='/usr/bin/uv'), \
                mock.patch.object(bootstrap, '_run', side_effect=fake_run), \
                mock.patch.object(bootstrap, 'verify_interpreter',
                                  return_value=(True, 'imports ok: tiktoken, numpy, sklearn')), \
                mock.patch.object(bootstrap, 'paper_extras_importable',
                                  return_value=(False, 'paper import check failed')):
            result = bootstrap.bootstrap(self.plugin, paper=True)
        self.assertTrue(result['ok'], result['detail'])
        self.assertTrue(result['paper'])
        paper_calls = [call for call in calls if str(self.plugin / 'requirements-paper.txt') in call]
        self.assertEqual(len(paper_calls), 1)

    # -- tokenizer warning ------------------------------------------------
    def test_tokenizer_seed_failure_is_a_warning(self) -> None:
        self._venv()  # no cache: the seed path is exercised

        with mock.patch.object(bootstrap, '_run', return_value=(0, '', '')), \
                mock.patch.object(bootstrap, 'seed_tokenizer',
                                  return_value=(False, 'tokenizer seed failed: timed out')):
            result = bootstrap.bootstrap(self.plugin)
        self.assertTrue(result['ok'], result['detail'])
        self.assertFalse(result['tokenizer'])
        self.assertIn('warning: tokenizer seed failed', result['detail'])
        self.assertNotIn('\n', result['detail'])

    def test_tokenizer_cache_hit_skips_seed(self) -> None:
        self._venv()
        self._cache()
        with mock.patch.object(bootstrap, '_run', return_value=(0, '', '')), \
                mock.patch.object(bootstrap, 'seed_tokenizer') as seed:
            result = bootstrap.bootstrap(self.plugin)
        self.assertTrue(result['tokenizer'])
        seed.assert_not_called()

    # -- timeout parsing and phase wiring ---------------------------------
    def test_timeout_env_parsing(self) -> None:
        cases = {'45': 45.0, '0': bootstrap.PIP_TIMEOUT, '-3': bootstrap.PIP_TIMEOUT,
                 'abc': bootstrap.PIP_TIMEOUT, '': bootstrap.PIP_TIMEOUT}
        for raw, expected in cases.items():
            with self.subTest(raw=raw), \
                    mock.patch.dict(os.environ, {bootstrap.TIMEOUT_ENV: raw}, clear=False):
                self.assertEqual(bootstrap._phase_timeout(bootstrap.PIP_TIMEOUT), expected)

    def test_timeouts_reach_each_phase(self) -> None:
        interpreter = bootstrap.venv_python(self.plugin)
        observed: list[tuple[list[str], float]] = []

        def fake_run(command, *, cwd, timeout=1800.0):
            observed.append(([str(part) for part in command], timeout))
            if 'venv' in command:
                interpreter.parent.mkdir(parents=True)
                interpreter.write_text('#!/bin/sh\n', encoding='utf-8')
                interpreter.chmod(0o755)
            return 0, '', ''

        with mock.patch.object(bootstrap.shutil, 'which', return_value='/usr/bin/uv'), \
                mock.patch.object(bootstrap, '_run', side_effect=fake_run), \
                mock.patch.object(bootstrap, 'seed_tokenizer', return_value=(True, 'seeded')), \
                mock.patch.dict(os.environ, {bootstrap.TIMEOUT_ENV: '42'}, clear=False):
            result = bootstrap.bootstrap(self.plugin)
        self.assertTrue(result['ok'], result['detail'])
        # Every bounded install phase obeys the override; the import probe keeps
        # its own fixed ceiling so a slow import cannot look like a bad venv.
        phases = [(command, timeout) for command, timeout in observed
                  if bootstrap.VERIFY_CODE not in command]
        self.assertTrue(phases)
        for command, timeout in phases:
            self.assertEqual(timeout, 42.0, command)
        self.assertTrue(any('pip' in command for command, _ in phases))
        self.assertTrue(any('venv' in command for command, _ in phases))

    def test_cache_check_ignores_empty_and_foreign_files(self) -> None:
        cache = bootstrap.tokenizer_cache(self.plugin)
        cache.mkdir(parents=True)
        (cache / TOKEN_NAME).write_text('', encoding='utf-8')
        (cache / 'notes.txt').write_text('not a blob', encoding='utf-8')
        self.assertFalse(bootstrap.has_tokenizer_cache(self.plugin))
        (cache / TOKEN_NAME).write_text('blob', encoding='utf-8')
        self.assertTrue(bootstrap.has_tokenizer_cache(self.plugin))


if __name__ == '__main__':
    unittest.main()
