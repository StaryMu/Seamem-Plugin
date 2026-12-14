"""Tests for engine_bridge.build_shard and the JSON-only shard reader.

The real-engine test needs numpy, scikit-learn and tiktoken.  Run it with an
engine-capable interpreter via ``SEAMEM_TEST_PYTHON``; without that variable the
test is attempted in-process and skipped with a clear message when the engine
stack (or its tokenizer cache) is missing.  The JSON-only tests always run.

Every build happens under a temporary ``SEAMEM_HOME`` and a temporary tiktoken
cache; nothing in the real home or the engine checkout is touched.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SRC = Path(__file__).resolve().parents[1] / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import engine_bridge, shards  # noqa: E402

CHILD_FLAG = 'SEAMEM_SHARD_TEST_CHILD'
CHILD_WORK = 'SEAMEM_SHARD_TEST_WORK'
RESULT_PREFIX = 'SHARD_TEST_RESULT '
SKIP_PREFIX = 'SHARD_TEST_SKIP '
SESSION = 'sess-shard-test'
BLOCK_ONE = ('[2026-12-11T00:00:00Z] user: We keep the memory index in SQLite '
             'because it stays local.')
BLOCK_TWO = ('[2026-12-11T00:00:05Z] assistant: I will keep the WAL journal and index '
             'records by session and sequence.')
RAW_TEXT = BLOCK_ONE + '\n\n' + BLOCK_TWO


# -- synthetic JSON shards (no engine) ---------------------------------------

def _fake_shard(state_dir: str | Path, harness: str, session_id: str, epoch: str,
                built_at: str) -> Path:
    root = Path(state_dir) / 'shards' / harness / session_id / epoch
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        'harness': harness, 'session_id': session_id, 'epoch': epoch,
        'source_id': f'{harness}:{session_id}', 'source_sha256': 'a' * 64,
        'snapshot_hash': 'b' * 64, 'artifact_sha256': 'c' * 64, 'built_at': built_at,
        'provider_calls': 0, 'record_map': [], 'engine_version': '',
    }
    structure = {
        'schema': 1, 'snapshot_hash': 'b' * 64, 'roots': ['node-1'],
        'nodes': {'node-1': {'handle': 'node-1', 'kind': 'source', 'parent': None,
                             'children': [], 'unit_ids': ['unit-1'], 'metadata': {}}},
        'units': [{'unit_id': 'unit-1',
                   'ref': {'source_id': f'{harness}:{session_id}', 'source_version': 1,
                           'source_sha256': 'a' * 64, 'start': 0, 'end': 5,
                           'span_sha256': 'd' * 64},
                   'text': 'hello'}],
        'positional_read_units': {},
    }
    (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    (root / 'structure.json').write_text(json.dumps(structure), encoding='utf-8')
    (root / 'snapshot.json').write_text(json.dumps({'sources': []}), encoding='utf-8')
    return root


class ShardJsonTest(unittest.TestCase):
    """Reader behaviour that must work with a bare stdlib interpreter."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.state = Path(self._tmp.name) / 'state'

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_missing_state_dir_is_empty(self) -> None:
        self.assertEqual(shards.load_shards(self.state), [])
        self.assertIsNone(shards.latest_shard(self.state, SESSION))

    def test_load_shards_newest_first_and_limit(self) -> None:
        _fake_shard(self.state, 'claude-code', 'old', 'epoch-1', '2026-01-01T00:00:00Z')
        _fake_shard(self.state, 'claude-code', 'new', 'epoch-2', '2026-02-01T00:00:00Z')
        _fake_shard(self.state, 'codex', 'new', 'epoch-3', '2026-03-01T00:00:00Z')
        loaded = shards.load_shards(self.state)
        self.assertEqual([shard.epoch for shard in loaded], ['epoch-3', 'epoch-2', 'epoch-1'])
        self.assertEqual(len(shards.load_shards(self.state, limit=2)), 2)
        self.assertEqual(shards.load_shards(self.state, limit=0), [])

    def test_latest_shard_tracks_newest_epoch(self) -> None:
        _fake_shard(self.state, 'claude-code', 'shared', 'epoch-a', '2026-01-01T00:00:00Z')
        _fake_shard(self.state, 'claude-code', 'shared', 'epoch-b', '2026-01-02T00:00:00Z')
        latest = shards.latest_shard(self.state, 'shared')
        self.assertIsNotNone(latest)
        assert latest is not None
        self.assertEqual(latest.epoch, 'epoch-b')
        self.assertEqual(latest.harness, 'claude-code')
        self.assertEqual(latest.session_id, 'shared')
        self.assertIn('node-1', latest.nodes)
        self.assertEqual(len(latest.units), 1)
        self.assertEqual(latest.snapshot_path.name, 'snapshot.json')
        self.assertIsNone(shards.latest_shard(self.state, 'absent'))

    def test_incomplete_or_corrupt_shard_is_skipped(self) -> None:
        good = _fake_shard(self.state, 'claude-code', 'good', 'epoch-good',
                           '2026-01-01T00:00:00Z')
        broken = _fake_shard(self.state, 'claude-code', 'broken', 'epoch-broken',
                             '2026-02-01T00:00:00Z')
        (broken / 'structure.json').unlink()
        corrupt = _fake_shard(self.state, 'claude-code', 'corrupt', 'epoch-corrupt',
                              '2026-03-01T00:00:00Z')
        (corrupt / 'manifest.json').write_text('{not json', encoding='utf-8')
        loaded = shards.load_shards(self.state)
        self.assertEqual([shard.epoch for shard in loaded], ['epoch-good'])
        self.assertEqual(loaded[0].root, good)


# -- real engine build -------------------------------------------------------

def _engine_case(workdir: Path) -> dict:
    """Build one synthetic two-record session and verify every artifact."""
    from seamem_plugin import config
    from seamem_plugin.model import Record

    os.environ['SEAMEM_HOME'] = str(workdir / 'home')
    os.environ['SEAMEM_TIKTOKEN_CACHE'] = str(workdir / 'tiktoken')
    cfg = config.load(root=workdir / 'project', harness='claude-code')
    records = [
        Record(harness='claude-code', session_id=SESSION, entry_id='entry-1', seq=0,
               kind='user', speaker='user', ts='2026-12-11T00:00:00Z', cwd='/tmp/project',
               text='We keep the memory index in SQLite because it stays local.'),
        Record(harness='claude-code', session_id=SESSION, entry_id='entry-2', seq=1,
               kind='assistant', speaker='assistant', ts='2026-12-11T00:00:05Z',
               cwd='/tmp/project',
               text='I will keep the WAL journal and index records by session and sequence.'),
    ]
    manifest = engine_bridge.build_shard(cfg, records)
    root = Path(cfg.state_dir) / 'shards' / 'claude-code' / SESSION / manifest['epoch']
    snapshot = json.loads((root / 'snapshot.json').read_text(encoding='utf-8'))
    structure = json.loads((root / 'structure.json').read_text(encoding='utf-8'))

    # Manifest and block offsets describe exactly the joined text.
    assert manifest['provider_calls'] == 0, manifest['provider_calls']
    assert manifest['harness'] == 'claude-code' and manifest['session_id'] == SESSION
    assert manifest['source_id'] == f'claude-code:{SESSION}'
    assert manifest['epoch'] == hashlib.sha256(RAW_TEXT.encode('utf-8')).hexdigest()[:16]
    assert manifest['source_sha256'] == hashlib.sha256(RAW_TEXT.encode('utf-8')).hexdigest()
    assert (root / 'structure.json').name == 'structure.json'
    assert hashlib.sha256((root / 'structure.json').read_bytes()).hexdigest() == \
        manifest['artifact_sha256']
    assert root.name == manifest['epoch'] and root.parent.name == SESSION
    source = snapshot['sources'][0]
    assert source['raw_text'] == RAW_TEXT, source['raw_text']
    metadata = source['declared_metadata']
    assert metadata['session_id'] == SESSION and metadata['sessions'] == []
    assert metadata['time'] == '2026-12-11T00:00:00Z..2026-12-11T00:00:05Z', metadata['time']
    record_map = manifest['record_map']
    assert [row['entry_id'] for row in record_map] == ['entry-1', 'entry-2']
    assert [RAW_TEXT[row['start']:row['end']] for row in record_map] == [BLOCK_ONE, BLOCK_TWO]
    assert record_map[0]['start'] == 0 and record_map[-1]['end'] == len(RAW_TEXT)

    # The structure overlay is a real engine artifact.
    assert structure['snapshot_hash'] == manifest['snapshot_hash']
    assert structure['nodes'], 'structure has no nodes'
    assert structure['units'], 'structure has no units'
    assert structure['configuration']['provider_calls'] == 0

    # A JSON reload round-trips without the engine.
    loaded = shards.load_shards(cfg.state_dir)
    assert len(loaded) == 1, len(loaded)
    assert loaded[0].epoch == manifest['epoch'] and loaded[0].root == root
    assert dict(loaded[0].manifest) == manifest
    assert loaded[0].structure == structure
    assert shards.latest_shard(cfg.state_dir, SESSION) is not None
    assert shards.latest_shard(cfg.state_dir, 'other') is None

    # The same epoch is reused instead of rebuilt.
    before = (root / 'structure.json').stat().st_mtime_ns
    again = engine_bridge.build_shard(cfg, records)
    after = (root / 'structure.json').stat().st_mtime_ns
    assert again == manifest and before == after, 'shard was rebuilt instead of reused'

    return {
        'ok': True, 'state_dir': cfg.state_dir, 'epoch': manifest['epoch'],
        'provider_calls': manifest['provider_calls'], 'record_map': len(record_map),
        'nodes': len(structure['nodes']), 'units': len(structure['units']),
        'reused': again == manifest and before == after, 'manifest': manifest,
    }


def _engine_root_for(python: str | Path) -> Path | None:
    """Find the SeaMem checkout that owns a venv interpreter, without resolving symlinks."""
    for parent in Path(os.path.abspath(python)).parents:
        if (parent / 'engine' / 'bridge' / 'stage_query_bridge.py').is_file():
            return parent
    return None


def _parse_child(completed: subprocess.CompletedProcess[str]) -> dict:
    for line in completed.stdout.splitlines():
        if line.startswith(SKIP_PREFIX):
            raise unittest.SkipTest(line[len(SKIP_PREFIX):])
    if completed.returncode != 0:
        raise AssertionError(f'engine child failed ({completed.returncode}):\n'
                             f'{completed.stderr[-4000:]}')
    for line in completed.stdout.splitlines():
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    raise AssertionError(f'engine child printed no result:\n{completed.stdout[-4000:]}\n'
                         f'{completed.stderr[-2000:]}')


class EngineShardTest(unittest.TestCase):
    """End-to-end build against the real SeaMem engine."""

    def test_build_reuse_and_json_reload(self) -> None:
        python = os.environ.get('SEAMEM_TEST_PYTHON')
        with tempfile.TemporaryDirectory() as tmp:
            if python:
                result = _run_engine_child(Path(python), Path(tmp))
            else:
                result = self._run_in_process(Path(tmp))
            self.assertEqual(result['provider_calls'], 0)
            self.assertEqual(result['record_map'], 2)
            self.assertGreater(result['nodes'], 0, 'structure has no nodes')
            self.assertGreater(result['units'], 0, 'structure has no units')
            self.assertTrue(result['reused'], 'second build did not reuse the artifact')
            # Engine-free reload from the child's temp state directory.
            loaded = shards.load_shards(result['state_dir'])
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].epoch, result['epoch'])
            self.assertEqual(dict(loaded[0].manifest), result['manifest'])

    def _run_in_process(self, workdir: Path) -> dict:
        saved = {name: os.environ.get(name) for name in (
            'SEAMEM_HOME', 'SEAMEM_TIKTOKEN_CACHE', 'SEAMEM_ENGINE_ROOT', 'TIKTOKEN_CACHE_DIR')}
        inferred = _engine_root_for(sys.executable) if sys.executable else None
        if inferred is not None and not saved['SEAMEM_ENGINE_ROOT']:
            os.environ['SEAMEM_ENGINE_ROOT'] = str(inferred)
        try:
            return _engine_case(workdir)
        except engine_bridge.EngineUnavailable as error:
            self.skipTest(f'SeaMem engine unavailable: {error}')
        except (ImportError, ModuleNotFoundError) as error:
            self.skipTest(f'SeaMem engine dependencies missing: {error}')
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        raise AssertionError('unreachable')

    def test_engine_available_returns_tuple(self) -> None:
        saved = {name: os.environ.get(name)
                 for name in ('SEAMEM_TIKTOKEN_CACHE', 'TIKTOKEN_CACHE_DIR')}
        with tempfile.TemporaryDirectory() as tmp:
            os.environ['SEAMEM_TIKTOKEN_CACHE'] = str(Path(tmp) / 'tiktoken')
            try:
                ok, detail = engine_bridge.engine_available()
            finally:
                for name, value in saved.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
        self.assertIsInstance(ok, bool)
        self.assertIsInstance(detail, str)
        self.assertTrue(detail)


def _run_engine_child(python: Path, workdir: Path) -> dict:
    if not Path(os.path.abspath(python)).exists():
        raise AssertionError(f'SEAMEM_TEST_PYTHON does not exist: {python}')
    environment = os.environ.copy()
    environment[CHILD_FLAG] = '1'
    environment[CHILD_WORK] = str(workdir)
    if not environment.get('SEAMEM_ENGINE_ROOT'):
        inferred = _engine_root_for(python)
        if inferred is not None:
            environment['SEAMEM_ENGINE_ROOT'] = str(inferred)
    completed = subprocess.run([str(python), str(Path(__file__).resolve())],
                               capture_output=True, text=True, env=environment, timeout=900)
    return _parse_child(completed)


def _child_main() -> int:
    workdir = Path(os.environ[CHILD_WORK])
    try:
        result = _engine_case(workdir)
    except engine_bridge.EngineUnavailable as error:
        print(f'{SKIP_PREFIX}SeaMem engine unavailable: {error}')
        return 0
    except (ImportError, ModuleNotFoundError) as error:
        print(f'{SKIP_PREFIX}SeaMem engine dependencies missing: {error}')
        return 0
    print(RESULT_PREFIX + json.dumps(result, ensure_ascii=False))
    return 0


class SearchLimitTests(unittest.TestCase):
    def test_small_store_uses_the_default_window(self) -> None:
        from seamem_plugin import shards
        with mock.patch.object(shards, 'count_shards', return_value=10):
            self.assertEqual(shards.search_limit('/tmp/state'), shards.DEFAULT_SEARCH_LIMIT)

    def test_large_store_uses_the_newest_shard_only(self) -> None:
        from seamem_plugin import shards
        with mock.patch.object(shards, 'count_shards', return_value=201):
            self.assertEqual(shards.search_limit('/tmp/state'), 1)

    def test_explicit_override_wins(self) -> None:
        from seamem_plugin import shards
        with mock.patch.dict(os.environ, {'SEAMEM_SEARCH_MAX_SHARDS': '9'}, clear=False), \
                mock.patch.object(shards, 'count_shards', return_value=201):
            self.assertEqual(shards.search_limit('/tmp/state'), 9)


if __name__ == '__main__':
    if os.environ.get(CHILD_FLAG) == '1':
        raise SystemExit(_child_main())
    unittest.main()
