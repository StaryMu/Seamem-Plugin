"""Proof that deep recall uses the paper restore/profile/attach/Reader chain.

The fake provider is deterministic and never touches the network.  The test
patches the exact paper functions the query path must cross and asserts that
the direct construction ``FusionMemory.query`` is never used.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

PLUGIN = Path(__file__).resolve().parents[1]
for entry in (PLUGIN / 'src', PLUGIN / 'tests'):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from seamem_plugin import config, deep_recall, engine_bridge, paper_runtime  # noqa: E402
from seamem_plugin.deep_backend import ChatBackend  # noqa: E402
from seamem_plugin.model import Record  # noqa: E402
from seamem_plugin.store import Store  # noqa: E402
from test_deep_recall import DEEP_ENV, RECORDS, FakeSender  # noqa: E402


class PaperPathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ok, detail = engine_bridge.engine_available()
        if not ok:
            raise unittest.SkipTest('engine unavailable: ' + detail)
        try:
            paper_runtime.load()
        except Exception as error:
            raise unittest.SkipTest(f'paper runtime unavailable: {error}')

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.project = self.root / 'project'
        self.project.mkdir()
        patcher = mock.patch.dict(os.environ, {
            'SEAMEM_HOME': str(self.root / 'state'),
            'SEAMEM_ENGINE_ROOT': str(PLUGIN.parent), **DEEP_ENV}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sender = FakeSender()
        self.addCleanup(setattr, ChatBackend, 'default_sender', ChatBackend.default_sender)
        ChatBackend.default_sender = self.sender
        cfg = config.load(str(self.project))
        records = [Record('claude-code', 'sess-1', entry, seq, kind, kind,
                          f'2026-12-10T10:00:0{seq}Z', str(self.project), text)
                   for entry, seq, kind, text in RECORDS]
        with Store(cfg.db_path) as store:
            self.assertEqual(store.insert_records(records), len(records))

    def test_deep_recall_crosses_the_paper_query_chain(self) -> None:
        import gepa_token_bridge
        import harness.memory as harness_memory

        GepaMemory = gepa_token_bridge.GepaMemory
        modules = paper_runtime.load()
        stage_runtime = modules.runner.stage()('runtime')
        calls = {'frozen': 0, 'attach': 0, 'restore': 0, 'query': 0, 'answer': 0}
        frozen = harness_memory.restore

        def counted_frozen(*args, **kwargs):
            calls['frozen'] += 1
            calls['profile'] = kwargs.get('profile')
            calls['arm'] = kwargs.get('arm')
            return frozen(*args, **kwargs)

        attach = modules.seamem.attach

        def counted_attach(memory, context):
            calls['attach'] += 1
            return attach(memory, context)

        restore = modules.runner.MemoryCache.restore

        def counted_restore(cache, context, backend):
            calls['restore'] += 1
            adapter = restore(cache, context, backend)
            calls['adapter'] = type(adapter).__name__
            calls['memory'] = type(adapter.memory).__name__
            return adapter

        query = GepaMemory.query

        def counted_query(self, question):
            calls['query'] += 1
            return query(self, question)

        answer = GepaMemory.answer

        def counted_answer(self, question, packet, *, output_instruction):
            calls['answer'] += 1
            return answer(self, question, packet, output_instruction=output_instruction)

        direct = mock.Mock(side_effect=AssertionError(
            'deep recall called construction FusionMemory.query directly'))
        with mock.patch.object(harness_memory, 'restore', counted_frozen), \
                mock.patch.object(modules.seamem, 'attach', counted_attach), \
                mock.patch.object(modules.runner.MemoryCache, 'restore', counted_restore), \
                mock.patch.object(GepaMemory, 'query', counted_query), \
                mock.patch.object(GepaMemory, 'answer', counted_answer), \
                mock.patch.object(stage_runtime.FusionMemory, 'query', direct):
            result = deep_recall.recall('Why did we switch from redis to sqlite?',
                                        project=str(self.project), budget_calls=12)

        self.assertEqual(calls['frozen'], 1)
        self.assertEqual(calls['profile'], 'baseline')
        self.assertEqual(calls['arm'], 'full')
        self.assertEqual(calls['attach'], 1)
        self.assertEqual(calls['restore'], 1)
        self.assertEqual(calls['query'], 1)
        self.assertEqual(calls['answer'], 1)
        self.assertEqual(calls['adapter'], 'GepaMemory')
        self.assertEqual(calls['memory'], 'SemanticHybridMemory')
        direct.assert_not_called()
        self.assertEqual(result['answer'], 'sqlite')
        self.assertEqual(result['construction']['fusion_config']['ingest_chunk_chars'], 64000)
        self.assertEqual(result['limits']['ingest_chunk_chars'], 64000)
        self.assertEqual(result['stats']['chain']['profile'], 'baseline')
        self.assertIn('adapter.query', result['stats']['pipeline'])
        self.assertIn('adapter.answer', result['stats']['pipeline'])
        self.assertTrue(result['stats']['reader']['called'])

    def test_restored_memory_skips_paper_construction(self) -> None:
        first = deep_recall.recall('Why did we switch from redis to sqlite?',
                                   project=str(self.project), budget_calls=12)
        stages_after_build = list(self.sender.stages)
        second = deep_recall.recall('Again: why sqlite?', project=str(self.project),
                                    budget_calls=12)
        self.assertEqual(first['construction']['mode'], 'built')
        self.assertEqual(second['construction']['mode'], 'restored')
        self.assertNotIn('observe', self.sender.stages[len(stages_after_build):])
        descriptor = json.loads((Path(second['state_dir']) / 'descriptor.json')
                                .read_text(encoding='utf-8'))
        paper_values = {'ingest_chunk_chars': 64000, 'max_rounds': 12,
                        'max_evidence': 192, 'max_read_bytes': 256000,
                        'max_read_tokens': 65536, 'reads_per_locate': 16,
                        'max_owner_visits': 256, 'owner_visits_per_locate': 64,
                        'progressive_control': True}
        for key, value in paper_values.items():
            self.assertEqual(descriptor['config'][key], value, key)
        restore = json.loads((Path(second['state_dir']) / 'contexts'
                              / descriptor['context_id'] / 'restore.json')
                             .read_text(encoding='utf-8'))
        self.assertEqual(restore['stage_root'], 'engine/vendor/query_stage')
        self.assertEqual(restore['stage_arm'], 'reference')


if __name__ == '__main__':
    unittest.main()
