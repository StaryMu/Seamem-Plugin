"""Proof that deep recall uses the paper restore/profile/attach/Reader chain.

The fake provider is deterministic and never touches the network.  The test
patches the exact paper functions the query path must cross and asserts that
the direct construction ``FusionMemory.query`` is never used.
"""
from __future__ import annotations

import copy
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


LOGICAL = 'descriptions/ctx123/w0001'
REQUEST = {'messages': [{'role': 'system', 'content': 'Return one JSON object.'},
                        {'role': 'user', 'content': 'passage window'}],
           'max_completion_tokens': 1024}


class FakePaperBackend:
    """PaperCalls transport fake: replays canned assistant texts, records requests."""

    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.requests = []
        self.stages = []

    def dispatch_raw(self, logical, request, stage=''):
        self.requests.append(copy.deepcopy(request))
        self.stages.append((logical, stage))
        if not self.responses:
            raise AssertionError('unexpected extra provider call')
        reply = self.responses.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class PaperCallsSchemaTest(unittest.TestCase):
    """Transport-level spine recovery; the paper binders stay untouched."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workdir = Path(self._tmp.name) / 'work'
        self.calls_dir = self.workdir / 'calls'
        self.calls_dir.mkdir(parents=True)
        patcher = mock.patch.dict(os.environ, {'SEAMEM_DEEP_SCHEMA_RETRIES': '2'},
                                  clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _paper_calls(self, responses):
        backend = FakePaperBackend(responses)
        calls = paper_runtime.PaperCalls(self.calls_dir, backend)
        return calls, backend

    def _invalid_files(self):
        return sorted((self.workdir / 'invalid').glob('*.json'))

    def test_spine_extra_key_retries_then_accepts_exact_json(self) -> None:
        calls, backend = self._paper_calls([
            '{"gist": "g", "entities": ["e"], "extra": true}',
            '{"gist": "g", "entities": ["e"]}'])
        request = copy.deepcopy(REQUEST)
        text = calls.call(LOGICAL, request, {'model': 'm'})
        self.assertEqual(text, '{"gist": "g", "entities": ["e"]}')
        self.assertEqual(json.loads(text), {'gist': 'g', 'entities': ['e']})
        self.assertEqual(calls.calls, 2)
        self.assertEqual(calls.schema_retries, 1)
        self.assertEqual(len(backend.requests[0]['messages']), 2)
        self.assertEqual(len(backend.requests[1]['messages']), 3)
        correction = backend.requests[1]['messages'][-1]
        self.assertEqual(correction['role'], 'user')
        self.assertIn('keys must be exactly gist and entities', correction['content'])
        self.assertIn('"gist"', correction['content'])
        self.assertIn('"entities"', correction['content'])
        self.assertIn('one JSON object', correction['content'])
        # The request the paper built is never mutated by a retry.
        self.assertEqual(request, REQUEST)
        self.assertEqual(calls.logical, [LOGICAL, LOGICAL])
        self.assertEqual(self._invalid_files(), [])

    def test_spine_always_invalid_raises_and_saves_raw_artifact(self) -> None:
        raw = '{"gist": "g", "entities": ["ok", ""]}'
        calls, backend = self._paper_calls([
            '{"gist": "g"}', 'plain prose', raw])
        with self.assertRaises(paper_runtime.PaperConstructionError) as caught:
            calls.call(LOGICAL, copy.deepcopy(REQUEST), {'model': 'm'})
        self.assertEqual(calls.calls, 3)
        self.assertEqual(calls.schema_retries, 2)
        message = str(caught.exception)
        self.assertIn(LOGICAL, message)
        self.assertIn('entities must be a list of nonempty strings', message)
        files = self._invalid_files()
        self.assertEqual(len(files), 1)
        self.assertIn(str(files[0]), message)
        artifact = json.loads(files[0].read_text(encoding='utf-8'))
        self.assertEqual(artifact['stage'], LOGICAL)
        self.assertEqual(artifact['reason'], 'entities must be a list of nonempty strings')
        self.assertEqual(artifact['raw_response'], raw)
        self.assertNotIn('messages', artifact)
        self.assertNotIn('passage window', json.dumps(artifact))
        self.assertEqual(len(backend.requests), 3)

    def test_fenced_valid_json_succeeds_without_retry(self) -> None:
        calls, backend = self._paper_calls([
            '```json\n{"gist": "g", "entities": ["e"]}\n```'])
        text = calls.call(LOGICAL, copy.deepcopy(REQUEST), {'model': 'm'})
        self.assertEqual(json.loads(text), {'gist': 'g', 'entities': ['e']})
        self.assertNotIn('```', text)
        self.assertEqual(calls.calls, 1)
        self.assertEqual(calls.schema_retries, 0)
        self.assertEqual(len(backend.requests), 1)
        self.assertEqual(self._invalid_files(), [])

    def test_single_line_fenced_json_succeeds_without_retry(self) -> None:
        calls, backend = self._paper_calls([
            '```json {"gist": "g", "entities": ["e"]}```'])
        text = calls.call(LOGICAL, copy.deepcopy(REQUEST), {'model': 'm'})
        self.assertEqual(json.loads(text), {'gist': 'g', 'entities': ['e']})
        self.assertEqual(calls.calls, 1)
        self.assertEqual(calls.schema_retries, 0)
        self.assertEqual(len(backend.requests), 1)

    def test_strip_fences_handles_single_line_and_multiline(self) -> None:
        from seamem_plugin.paper_runtime import _strip_fences

        inner = '{"gist": "g", "entities": ["e"]}'
        self.assertEqual(_strip_fences('```json ' + inner + '```'), inner)
        self.assertEqual(_strip_fences('``` ' + inner + ' ```'), inner)
        self.assertEqual(_strip_fences('```json\n' + inner + '\n```'), inner)
        self.assertEqual(_strip_fences('``` not-json ```'), 'not-json')
        self.assertEqual(_strip_fences('```json\nnot-json\n```'), 'not-json')
        # Prose outside a fence is never treated as an extractable block.
        prose = 'Here is JSON: ```json ' + inner + '```'
        self.assertEqual(_strip_fences(prose), 'Here is JSON: ```json ' + inner)

    def test_schema_retries_zero_fails_after_one_provider_call(self) -> None:
        calls, _backend = self._paper_calls(['{"gist": "g"}'])
        with mock.patch.dict(os.environ, {'SEAMEM_DEEP_SCHEMA_RETRIES': '0'}):
            with self.assertRaises(paper_runtime.PaperConstructionError):
                calls.call(LOGICAL, copy.deepcopy(REQUEST), {'model': 'm'})
        self.assertEqual(calls.calls, 1)
        self.assertEqual(calls.schema_retries, 0)
        self.assertEqual(len(self._invalid_files()), 1)

    def test_merge_and_field_stages_are_not_schema_validated(self) -> None:
        calls, _backend = self._paper_calls([
            '{"gist": "g", "entities": ["e"], "extra": 1}',
            '```json\n{"description": "d", "entities": []}\n```'])
        merge = calls.call('descriptions/ctx123/merge/section-1',
                           copy.deepcopy(REQUEST), {'model': 'm'})
        field = calls.call('descriptions/ctx123/field/node-1',
                           copy.deepcopy(REQUEST), {'model': 'm'})
        # Extra keys are preserved: this layer never invents or drops fields.
        self.assertEqual(json.loads(merge),
                         {'gist': 'g', 'entities': ['e'], 'extra': 1})
        self.assertEqual(json.loads(field), {'description': 'd', 'entities': []})
        self.assertEqual(calls.calls, 2)
        self.assertEqual(calls.schema_retries, 0)
        self.assertEqual(self._invalid_files(), [])

    def test_schema_retry_env_is_bounded(self) -> None:
        from seamem_plugin.paper_runtime import _schema_retries

        with mock.patch.dict(os.environ, {'SEAMEM_DEEP_SCHEMA_RETRIES': ''}):
            self.assertEqual(_schema_retries(), 2)
        with mock.patch.dict(os.environ, {'SEAMEM_DEEP_SCHEMA_RETRIES': '-4'}):
            self.assertEqual(_schema_retries(), 0)
        with mock.patch.dict(os.environ, {'SEAMEM_DEEP_SCHEMA_RETRIES': '99'}):
            self.assertEqual(_schema_retries(), 5)
        with mock.patch.dict(os.environ, {'SEAMEM_DEEP_SCHEMA_RETRIES': 'abc'}):
            with self.assertRaises(paper_runtime.DeepConfigError):
                _schema_retries()


if __name__ == '__main__':
    unittest.main()
