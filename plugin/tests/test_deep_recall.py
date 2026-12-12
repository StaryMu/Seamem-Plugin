"""Deep-recall plumbing tests: budget caps, engine pipeline and MCP/CLI wiring.

No test here uses the network.  The engine tests install a fake Chat Completions
sender through ``ChatBackend.default_sender`` and skip when the engine stack is
absent.  A real-endpoint test runs only with ``SEAMEM_DEEP_LIVE=1``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

PLUGIN = Path(__file__).resolve().parents[1]
SRC = PLUGIN / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin import (cli, config, deep_backend, deep_recall, engine_bridge,
                           mcp)  # noqa: E402
from seamem_plugin.deep_backend import (ChatBackend, DeepBudgetError, DeepConfigError,
                                        DeepSettings, UsageLedger)  # noqa: E402
from seamem_plugin.model import Record  # noqa: E402
from seamem_plugin.store import Store  # noqa: E402

DEEP_ENV = {
    'SEAMEM_DEEP_BASE_URL': 'https://example.invalid/v1',
    'SEAMEM_DEEP_API_KEY': 'test-secret',
    'SEAMEM_DEEP_MODEL': 'test-model',
}
RECORDS = [
    ('u1', 1, 'user', 'Why did we replace redis with sqlite?'),
    ('a1', 2, 'assistant', 'Because SQLite gives transactional local storage and no extra service.'),
    ('u2', 3, 'user', 'We replaced redis with sqlite because memory was low.'),
]
CLAIMS = [
    ('Because SQLite gives transactional local storage and no extra service.',
     'SQLite', 'gives', 'transactional local storage',
     'sqlite', 'gives', 'transactional local storage'),
    ('We replaced redis with sqlite because memory was low.',
     'redis', 'replaced with', 'sqlite', 'redis', 'replaced with', 'sqlite'),
]


def _wire(semantic, cap):
    return {'messages': [{'role': 'system', 'content': 'Return one JSON object.'},
                         {'role': 'user', 'content': json.dumps(dict(semantic))}],
            'max_completion_tokens': cap, 'reasoning_effort': 'medium'}


def _reply(payload, input_tokens=100, output_tokens=20):
    return {'choices': [{'message': {'content': json.dumps(payload)},
                         'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': input_tokens, 'completion_tokens': output_tokens}}


def _fallback_claim(handle, text):
    """One source-backed claim for records that carry none of the fixture quotes."""
    quote = text[:80]
    words = []
    seen = set()
    for match in re.finditer(r'[A-Za-z][A-Za-z0-9]*', quote):
        if match.group().casefold() in seen:
            continue
        seen.add(match.group().casefold())
        words.append((match.group(), match.start()))
        if len(words) == 3:
            break
    if len(words) < 3:
        return None
    (subject, subject_start), (relation, relation_start), (value, value_start) = words
    return dict(source=handle, quote=quote, start=0,
                subject=subject, subject_start=subject_start,
                relation=relation, relation_start=relation_start,
                value=value, value_start=value_start,
                subject_key=subject.casefold(), relation_key=relation.casefold(),
                value_key=value.casefold())


class FakeSender:
    """Deterministic paper observe/relate/description/Planner/Reader responses."""

    def __init__(self) -> None:
        self.plan_calls = 0
        self.always_locate = False
        self.calls = 0
        self.stages = []

    def __call__(self, request):
        self.calls += 1
        body = json.loads(request['messages'][1]['content'])
        stage, payload = body['stage'], body['payload']
        self.stages.append(stage)
        if stage == 'observe':
            claims = []
            for row in payload['sources']:
                matched = False
                for quote, subject, relation, value, sk, rk, vk in CLAIMS:
                    if quote in row['text']:
                        claims.append({'source': row['source'], 'quote': quote,
                                       'subject': subject, 'relation': relation, 'value': value,
                                       'subject_key': sk, 'relation_key': rk, 'value_key': vk})
                        matched = True
                if not matched:
                    claim = _fallback_claim(row['source'], row['text'])
                    if claim is not None:
                        claims.append(claim)
            return _reply({'claims': claims,
                           'complete_sources': [row['source'] for row in payload['sources']]},
                          input_tokens=400, output_tokens=80)
        if stage == 'relate':
            return _reply({'relations': []}, input_tokens=120, output_tokens=10)
        if stage == 'chart_spine':
            return _reply({'gist': 'Chronological account of the cache decision.',
                           'entities': ['redis', 'sqlite']}, input_tokens=200, output_tokens=30)
        if stage == 'chart_spine_merge':
            return _reply({'gist': 'Merged account.', 'entities': []},
                          input_tokens=150, output_tokens=25)
        if stage == 'group_description':
            return _reply({'description': 'Group of records about the cache decision.',
                           'entities': []}, input_tokens=150, output_tokens=25)
        if stage == 'plan':
            self.plan_calls += 1
            if self.always_locate or self.plan_calls == 1:
                return _reply({'action': 'retrieve', 'query': 'redis sqlite', 'owners': [],
                               'retain': [], 'missing': 'find the cache decision',
                               'reason': 'bootstrap local search'},
                              input_tokens=180, output_tokens=20)
            return _reply({'action': 'finish', 'answer': 'sqlite', 'owners': [],
                           'retain': [], 'missing': None, 'reason': ''},
                          input_tokens=180, output_tokens=15)
        if stage == 'answer':
            return _reply({'answer': 'sqlite', 'answer_status': 'answered'},
                          input_tokens=180, output_tokens=15)
        raise AssertionError(f'unexpected stage {stage}')


class SettingsTest(unittest.TestCase):
    def test_missing_endpoint_is_not_configured(self) -> None:
        self.assertFalse(deep_recall.is_configured({}))
        self.assertFalse(DeepSettings.from_env({}).configured)

    def test_partial_configuration_is_not_configured(self) -> None:
        self.assertFalse(deep_recall.is_configured({'SEAMEM_DEEP_BASE_URL': 'https://x/v1'}))
        self.assertFalse(deep_recall.is_configured({'SEAMEM_DEEP_API_KEY': 'k',
                                                    'SEAMEM_DEEP_MODEL': 'm'}))

    def test_plain_http_is_refused_off_loopback(self) -> None:
        with self.assertRaises(DeepConfigError):
            DeepSettings.from_env({**DEEP_ENV, 'SEAMEM_DEEP_BASE_URL': 'http://example.com/v1'})
        settings = DeepSettings.from_env({**DEEP_ENV,
                                          'SEAMEM_DEEP_BASE_URL': 'http://127.0.0.1:8080/v1'})
        self.assertTrue(settings.configured)

    def test_input_limit_cannot_exceed_paper_cap(self) -> None:
        settings = DeepSettings.from_env({**DEEP_ENV, 'SEAMEM_DEEP_INPUT_TOKENS': '999999'})
        self.assertEqual(settings.input_limit, 272000)

    def test_secret_is_not_in_repr(self) -> None:
        self.assertNotIn('test-secret', repr(DeepSettings.from_env(DEEP_ENV)))

    def test_recall_without_endpoint_raises_explicitly(self) -> None:
        with mock.patch.dict(os.environ, {'SEAMEM_DEEP_BASE_URL': ''}, clear=False):
            with self.assertRaises(deep_recall.DeepRecallUnavailable):
                deep_recall.recall('anything')


class ChatBackendTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = DeepSettings(base_url='https://example.invalid/v1', model='m',
                                     api_key='secret', price_input=1.0, price_output=2.0)
        self.ledger = UsageLedger(budget_usd=None, price_input=1.0, price_output=2.0)
        self.sent = []

    def _backend(self, **kwargs):
        def sender(request):
            self.sent.append(request)
            return _reply({'ok': True}, input_tokens=100, output_tokens=20)

        kwargs.setdefault('max_calls', 40)
        return ChatBackend(self.settings, self.ledger, wire=_wire,
                           sender=sender, **kwargs)

    def test_invoke_parses_json_and_accounts_usage(self) -> None:
        backend = self._backend()
        result = backend.invoke('fusion_observe', {'stage': 'observe', 'instruction': 'x',
                                                   'payload': {}})
        self.assertEqual(result, {'ok': True})
        self.assertEqual(backend.calls, 1)
        self.assertEqual(self.ledger.calls, 1)
        self.assertEqual(self.ledger.input_tokens, 100)
        self.assertEqual(self.ledger.output_tokens, 20)
        self.assertAlmostEqual(self.ledger.spent_usd, (100 * 1.0 + 20 * 2.0) / 1_000_000)
        self.assertEqual(self.sent[0]['model'], 'm')

    def test_call_ceiling_blocks_before_dispatch(self) -> None:
        backend = self._backend(max_calls=1)
        backend.invoke('fusion_plan', {'stage': 'plan', 'instruction': 'x', 'payload': {}})
        with self.assertRaises(DeepBudgetError):
            backend.invoke('fusion_plan', {'stage': 'plan', 'instruction': 'x', 'payload': {}})
        self.assertEqual(len(self.sent), 1)

    def test_input_token_ceiling_blocks_before_dispatch(self) -> None:
        backend = self._backend(input_limit=5)
        with self.assertRaises(DeepBudgetError):
            backend.invoke('fusion_observe', {'stage': 'observe', 'instruction': 'x',
                                              'payload': {}})
        self.assertEqual(self.sent, [])

    def test_usd_ceiling_blocks_before_dispatch(self) -> None:
        ledger = UsageLedger(budget_usd=0.0000001, price_input=1000.0, price_output=1000.0)
        backend = ChatBackend(self.settings, ledger, wire=_wire, max_calls=1,
                              sender=lambda request: self.sent.append(request))
        with self.assertRaises(DeepBudgetError):
            backend.invoke('fusion_observe', {'stage': 'observe', 'instruction': 'x',
                                              'payload': {}})
        self.assertEqual(self.sent, [])

    def test_recoverable_interrupt_is_used_for_caps(self) -> None:
        class Boundary(RuntimeError):
            pass

        backend = self._backend(max_calls=0, interrupt=lambda message: Boundary(message))
        with self.assertRaises(Boundary):
            backend.invoke('fusion_plan', {'stage': 'plan', 'instruction': 'x', 'payload': {}})

    def test_invalid_json_is_marked_for_the_engine(self) -> None:
        backend = ChatBackend(self.settings, self.ledger, wire=_wire, max_calls=1,
                              sender=lambda request: {
                                  'choices': [{'message': {'content': 'not json'}}]})
        result = backend.invoke('fusion_plan', {'stage': 'plan', 'instruction': 'x',
                                                'payload': {}})
        self.assertEqual(result['invalid_json'], True)

    def test_request_overrides_are_applied_without_touching_messages(self) -> None:
        settings = DeepSettings(base_url='https://x/v1', model='m', api_key='k',
                                omit=('reasoning_effort',), rename={'max_completion_tokens': 'max_tokens'},
                                parameters={'temperature': 0})
        backend = ChatBackend(settings, UsageLedger(), wire=_wire, max_calls=1,
                              sender=lambda request: _reply({}))
        request = backend.prepare({'stage': 'plan', 'instruction': 'x', 'payload': {}})
        self.assertNotIn('reasoning_effort', request)
        self.assertIn('max_tokens', request)
        self.assertEqual(request['temperature'], 0)
        self.assertEqual(request['messages'][0]['role'], 'system')


class EngineDeepRecallTest(unittest.TestCase):
    """Real construction/query/restore with a fake Chat Completions sender."""

    @classmethod
    def setUpClass(cls) -> None:
        ok, detail = engine_bridge.engine_available()
        if not ok:
            raise unittest.SkipTest('engine unavailable: ' + detail)
        try:
            engine_bridge._load_engine()
        except Exception as error:  # missing numpy/sklearn/tiktoken in this interpreter
            raise unittest.SkipTest(f'engine import failed: {error}')

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.project = self.root / 'project'
        self.project.mkdir()
        self.env = {**os.environ, 'SEAMEM_HOME': str(self.root / 'state'),
                    'SEAMEM_ENGINE_ROOT': str(PLUGIN.parent), **DEEP_ENV}
        patcher = mock.patch.dict(os.environ, self.env, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sender = FakeSender()
        self.addCleanup(setattr, ChatBackend, 'default_sender', ChatBackend.default_sender)
        ChatBackend.default_sender = self.sender
        self._seed_project()

    def _seed_project(self) -> None:
        cfg = config.load(str(self.project))
        # Timestamps are assigned in transcript order for a deterministic join.
        records = [Record('claude-code', 'sess-1', entry, seq, kind, kind,
                          f'2026-12-10T10:00:0{seq}Z', str(self.project), text)
                   for entry, seq, kind, text in RECORDS]
        with Store(cfg.db_path) as store:
            self.assertEqual(store.insert_records(records), len(records))
        self.raw_text = engine_bridge._join_blocks(records)[0]
        self.db_path = cfg.db_path

    def test_build_query_and_restore(self) -> None:
        result = deep_recall.recall('Why did we switch from redis to sqlite?',
                                    project=str(self.project), budget_calls=12)
        self.assertEqual(result['mode'], 'deep')
        self.assertEqual(result['construction']['mode'], 'built')
        self.assertGreaterEqual(result['construction']['claims'], 1)
        self.assertGreaterEqual(result['construction']['structure_units'], 1)
        self.assertIn(result['construction']['descriptions']['status'], ('complete', 'partial'))
        self.assertTrue(result['evidence'])
        for row in result['evidence']:
            self.assertIn(row['text'], self.raw_text)
            self.assertEqual(row['ref']['source_id'], 'claude-code:sess-1')
            self.assertRegex(row['ref']['span_sha256'], r'^[0-9a-f]{64}$')
            self.assertGreater(row['ref']['end'], row['ref']['start'])
        planner = result['stats']['planner']
        self.assertGreater(planner['planner_calls'], 0)
        self.assertLessEqual(planner['planner_calls'], 12)
        self.assertLessEqual(planner['planner_rounds'], 12)
        self.assertEqual(result['limits']['rounds'], 12)
        self.assertEqual(result['limits']['input_tokens'], 272000)
        usage = Path(result['state_dir']) / 'usage.jsonl'
        self.assertTrue(usage.is_file())
        self.assertTrue(list((Path(result['state_dir']) / 'queries').glob('*.json')))

        again = deep_recall.recall('Again: why sqlite?', project=str(self.project),
                                   budget_calls=12)
        self.assertEqual(again['construction']['mode'], 'restored')
        self.assertGreater(again['stats']['planner']['planner_calls'], 0)

    def test_call_cap_stops_gracefully(self) -> None:
        self.sender.always_locate = True
        result = deep_recall.recall('Keep searching', project=str(self.project), budget_calls=2)
        planner = result['stats']['planner']
        self.assertEqual(planner['stop_reason'], 'search_budget_exhausted')
        self.assertEqual(planner['planner_calls'], 2)
        self.assertLessEqual(planner['planner_rounds'], 12)

    def test_long_source_builds_position_descriptions(self) -> None:
        cfg = config.load(str(self.project))
        rows = [Record('claude-code', 'big', f'e{index}', index, 'user', 'user',
                       f'2026-12-11T10:{index // 60:02d}:{index % 60:02d}Z',
                       str(self.project), f'Record {index}: ' + ('cache detail ' * 120))
                for index in range(48)]
        with Store(cfg.db_path) as store:
            store.insert_records(rows)
        result = deep_recall.recall('cache details', project=str(self.project),
                                    budget_calls=4, max_construction_calls=128)
        descriptions = result['construction']['descriptions']
        self.assertGreaterEqual(result['construction']['structure_nodes'], 2)
        self.assertGreaterEqual(descriptions['window_count'], 2)
        self.assertGreaterEqual(descriptions['position_views'], 1)
        self.assertIn(descriptions['status'], ('complete', 'partial'))
        if descriptions['unmatched_position_handles']:
            self.assertEqual(descriptions['status'], 'partial')

    def test_usd_ceiling_refuses_before_any_dispatch(self) -> None:
        with mock.patch.dict(os.environ, {
                'SEAMEM_DEEP_PRICE_INPUT': '1000', 'SEAMEM_DEEP_PRICE_OUTPUT': '1000'}):
            with self.assertRaises(DeepBudgetError):
                deep_recall.recall('Too expensive', project=str(self.project),
                                   budget_calls=4, budget_usd=0.0000001)
        self.assertEqual(self.sender.calls, 0)

    def test_usd_ceiling_requires_prices(self) -> None:
        with mock.patch.dict(os.environ, {'SEAMEM_DEEP_PRICE_INPUT': '',
                                          'SEAMEM_DEEP_PRICE_OUTPUT': ''}):
            with self.assertRaises(DeepConfigError):
                deep_recall.recall('Need prices', project=str(self.project), budget_usd=1.0)


class WiringTest(unittest.TestCase):
    def test_cli_exposes_deep_command(self) -> None:
        args = cli.build_parser().parse_args(['deep', '--query', 'why', '--budget-calls', '7'])
        self.assertEqual(args.query, 'why')
        self.assertEqual(args.budget_calls, 7)
        self.assertEqual(args.func.__name__, 'cmd_deep')

    def test_mcp_keeps_honest_error_without_endpoint(self) -> None:
        with mock.patch.dict(os.environ, {name: '' for name in DEEP_ENV}, clear=False):
            text, is_error = mcp._seamem_recall_deep({'question': 'q'})
        payload = json.loads(text)
        self.assertTrue(is_error)
        self.assertEqual(payload['error'], 'deep_recall_unavailable')
        self.assertIn('No Planner run was attempted', payload['detail'])
        self.assertIn('SEAMEM_DEEP_BASE_URL', payload['configure'])

    def test_mcp_delegates_to_deep_recall_when_configured(self) -> None:
        fake = {'mode': 'deep', 'evidence': [], 'query': 'q'}
        with mock.patch.dict(os.environ, DEEP_ENV, clear=False):
            with mock.patch.object(deep_recall, 'recall', return_value=fake) as called:
                text, is_error = mcp._seamem_recall_deep(
                    {'question': 'q', 'budget_calls': 9, 'budget_usd': 0.5})
        self.assertFalse(is_error)
        self.assertEqual(json.loads(text), fake)
        kwargs = called.call_args.kwargs
        self.assertEqual(kwargs['budget_calls'], 9)
        self.assertEqual(kwargs['budget_usd'], 0.5)


@unittest.skipUnless(os.environ.get('SEAMEM_DEEP_LIVE') == '1'
                     and deep_recall.is_configured(),
                     'live endpoint test needs SEAMEM_DEEP_LIVE=1 and SEAMEM_DEEP_* config')
class LiveDeepRecallTest(unittest.TestCase):
    def test_live_endpoint_returns_evidence_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / 'project'
            project.mkdir()
            os.environ['SEAMEM_HOME'] = str(Path(tmp) / 'state')
            os.environ.setdefault('SEAMEM_ENGINE_ROOT', str(PLUGIN.parent))
            cfg = config.load(str(project))
            records = [Record('claude-code', 'live-1', entry, seq, kind, kind,
                              f'2026-12-10T10:00:0{seq}Z', str(project), text)
                       for entry, seq, kind, text in RECORDS]
            with Store(cfg.db_path) as store:
                store.insert_records(records)
            budget = os.environ.get('SEAMEM_DEEP_LIVE_BUDGET_USD')
            result = deep_recall.recall(
                'Why did we switch from redis to sqlite?', project=str(project),
                budget_calls=4, budget_usd=float(budget) if budget else None)
        self.assertEqual(result['mode'], 'deep')
        self.assertIn('evidence', result)
        self.assertGreater(result['stats']['planner']['planner_calls'], 0)


if __name__ == '__main__':
    unittest.main()
