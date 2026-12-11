"""Tests for the pure DeepSeek helpers: injection, turn collection, install plan."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN_ROOT / 'src'))

from seamem_plugin import deepseek  # noqa: E402
from seamem_plugin.format import WRAPPER_CLOSE, WRAPPER_OPEN  # noqa: E402
from seamem_plugin.model import Evidence, RecallPacket  # noqa: E402

BLOCK = f'{WRAPPER_OPEN}\n[1] ref=sess:u1\nremember the redis decision\n{WRAPPER_CLOSE}'
SESSION = re.compile(r'^deepseek-proxy:[0-9a-f]{12}$')


def packet(text: str = 'remember the redis decision') -> RecallPacket:
    item = Evidence(text=text, ref='sess:u1', session_id='sess', ts='2026-12-11T00:00:00Z',
                    cwd='/work', kind='user', score=1.0)
    return RecallPacket(evidence=(item,), query='redis', budget_chars=6000,
                        used_chars=len(text), trace={'mode': 'recall'})


def empty_packet() -> RecallPacket:
    return RecallPacket(evidence=(), query='', budget_chars=6000, used_chars=0)


class InjectTests(unittest.TestCase):
    def test_string_content_block_appended_to_last_user_message(self) -> None:
        messages = [
            {'role': 'system', 'content': 'be brief'},
            {'role': 'user', 'content': 'hello there'},
            {'role': 'assistant', 'content': 'hi'},
            {'role': 'user', 'content': 'which cache do we use?'},
        ]
        result = deepseek.inject(messages, BLOCK)
        self.assertIsNot(result, messages)
        self.assertEqual(result[3]['content'], 'which cache do we use?\n\n' + BLOCK)
        self.assertEqual(result[1]['content'], 'hello there')
        joined = '\n'.join(m['content'] for m in result if isinstance(m.get('content'), str))
        self.assertEqual(joined.count(WRAPPER_OPEN), 1)

    def test_input_messages_are_not_mutated(self) -> None:
        messages = [{'role': 'user', 'content': 'question'}]
        snapshot = json.dumps(messages, sort_keys=True)
        result = deepseek.inject(messages, BLOCK)
        self.assertEqual(json.dumps(messages, sort_keys=True), snapshot)
        result[0]['content'] = 'changed copy only'
        self.assertEqual(messages[0]['content'], 'question')

    def test_list_content_gains_one_trailing_text_part(self) -> None:
        content = [{'type': 'text', 'text': 'look at this'},
                   {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA'}}]
        messages = [{'role': 'user', 'content': content}]
        result = deepseek.inject(messages, BLOCK)
        parts = result[0]['content']
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0], {'type': 'text', 'text': 'look at this'})
        self.assertEqual(parts[1]['type'], 'image_url')
        self.assertEqual(parts[2], {'type': 'text', 'text': BLOCK})
        self.assertEqual(len(content), 2)

    def test_assistant_only_history_gets_a_new_user_turn(self) -> None:
        result = deepseek.inject([{'role': 'assistant', 'content': 'hi'}], BLOCK)
        self.assertEqual(result[-1], {'role': 'user', 'content': BLOCK})

    def test_empty_packet_returns_an_equal_copy(self) -> None:
        messages = [{'role': 'user', 'content': 'question'}]
        result = deepseek.inject(messages, empty_packet())
        self.assertEqual(result, messages)
        self.assertNotIn(WRAPPER_OPEN, result[0]['content'])
        self.assertNotIn(WRAPPER_OPEN, deepseek.inject(messages, None)[0]['content'])

    def test_packet_is_rendered_with_evidence(self) -> None:
        result = deepseek.inject([{'role': 'user', 'content': 'q'}], packet('redis fact'))
        content = result[0]['content']
        self.assertIn(WRAPPER_OPEN, content)
        self.assertIn('redis fact', content)
        self.assertIn(WRAPPER_CLOSE, content)

    def test_budget_caps_the_block_and_keeps_tags(self) -> None:
        result = deepseek.inject([{'role': 'user', 'content': 'q'}],
                                 packet('x' * 5000), budget_chars=200)
        block = result[0]['content'].split('\n\n', 1)[1]
        self.assertLessEqual(len(block), 200)
        self.assertTrue(block.startswith(WRAPPER_OPEN))
        self.assertTrue(block.endswith(WRAPPER_CLOSE))

    def test_unsupported_content_is_left_alone(self) -> None:
        with self.assertLogs('seamem_plugin.deepseek', level='WARNING'):
            result = deepseek.inject([{'role': 'user', 'content': 42}], BLOCK)
        self.assertEqual(result[0]['content'], 42)

    def test_non_sequence_messages_raise(self) -> None:
        with self.assertRaises(TypeError):
            deepseek.inject('not-a-list', BLOCK)  # type: ignore[arg-type]


class CollectTurnTests(unittest.TestCase):
    REQUEST = {'model': 'deepseek-chat', 'messages': [
        {'role': 'system', 'content': 'system prompt'},
        {'role': 'user', 'content': 'why did we replace redis?'},
    ]}
    RESPONSE = {'choices': [{'message': {'role': 'assistant', 'content': 'because memory'}}]}

    def test_user_and_assistant_records(self) -> None:
        records = deepseek.collect_turn(self.REQUEST, self.RESPONSE)
        self.assertEqual([record.kind for record in records], ['user', 'assistant'])
        self.assertTrue(SESSION.match(records[0].session_id))
        self.assertEqual(records[0].ts, records[1].ts)
        self.assertTrue(records[0].ts.endswith('Z'))
        self.assertEqual(records[0].text, 'why did we replace redis?')
        self.assertEqual(records[1].text, 'because memory')
        self.assertEqual(records[0].harness, 'deepseek')
        self.assertEqual(len({record.entry_id for record in records}), 2)

    def test_secrets_are_redacted(self) -> None:
        secret = 'sk-' + 'a' * 24
        request = {'messages': [{'role': 'user', 'content': f'api_key: {secret}'}]}
        records = deepseek.collect_turn(request, None)
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0].redacted)
        self.assertIn('<redacted>', records[0].text)
        self.assertNotIn(secret, records[0].text)

    def test_text_is_truncated_to_twenty_thousand_chars(self) -> None:
        request = {'messages': [{'role': 'user', 'content': 'x' * 25_000}]}
        records = deepseek.collect_turn(request, None)
        self.assertEqual(len(records[0].text), deepseek.MAX_TURN_CHARS)

    def test_empty_messages_are_skipped(self) -> None:
        request = {'messages': [{'role': 'user', 'content': 'keep me'},
                                {'role': 'assistant', 'content': '   '}]}
        response = {'choices': [{'message': {'role': 'assistant', 'content': ''}}]}
        records = deepseek.collect_turn(request, response)
        self.assertEqual([record.text for record in records], ['keep me'])

    def test_session_id_tracks_the_first_user_message(self) -> None:
        first = deepseek.collect_turn(self.REQUEST, None)[0].session_id
        longer = {'messages': self.REQUEST['messages'] + [
            {'role': 'user', 'content': 'a later unrelated question'}]}
        self.assertEqual(deepseek.collect_turn(longer, None)[0].session_id, first)
        other = {'messages': [{'role': 'user', 'content': 'different first question'}]}
        self.assertNotEqual(deepseek.collect_turn(other, None)[0].session_id, first)

    def test_no_user_message_yields_no_records(self) -> None:
        self.assertEqual(deepseek.collect_turn({'messages': self.REQUEST['messages'][:1]},
                                               self.RESPONSE), [])
        self.assertEqual(deepseek.collect_turn(None, self.RESPONSE), [])

    def test_list_content_and_multiple_choices(self) -> None:
        request = {'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'part one'},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA'}},
            {'type': 'text', 'text': 'part two'}]}]}
        response = {'choices': [
            {'message': {'role': 'assistant', 'content': 'first'}},
            {'message': {'content': [{'type': 'text', 'text': 'second'}]}}]}
        records = deepseek.collect_turn(request, response)
        self.assertEqual([record.text for record in records],
                         ['part one\npart two', 'first', 'second'])
        self.assertEqual([record.kind for record in records],
                         ['user', 'assistant', 'assistant'])


class InstallPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.home = self.base / 'home'
        self.home.mkdir()
        self.state_home = self.base / 'state'
        self._old = {name: os.environ.get(name)
                     for name in ('HOME', 'USERPROFILE', 'SEAMEM_HOME')}
        os.environ['HOME'] = str(self.home)
        os.environ['USERPROFILE'] = str(self.home)
        os.environ['SEAMEM_HOME'] = str(self.state_home)
        self.addCleanup(self._restore)

    def _restore(self) -> None:
        for name, value in self._old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_plan_is_pure_and_describes_the_proxy(self) -> None:
        config_path = self.base / 'nested' / 'config.json'
        plan = deepseek.install_plan(PLUGIN_ROOT, config_path=config_path,
                                     upstream='http://127.0.0.1:9/v1/chat/completions')
        self.assertEqual(plan['base_url'], 'http://127.0.0.1:8765/v1')
        self.assertEqual(plan['upstream'], 'http://127.0.0.1:9/v1/chat/completions')
        self.assertIn('proxy', plan['proxy_command'])
        self.assertEqual(plan['proxy_command'][1], 'proxy')
        self.assertFalse(plan['writes_performed'])
        self.assertTrue(plan['dry_run'])
        self.assertEqual(json.loads(json.dumps(plan)), plan)
        self.assertEqual(Path(plan['sandbox']['path']),
                         self.state_home / 'sandbox' / 'deepseek' / 'deepseek.json')
        self.assertFalse(config_path.exists())
        self.assertFalse((self.base / 'nested').exists())
        self.assertFalse(self.state_home.exists())
        self.assertFalse((self.home / '.deepseek').exists())
        self.assertFalse((self.home / '.codewhale').exists())

    def test_config_write_only_when_a_path_is_given(self) -> None:
        self.assertIsNone(deepseek.install_plan(PLUGIN_ROOT)['config_write'])
        config_path = self.base / 'config.json'
        write = deepseek.install_plan(PLUGIN_ROOT, config_path=config_path)['config_write']
        self.assertEqual(write['key'], 'base_url')
        self.assertEqual(write['value'], 'http://127.0.0.1:8765/v1')
        self.assertEqual(write['format'], 'json')
        toml = deepseek.install_plan(PLUGIN_ROOT, config_path=self.base / 'config.toml')
        self.assertEqual(toml['config_write']['format'], 'toml')

    def test_existing_config_is_never_modified(self) -> None:
        config_path = self.base / 'config.json'
        original = '{"keep": true}\n'
        config_path.write_text(original, encoding='utf-8')
        deepseek.install_plan(PLUGIN_ROOT, config_path=config_path)
        self.assertEqual(config_path.read_text(encoding='utf-8'), original)

    def test_residue_directories_are_refused(self) -> None:
        for name in ('.deepseek', '.codewhale'):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    deepseek.install_plan(PLUGIN_ROOT,
                                          config_path=self.home / name / 'config.json')


if __name__ == '__main__':
    unittest.main()
