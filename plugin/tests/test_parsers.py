"""Tests for Claude Code / Codex transcript parsers and secret redaction."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin.parsers import claude_code, codex, for_harness  # noqa: E402
from seamem_plugin.redact import redact  # noqa: E402

OPENAI_KEY = 'sk-' + 'abcdefghijklmnopqrstuvwx' + '1234567890'


def jsonl(*entries: dict) -> bytes:
    """Wire-format a sequence of transcript entries."""
    return b''.join((json.dumps(entry, ensure_ascii=False) + '\n').encode('utf-8')
                    for entry in entries)


def kinds(records) -> list[str]:
    return [record.kind for record in records]


def speakers(records) -> list[str]:
    return [record.speaker for record in records]


def claude_fixture() -> list[dict]:
    return [
        {'type': 'user', 'message': {'role': 'user', 'content': f'hello, my key is {OPENAI_KEY}'},
         'uuid': 'u1', 'parentUuid': None, 'sessionId': 'sess-1',
         'timestamp': '2026-01-01T00:00:00Z', 'cwd': '/tmp/proj'},
        {'type': 'assistant', 'message': {'role': 'assistant', 'content': [
            {'type': 'text', 'text': 'I will read the file'},
            {'type': 'thinking', 'thinking': 'CHAIN OF THOUGHT MUST VANISH'},
            {'type': 'redacted_thinking', 'data': 'SECRET-BLOB'},
            {'type': 'tool_use', 'id': 'toolu_1', 'name': 'Read',
             'input': {'file_path': '/tmp/proj/a.py', 'padding': 'x' * 3000}},
            {'type': 'tool_use', 'id': 'toolu_2', 'name': 'Bash',
             'input': {'command': 'ls -la'}},
        ]}, 'uuid': 'a1', 'sessionId': 'sess-1',
         'timestamp': '2026-01-01T00:00:01Z', 'cwd': '/tmp/proj'},
        {'type': 'user', 'message': {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 'toolu_1',
             'content': [{'type': 'text', 'text': 'print(1)'}]},
        ]}, 'uuid': 'u2', 'sessionId': 'sess-1',
         'timestamp': '2026-01-01T00:00:02Z', 'cwd': '/tmp/proj'},
        {'type': 'summary', 'summary': 'Session about a.py', 'uuid': 's1',
         'sessionId': 'sess-1', 'timestamp': '2026-01-01T00:00:03Z', 'cwd': '/tmp/proj'},
    ]


class ParserTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, name: str, payload: bytes) -> Path:
        path = self.dir / name
        path.write_bytes(payload)
        return path


class ClaudeCodeParserTests(ParserTestCase):
    def test_blocks_tools_thinking_redaction(self) -> None:
        path = self.write('sess-1.jsonl', jsonl(*claude_fixture()))
        records, byte_offset, line_offset = claude_code.parse(path)

        self.assertEqual(byte_offset, path.stat().st_size)
        self.assertEqual(line_offset, 4)
        self.assertEqual(kinds(records),
                         ['user', 'assistant', 'tool', 'tool', 'tool', 'summary'])
        self.assertEqual(speakers(records),
                         ['user', 'assistant', 'Read', 'Bash', 'Read', 'system'])
        self.assertEqual({record.session_id for record in records}, {'sess-1'})
        self.assertEqual({record.cwd for record in records}, {'/tmp/proj'})
        self.assertEqual(len({record.entry_id for record in records}), len(records))
        self.assertTrue(all(isinstance(record.text, str) and record.text.strip()
                            for record in records))
        combined = '\n'.join(record.text for record in records)
        self.assertNotIn('CHAIN OF THOUGHT', combined)
        self.assertNotIn('SECRET-BLOB', combined)
        self.assertNotIn(OPENAI_KEY, combined)
        self.assertIn('<redacted>', records[0].text)
        self.assertTrue(records[0].redacted)
        self.assertEqual(records[4].text, 'print(1)')
        self.assertIn('/tmp/proj/a.py', records[2].files)
        self.assertLessEqual(len(records[2].text), 2000)
        self.assertGreater(len(json.dumps(claude_fixture()[1])), 3000)
        self.assertIn('ls -la', records[3].text)
        self.assertEqual(records[5].text, 'Session about a.py')
        self.assertEqual([record.seq for record in records], sorted(r.seq for r in records))

    def test_incremental_append_only_returns_new_records(self) -> None:
        entries = claude_fixture()
        path = self.write('sess-1.jsonl', jsonl(*entries[:2]))
        first, byte_offset, line_offset = claude_code.parse(path)
        self.assertEqual(len(first), 4)
        self.assertEqual(line_offset, 2)

        with path.open('ab') as stream:
            stream.write(jsonl(*entries[2:]))
        second, new_byte, new_line = claude_code.parse(
            path, byte_offset=byte_offset, line_offset=line_offset)
        self.assertEqual(kinds(second), ['tool', 'summary'])
        self.assertGreater(new_byte, byte_offset)
        self.assertEqual(new_line, 4)
        self.assertGreater(min(record.seq for record in second),
                           max(record.seq for record in first))

        third, final_byte, final_line = claude_code.parse(
            path, byte_offset=new_byte, line_offset=new_line)
        self.assertEqual(third, [])
        self.assertEqual((final_byte, final_line), (new_byte, new_line))

    def test_partial_last_line_is_not_consumed(self) -> None:
        first_line = jsonl(claude_fixture()[0])
        partial = b'{"type":"user","message":{"role":"user","content":"half'
        path = self.write('partial.jsonl', first_line + partial)
        records, byte_offset, line_offset = claude_code.parse(path)
        self.assertEqual(len(records), 1)
        self.assertEqual(byte_offset, len(first_line))
        self.assertEqual(line_offset, 1)

        with path.open('ab') as stream:
            stream.write(b'"}}\n')
        completed, new_byte, new_line = claude_code.parse(
            path, byte_offset=byte_offset, line_offset=line_offset)
        self.assertEqual([record.text for record in completed], ['half'])
        self.assertEqual(new_byte, path.stat().st_size)
        self.assertEqual(new_line, 2)

    def test_max_lines_skip_and_malformed_lines(self) -> None:
        path = self.write('window.jsonl', jsonl(*claude_fixture()))
        first, byte_offset, line_offset = claude_code.parse(path, max_lines=2)
        self.assertEqual(len(first), 4)
        self.assertEqual(line_offset, 2)
        second, byte_offset, line_offset = claude_code.parse(
            path, byte_offset=byte_offset, line_offset=line_offset, max_lines=2)
        self.assertEqual(kinds(second), ['tool', 'summary'])
        self.assertEqual(line_offset, 4)
        rest, _byte, _line = claude_code.parse(
            path, byte_offset=byte_offset, line_offset=line_offset)
        self.assertEqual(rest, [])

        skipped, _b, skipped_lines = claude_code.parse(
            path, byte_offset=0, line_offset=2)
        self.assertEqual([record.entry_id for record in skipped],
                         [record.entry_id for record in second])
        self.assertEqual(skipped_lines, 4)

        bad = self.write('bad.jsonl', jsonl(claude_fixture()[0]) + b'not json\n'
                         + jsonl(claude_fixture()[1]))
        good, bad_byte, bad_line = claude_code.parse(bad)
        self.assertEqual(len(good), 4)
        self.assertEqual(bad_line, 3)
        self.assertEqual(bad_byte, bad.stat().st_size)

    def test_tool_result_resolves_across_windows(self) -> None:
        path = self.write('cross.jsonl', jsonl(*claude_fixture()))
        _first, byte_offset, line_offset = claude_code.parse(path, max_lines=2)
        second, _b, _l = claude_code.parse(
            path, byte_offset=byte_offset, line_offset=line_offset)
        self.assertEqual(second[0].speaker, 'Read')
        self.assertEqual(second[0].text, 'print(1)')

    def test_session_and_entry_fallbacks(self) -> None:
        entry = {'type': 'user', 'message': {'role': 'user', 'content': 'side chain text'},
                 'isSidechain': True, 'timestamp': 't', 'cwd': '/p'}
        path = self.write('fallback-session.jsonl', jsonl(entry))
        records, _b, _l = claude_code.parse(path)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].session_id, 'fallback-session')
        self.assertEqual(len(records[0].entry_id), 16)
        self.assertEqual(records[0].kind, 'user')

        unknown = self.write('unknown.jsonl', jsonl({'type': 'system', 'content': 'skip me'},
                                                    {'type': 'user', 'message': {}}))
        self.assertEqual(claude_code.parse(unknown)[0], [])


class CodexParserTests(ParserTestCase):
    def fixture(self) -> list[dict]:
        return [
            {'timestamp': 't0', 'type': 'session_meta',
             'payload': {'id': 'cx-1', 'cwd': '/work', 'originator': 'codex_cli_rs'}},
            {'timestamp': 't1', 'type': 'response_item', 'payload': {
                'type': 'message', 'role': 'user',
                'content': [{'type': 'input_text', 'text': 'fix the bug'}]}},
            {'timestamp': 't2', 'type': 'response_item', 'payload': {
                'type': 'reasoning', 'summary': [{'type': 'summary_text',
                                                  'text': 'THINKING MUST VANISH'}]}},
            {'timestamp': 't3', 'type': 'response_item', 'payload': {
                'type': 'function_call', 'name': 'shell',
                'arguments': '{"command":["ls"]}', 'call_id': 'call_1'}},
            {'timestamp': 't4', 'type': 'response_item', 'payload': {
                'type': 'function_call_output', 'call_id': 'call_1', 'output': 'a.py'}},
            {'timestamp': 't5', 'type': 'response_item', 'payload': {
                'type': 'custom_tool_call', 'name': 'apply_patch',
                'input': '*** Begin Patch', 'call_id': 'call_2'}},
            {'timestamp': 't6', 'type': 'response_item', 'payload': {
                'type': 'custom_tool_call_output', 'call_id': 'call_2',
                'output': 'Done!'}},
            {'timestamp': 't7', 'type': 'response_item', 'payload': {
                'type': 'local_shell_call', 'call_id': 'call_3',
                'action': {'type': 'exec', 'command': ['pwd']}}},
            {'timestamp': 't8', 'type': 'event_msg', 'payload': {
                'type': 'agent_message', 'message': 'All set.'}},
            {'timestamp': 't9', 'type': 'event_msg', 'payload': {
                'type': 'agent_reasoning', 'text': 'ANOTHER THOUGHT'}},
            {'role': 'user', 'content': 'legacy shape'},
        ]

    def test_supported_shapes(self) -> None:
        path = self.write('rollout-2026.jsonl', jsonl(*self.fixture()))
        records, byte_offset, line_offset = codex.parse(path)
        self.assertEqual(byte_offset, path.stat().st_size)
        self.assertEqual(line_offset, len(self.fixture()))
        self.assertEqual(kinds(records),
                         ['user', 'tool', 'tool', 'tool', 'tool', 'tool',
                          'assistant', 'user'])
        self.assertEqual(speakers(records),
                         ['user', 'shell', 'shell', 'apply_patch', 'apply_patch',
                          'shell', 'assistant', 'user'])
        self.assertEqual({record.session_id for record in records}, {'cx-1'})
        self.assertEqual({record.cwd for record in records}, {'/work'})
        self.assertEqual([record.ts for record in records],
                         ['t1', 't3', 't4', 't5', 't6', 't7', 't8', ''])
        combined = '\n'.join(record.text for record in records)
        self.assertNotIn('THINKING MUST VANISH', combined)
        self.assertNotIn('ANOTHER THOUGHT', combined)
        self.assertEqual(records[2].text, 'a.py')
        self.assertEqual(records[4].text, 'Done!')
        self.assertIn('pwd', records[5].text)
        self.assertEqual(records[7].text, 'legacy shape')
        self.assertEqual(len({record.entry_id for record in records}), len(records))

    def test_incremental_and_context_seeding(self) -> None:
        entries = [
            {'timestamp': 't0', 'type': 'session_meta',
             'payload': {'id': 'cx-1', 'cwd': '/work'}},
            {'timestamp': 't1', 'type': 'response_item', 'payload': {
                'type': 'function_call', 'name': 'shell',
                'arguments': '{"command":["ls"]}', 'call_id': 'call_1'}},
            {'timestamp': 't2', 'type': 'response_item', 'payload': {
                'type': 'function_call_output', 'call_id': 'call_1', 'output': 'a.py'}},
            {'timestamp': 't3', 'type': 'event_msg', 'payload': {
                'type': 'agent_message', 'message': 'All set.'}},
        ]
        path = self.write('rollout-ctx.jsonl', jsonl(*entries))
        first, byte_offset, line_offset = codex.parse(path, max_lines=2)
        self.assertEqual([record.speaker for record in first], ['shell'])
        self.assertEqual(line_offset, 2)

        second, new_byte, new_line = codex.parse(
            path, byte_offset=byte_offset, line_offset=line_offset, max_lines=1)
        self.assertEqual([record.speaker for record in second], ['shell'])
        self.assertEqual(second[0].text, 'a.py')
        self.assertEqual(second[0].session_id, 'cx-1')
        self.assertEqual(second[0].cwd, '/work')

        rest, _b, _l = codex.parse(path, byte_offset=new_byte, line_offset=new_line)
        self.assertEqual(kinds(rest), ['assistant'])
        self.assertEqual(rest[0].session_id, 'cx-1')
        self.assertEqual(rest[0].cwd, '/work')

    def test_redaction_truncation_and_empty_lines(self) -> None:
        path = self.write('rollout-secret.jsonl', jsonl(
            {'timestamp': 't0', 'type': 'session_meta', 'payload': {'id': 'cx-2', 'cwd': '/w'}},
            {'timestamp': 't1', 'type': 'response_item', 'payload': {
                'type': 'function_call', 'name': 'shell',
                'arguments': json.dumps({'api_key': OPENAI_KEY, 'padding': 'y' * 3000}),
                'call_id': 'c9'}},
            {'timestamp': 't2', 'type': 'response_item', 'payload': {
                'type': 'message', 'role': 'user',
                'content': [{'type': 'input_text', 'text': 'PASSWORD=hunter2'}]}},
        ))
        records, _b, _l = codex.parse(path)
        tool, user = records
        self.assertLessEqual(len(tool.text), 2000)
        self.assertNotIn(OPENAI_KEY, tool.text)
        self.assertIn('<redacted>', tool.text)
        self.assertTrue(tool.redacted)
        self.assertNotIn('hunter2', user.text)
        self.assertTrue(user.redacted)


class RegistryAndRedactionTests(unittest.TestCase):
    def test_for_harness_aliases(self) -> None:
        self.assertIs(for_harness('claude-code'), claude_code)
        self.assertIs(for_harness('Claude_Code'), claude_code)
        self.assertIs(for_harness('codex'), codex)
        self.assertIs(for_harness('codex-cli'), codex)
        with self.assertRaises(ValueError):
            for_harness('unknown-harness')

    def test_redact_patterns(self) -> None:
        cases = {
            f'key {OPENAI_KEY}': 'sk-',
            'github ' + 'ghp_' + 'abcdefghijklmnopqrstuvwxyz012345': 'ghp_',
            'aws ' + 'AKIA' + 'IOSFODNN7EXAMPLE': 'AKIA',
            'slack ' + 'xoxb-' + '123456789012-abcdefghij': 'xoxb-',
            'api_key = "abcdef123456"': 'abcdef123456',
            'secret: supersecretvalue': 'supersecretvalue',
            'Authorization: Bearer abcdefghijklmnop123': 'abcdefghijklmnop123',
            'OPENAI_API_KEY=abcdef1234567890': 'abcdef1234567890',
            '-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----': 'MIIEow',
        }
        for text, secret in cases.items():
            with self.subTest(text=text):
                cleaned, hit = redact(text)
                self.assertTrue(hit)
                self.assertNotIn(secret, cleaned)
                self.assertIn('<redacted>', cleaned)
                again, second_hit = redact(cleaned)
                self.assertEqual(again, cleaned)
                self.assertFalse(second_hit)

        clean, hit = redact('nothing sensitive here')
        self.assertEqual(clean, 'nothing sensitive here')
        self.assertFalse(hit)
        self.assertEqual(redact(''), ('', False))
        kept, _ = redact('api_key=abcdef123456')
        self.assertIn('api_key=', kept)


if __name__ == '__main__':
    unittest.main()
