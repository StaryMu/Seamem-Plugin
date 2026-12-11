"""Tests for the DeepSeek Harness (DSH) zstd JSONL parser."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seamem_plugin.parsers import dsh, for_harness  # noqa: E402

try:
    import zstandard
except ImportError:  # pragma: no cover - environment dependent
    zstandard = None

OPENAI_KEY = 'sk-' + 'abcdefghijklmnopqrstuvwx' + '1234567890'
SESSION_TIME = 1735689600000  # 2025-01-01T00:00:00Z


def encode(*entries: dict) -> bytes:
    """Wire-format a sequence of DSH events as JSONL."""
    return b''.join((json.dumps(entry, ensure_ascii=False) + '\n').encode('utf-8')
                    for entry in entries)


def compress(payload: bytes, *, multi_frame: bool = True) -> bytes:
    """Compress JSONL as concatenated frames, mirroring DSH appends."""
    compressor = zstandard.ZstdCompressor()
    if not multi_frame:
        return compressor.compress(payload)
    return b''.join(compressor.compress(line + b'\n')
                    for line in payload.split(b'\n') if line)


def fixture() -> list[dict]:
    return [
        {'type': 'session', 'version': 4, 'id': 'session-dsh-1',
         'createdAt': SESSION_TIME, 'cwd': '/tmp/dsh-work', 'isSeeded': False},
        {'type': 'step/start', 'seq': -1, 'time': SESSION_TIME,
         'data': {'turn': 1, 'step': 1}},
        {'type': 'user/message', 'seq': 0, 'time': SESSION_TIME + 1000,
         'data': {'id': 'msg-u1', 'role': 'user', 'source': {'kind': 'user'},
                  'content': [{'type': 'text',
                               'text': 'read plugin/README.md\nand report back'}]}},
        {'type': 'assistant/message', 'seq': 1, 'time': SESSION_TIME + 2000,
         'data': {'turn': 1, 'step': 1, 'message': {'role': 'assistant', 'content': [
             {'type': 'reasoning', 'text': 'CHAIN OF THOUGHT MUST VANISH'},
             {'type': 'text', 'text': 'I will read the file.'},
             {'type': 'tool-call', 'id': 'call_1', 'name': 'Read',
              'arguments': '{"file_path": "/tmp/dsh-work/a.py"}'},
             {'type': 'text', 'text': 'Then I will report back.'},
         ]}}},
        {'type': 'tool/result', 'seq': 2, 'time': SESSION_TIME + 3000,
         'data': {'turn': 1, 'step': 1, 'message': {
             'role': 'tool', 'toolCallId': 'call_1',
             'source': {'kind': 'tool', 'callId': 'call_1'},
             'content': [{'type': 'text', 'text': 'print(1)\n'}], 'isError': False}}},
        {'type': 'assistant/message', 'seq': 3, 'time': SESSION_TIME + 4000,
         'data': {'turn': 1, 'step': 2, 'message': {'role': 'assistant', 'content': [
             {'type': 'text', 'text': f'Done. The API key is {OPENAI_KEY}'},
         ]}}},
        {'type': 'turn/end', 'seq': 4, 'time': SESSION_TIME + 5000,
         'data': {'turn': 1}},
    ]


def kinds(records) -> list[str]:
    return [record.kind for record in records]


@unittest.skipIf(zstandard is None, 'zstandard is not installed')
class DshParserTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, name: str, payload: bytes) -> Path:
        path = self.dir / name
        path.write_bytes(payload)
        return path

    def archive(self, *entries: dict, name: str = 'session.v4.jsonl.zstd',
                multi_frame: bool = True) -> Path:
        return self.write(name, compress(encode(*entries), multi_frame=multi_frame))

    def test_maps_session_messages_tools_and_redacts(self) -> None:
        path = self.archive(*fixture())
        records, byte_offset, line_offset = dsh.parse(path)

        self.assertEqual(byte_offset, 0)
        self.assertEqual(line_offset, len(fixture()))
        self.assertEqual(kinds(records),
                         ['user', 'assistant', 'tool', 'assistant', 'tool', 'assistant'])
        self.assertEqual([record.entry_id for record in records],
                         ['dsh-0-0', 'dsh-1-1', 'dsh-1-2', 'dsh-1-3', 'dsh-2-0', 'dsh-3-0'])
        self.assertEqual([record.seq for record in records], [0, 1, 1, 1, 2, 3])
        self.assertEqual({record.harness for record in records}, {'dsh'})
        self.assertEqual({record.session_id for record in records}, {'session-dsh-1'})
        self.assertEqual({record.cwd for record in records}, {'/tmp/dsh-work'})

        self.assertEqual(records[0].text, 'read plugin/README.md\nand report back')
        self.assertEqual(records[0].speaker, 'user')
        self.assertEqual(records[0].ts, '2025-01-01T00:00:01.000Z')
        self.assertFalse(records[0].redacted)

        self.assertEqual(records[1].text, 'I will read the file.')
        self.assertEqual(records[1].speaker, 'assistant')
        self.assertEqual(records[2].text, '{"file_path": "/tmp/dsh-work/a.py"}')
        self.assertEqual(records[2].speaker, 'Read')
        self.assertEqual(records[3].text, 'Then I will report back.')
        self.assertEqual(records[4].text, 'print(1)')
        self.assertEqual(records[4].speaker, 'Read')
        self.assertEqual(records[4].ts, '2025-01-01T00:00:03.000Z')

        self.assertEqual(records[5].text, 'Done. The API key is <redacted>')
        self.assertTrue(records[5].redacted)
        combined = '\n'.join(record.text for record in records)
        self.assertNotIn(OPENAI_KEY, combined)
        self.assertNotIn('CHAIN OF THOUGHT', combined)
        self.assertNotIn('MUST VANISH', combined)

    def test_incremental_line_offsets_and_cross_window_tool_names(self) -> None:
        path = self.archive(*fixture())
        first, byte_offset, line_offset = dsh.parse(path, max_lines=4)
        self.assertEqual(byte_offset, 0)
        self.assertEqual(line_offset, 4)
        self.assertEqual(kinds(first), ['user', 'assistant', 'tool', 'assistant'])

        second, new_byte, new_line = dsh.parse(
            path, byte_offset=byte_offset, line_offset=line_offset)
        self.assertEqual(new_byte, 0)
        self.assertEqual(new_line, 7)
        self.assertEqual(kinds(second), ['tool', 'assistant'])
        self.assertEqual(second[0].speaker, 'Read')
        self.assertEqual(second[0].text, 'print(1)')

        third, final_byte, final_line = dsh.parse(
            path, byte_offset=new_byte, line_offset=new_line)
        self.assertEqual(third, [])
        self.assertEqual((final_byte, final_line), (0, 7))

    def test_tool_payloads_are_truncated_to_2000_chars(self) -> None:
        long_args = 'a' * 3000
        long_output = 'b' * 3000
        path = self.archive(
            {'type': 'session', 'id': 's-2', 'cwd': '/w', 'createdAt': SESSION_TIME},
            {'type': 'assistant/message', 'seq': 0, 'time': SESSION_TIME,
             'data': {'message': {'role': 'assistant', 'content': [
                 {'type': 'tool-call', 'id': 'call_x', 'name': 'Bash',
                  'arguments': long_args}]}}},
            {'type': 'tool/result', 'seq': 1, 'time': SESSION_TIME,
             'data': {'message': {'toolCallId': 'call_x',
                                  'content': [{'type': 'text', 'text': long_output}]}}},
        )
        records, _byte, _line = dsh.parse(path)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].text, 'a' * 2000)
        self.assertEqual(records[1].text, 'b' * 2000)
        self.assertEqual(records[1].speaker, 'Bash')

    def test_session_fallback_and_created_at_timestamp(self) -> None:
        event = {'type': 'user/message', 'seq': 7, 'data': {
            'content': [{'type': 'text', 'text': 'no session event here'}]}}
        path = self.archive(event, name='fallback-session.v4.jsonl.zstd')
        records, _byte, _line = dsh.parse(path)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].session_id, 'fallback-session.v4.jsonl')
        self.assertEqual(records[0].entry_id, 'dsh-7-0')
        self.assertEqual(records[0].ts, '')

        session = {'type': 'session', 'id': 's-3', 'cwd': '/w',
                   'createdAt': SESSION_TIME}
        timed = self.archive(session, event, name='timed.v4.jsonl.zstd')
        records, _byte, _line = dsh.parse(timed)
        self.assertEqual(records[0].ts, '2025-01-01T00:00:00.000Z')
        self.assertEqual(records[0].cwd, '/w')

    def test_malformed_and_unknown_lines_are_skipped_but_counted(self) -> None:
        payload = b'not json\n' + encode(
            {'type': 'job/registered', 'seq': 0, 'data': {'id': 'job-1'}},
            {'type': 'user/message', 'seq': 1, 'time': SESSION_TIME, 'data': {
                'content': [{'type': 'text', 'text': 'survives'}]}},
        )
        path = self.write('mixed.v4.jsonl.zstd', compress(payload))
        records, _byte, line_offset = dsh.parse(path)
        self.assertEqual([record.text for record in records], ['survives'])
        self.assertEqual(line_offset, 3)

    def test_missing_file_returns_the_same_offsets(self) -> None:
        records, byte_offset, line_offset = dsh.parse(
            self.dir / 'absent.v4.jsonl.zstd', line_offset=5)
        self.assertEqual(records, [])
        self.assertEqual((byte_offset, line_offset), (0, 5))

    def test_single_frame_archive_is_read(self) -> None:
        path = self.archive(*fixture(), multi_frame=False)
        records, _byte, line_offset = dsh.parse(path)
        self.assertEqual(len(records), 6)
        self.assertEqual(line_offset, 7)


class DshRegistryTests(unittest.TestCase):
    def test_harness_aliases(self) -> None:
        self.assertIs(for_harness('dsh'), dsh)
        self.assertIs(for_harness('deepseek'), dsh)
        self.assertIs(for_harness('deepseek-harness'), dsh)
        self.assertIs(for_harness('DeepSeek_Harness'), dsh)


if __name__ == '__main__':
    unittest.main()
