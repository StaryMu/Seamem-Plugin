"""Prepare query-blind packed windows with exact source-to-window mappings."""
from collections import defaultdict
from dataclasses import asdict

from chart_common import canonical, digest

LIMIT = 64000
SEPARATOR = '\n\n'
INSTRUCTION = ('Chronological account of this passage in <=200 words; list the named '
               'people/places/objects that act in it; no interpretation, no outside knowledge.')


def pack(snapshot, spans, limit=LIMIT):
    by_source = defaultdict(list)
    for span in spans:
        by_source[tuple(span['source_key'])].append(span)
    ordered = sorted(enumerate(snapshot.sources), key=lambda pair: (pair[1].sequence, pair[0]))
    windows, pending, text_parts, chars = [], [], [], 0

    def flush():
        nonlocal pending, text_parts, chars
        if not pending:
            return
        text = SEPARATOR.join(text_parts)
        assert len(text) == chars <= limit
        number = len(windows)
        value = dict(window_id=f'w{number:04d}', ordinal=number, snapshot_hash=snapshot.snapshot_hash,
                     text=text, text_sha256=digest(text.encode()), characters=chars, segments=pending)
        value['window_sha256'] = digest(canonical(value))
        windows.append(value)
        pending, text_parts, chars = [], [], 0

    for position, source in ordered:
        source_spans = sorted(by_source.pop(source.key, []), key=lambda row: row['start'])
        cursor = 0
        for span in source_spans:
            a, b = span['start'], span['end']
            assert a == cursor and a < b <= len(source.raw_text), 'Source gap, overlap or invalid span'
            cursor = b
            text = source.raw_text[a:b]
            if len(text) > limit:
                raise ValueError('Indivisible span exceeds the window quota')
            separator = len(SEPARATOR) if pending else 0
            if pending and chars + separator + len(text) > limit:
                flush()
                separator = 0
            start = chars + separator
            ref = asdict(source.ref(a, b))
            assert ref['span_sha256'] == digest(text.encode())
            pending.append(dict(source_position=position, source_sequence=source.sequence,
                                window_start=start, window_end=start+len(text), ref=ref))
            text_parts.append(text)
            chars = start + len(text)
        assert cursor == len(source.raw_text), 'Source content was omitted'
    assert not by_source, 'Unknown source in window census'
    flush()
    for window in windows:
        for segment in window['segments']:
            text = window['text'][segment['window_start']:segment['window_end']]
            assert digest(text.encode()) == segment['ref']['span_sha256']
    return windows
