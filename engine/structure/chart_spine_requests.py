"""Query-blind spine request preparation and source-bound response validation."""

from chart_common import digest
from chart_spine_prepare import INSTRUCTION


def semantic(window):
    assert len(window['text']) <= 64000
    assert digest(window['text'].encode()) == window['text_sha256']
    for row in window['segments']:
        exact = window['text'][row['window_start']:row['window_end']]
        assert digest(exact.encode()) == row['ref']['span_sha256']
    return dict(stage='chart_spine', instruction=INSTRUCTION, payload=dict(
        window_id=window['window_id'], window_ordinal=window['ordinal'], passage=window['text'],
        source_segments=[dict(source_position=s['source_position'], source_sequence=s['source_sequence'],
            window_start=s['window_start'], window_end=s['window_end']) for s in window['segments']],
        output_schema=dict(gist='string: chronological account, at most 200 words',
                           entities='array of strings: named people, places, and objects acting in the passage')))


def bind_response(response, window, request_sha256, model='gpt-5.4-mini'):
    if not isinstance(response, dict) or set(response) != {'gist', 'entities'}:
        raise ValueError('Spine response must contain exactly gist and entities')
    gist, entities = response['gist'], response['entities']
    if not isinstance(gist, str) or not gist.strip() or len(gist.split()) > 200:
        raise ValueError('Spine gist must be nonempty and at most 200 words')
    if not isinstance(entities, list) or not all(isinstance(s, str) and s.strip() for s in entities):
        raise ValueError('Spine entities must be a list of nonempty strings')
    return dict(window_id=window['window_id'], ordinal=window['ordinal'], gist=gist.strip(),
        entities=entities, model=model, request_sha256=request_sha256,
        snapshot_hash=window['snapshot_hash'], window_sha256=window['window_sha256'],
        source_segments=window['segments'], provenance='derived_gist_of_bound_source_window',
        raw_source_fact_certified=False, query_blind=True)
