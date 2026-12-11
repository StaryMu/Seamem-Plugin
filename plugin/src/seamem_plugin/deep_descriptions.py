"""Source-bound generated descriptions for the deep SeaMem construction.

This is the plugin's equivalent of ``runner.descriptions``: it packs the exact
source into chronological windows, asks for one query-blind gist per window,
merges the root only when the 8k-token cap requires it, and binds one group
description per structural ``field``/``position`` node.  Responses are only
accepted through the same source-binding validators the upstream runner uses;
an invalid or unaffordable step is recorded as a gap, never replaced by an
invented description.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from .deep_backend import ChatBackend, DeepError

logger = logging.getLogger(__name__)

WINDOW_CHARS = 64000
ROOT_TOKEN_CAP = 8000


def build(engine: Any, memory: Any, artifact: Mapping[str, Any],
          spans: Sequence[Mapping[str, Any]], backend: ChatBackend, *,
          model: str, snapshot_hash: str) -> dict[str, Any]:
    """Return a descriptions artifact, or an explicit unavailable/gap receipt."""
    try:
        import chart_common as common
        import chart_spine_prepare as prepare
        import chart_spine_requests as requests
        import group_descriptions as groups
        import tiktoken
    except (ImportError, OSError) as error:
        return {'status': 'unavailable', 'reason': f'description modules: {error}'}
    try:
        encoder = tiktoken.get_encoding('o200k_base')
    except (ImportError, OSError, ValueError) as error:
        return {'status': 'unavailable', 'reason': f'tokenizer: {error}'}

    def count(text: str) -> int:
        return len(encoder.encode(text, disallowed_special=()))

    calls_before = backend.calls
    summary: dict[str, Any] = {'status': 'complete', 'errors': [], 'unmatched_position_handles': []}
    try:
        windows = prepare.pack(memory.snapshot, list(spans))
    except (ValueError, AssertionError) as error:
        return {'status': 'unavailable', 'reason': f'window packing: {error}'}
    summary['window_count'] = len(windows)
    gists: list[dict[str, Any]] = []
    for window in windows:
        if backend.remaining <= 0:
            summary['status'] = 'budget_exhausted'
            summary['errors'].append('window_descriptions_budget_exhausted')
            break
        semantic = requests.semantic(window)
        request, value = backend.complete_semantic(
            f"descriptions/{snapshot_hash[:12]}/{window['window_id']}", semantic, WINDOW_CHARS)
        try:
            gists.append(requests.bind_response(
                value, window, common.digest(common.canonical(request)), model=model))
        except ValueError as error:
            summary['status'] = 'flagged'
            summary['errors'].append(f"window:{window['window_id']}:{error}")
            break
    summary['gists'] = len(gists)

    root = None
    if summary['status'] in ('complete', 'flagged') and len(gists) == len(windows):
        try:
            merge = _functions(engine, 'description_root.py.txt',
                               ('ordered_gists', 'view', 'root_plan', 'bind_section', 'finish_root'),
                               {'canonical': common.canonical, 'digest': common.digest,
                                'INSTRUCTION': prepare.INSTRUCTION})
            plan = merge['root_plan'](gists, count)
            sections = []
            for row in plan['merge_requests']:
                if backend.remaining <= 0:
                    summary['status'] = 'budget_exhausted'
                    summary['errors'].append('root_merge_budget_exhausted')
                    break
                request, value = backend.complete_semantic(
                    f"descriptions/{snapshot_hash[:12]}/merge/{row['section_id']}",
                    row['semantic_request'], WINDOW_CHARS)
                sections.append(merge['bind_section'](
                    value, row, common.digest(common.canonical(request))))
            if len(sections) == len(plan['merge_requests']):
                root = merge['finish_root'](plan, sections, count)
        except (ValueError, KeyError, TypeError, AssertionError) as error:
            summary['status'] = 'flagged'
            summary['errors'].append(f'root_merge:{error}')
    summary['root'] = root is not None

    views: dict[str, dict[str, Any]] = {}
    units = {row['unit_id']: row for row in artifact['units']}
    try:
        field_request = _functions(engine, 'field_descriptions.py.txt', ('request',),
                                   {'gd': SimpleNamespace(word_limit=groups.word_limit)})['request']
        binding = _functions(engine, 'description_binding.py.txt', ('normalize', 'normalized_bind'),
                             {'unicodedata': __import__('unicodedata'), 'deepcopy': deepcopy,
                              'old': SimpleNamespace(gd=SimpleNamespace(
                                  validate_response=groups.validate_response),
                                  canonical=common.canonical, digest=common.digest)})
    except (OSError, SyntaxError, ValueError, KeyError) as error:
        summary['status'] = 'unavailable'
        summary['errors'].append(f'frozen description functions: {error}')
        field_request, binding = None, None

    if field_request is not None:
        for handle, node in artifact['nodes'].items():
            if node['kind'] not in ('field', 'position'):
                continue
            if backend.remaining <= 0:
                summary['status'] = 'budget_exhausted'
                summary['errors'].append(f'group_description_budget_exhausted:{handle}')
                break
            try:
                if node['kind'] == 'field':
                    members = [units[key] for key in node['unit_ids']]
                    text = '\n\n'.join(row['text'] for row in members)
                    refs = [row['ref'] for row in members]
                    semantic = field_request(node, text, count(text))
                    request, value = backend.complete_semantic(
                        f"descriptions/{snapshot_hash[:12]}/field/{handle}", semantic, 16384)
                    bound = binding['normalized_bind'](
                        value, semantic, snapshot_hash, refs, text)
                    if bound['status'] != 'accepted':
                        summary['status'] = 'flagged'
                        summary['errors'].append(f'field:{handle}:{bound["errors"]}')
                        continue
                    views[handle] = {
                        'kind': 'gd', 'structure_type': 'unordered_declared_field_group',
                        'description': bound['response']['description'],
                        'entities': bound['response']['entities'], 'member_refs': refs,
                        'snapshot_hash': snapshot_hash, 'query_blind': True, 'derived': True}
                else:
                    refs = [artifact['positional_read_units'].get(key, units[key])['ref']
                            for key in node['unit_ids']]
                    matches = [gist for gist in gists
                               if len(gist['source_segments']) == 1
                               and all(gist['source_segments'][0]['ref'][key] == refs[0][key]
                                       for key in ('source_id', 'source_version', 'source_sha256'))
                               and gist['source_segments'][0]['ref']['start'] == refs[0]['start']
                               and gist['source_segments'][0]['ref']['end'] == refs[-1]['end']]
                    if len(matches) != 1:
                        summary['unmatched_position_handles'].append(handle)
                        continue
                    gist = matches[0]
                    views[handle] = {
                        'kind': 'gd', 'structure_type': 'ordered_section',
                        'description': gist['gist'], 'entities': gist['entities'],
                        'member_refs': refs, 'snapshot_hash': snapshot_hash,
                        'query_blind': True, 'derived': True}
            except (ValueError, KeyError, TypeError, DeepError) as error:
                summary['status'] = 'flagged'
                summary['errors'].append(f'group:{handle}:{error}')
    if summary['unmatched_position_handles'] and summary['status'] == 'complete':
        summary['status'] = 'partial'
    summary['views'] = views
    summary['field_views'] = sum(1 for row in views.values()
                                 if row['structure_type'] == 'unordered_declared_field_group')
    summary['position_views'] = sum(1 for row in views.values()
                                    if row['structure_type'] == 'ordered_section')
    summary['calls'] = backend.calls - calls_before
    return summary


def _functions(engine: Any, relative: str, names: Sequence[str],
               namespace: dict[str, Any]) -> dict[str, Any]:
    """Execute named functions from an engine-frozen source file, like seamem.py."""
    path = Path(engine.root) / 'frozen' / relative
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    nodes = [node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError(f'missing frozen function in {relative}')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace
