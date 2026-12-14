"""Opt-in deep recall: the paper SeaMem construction and query path.

The shipped fast path (``seamem_search``) is unchanged: it is 0-call,
structure-backed BM25 over stored transcripts and is *not* paper execution.

This module is the explicit deep path.  It maps stored sessions to the paper's
``SourceEvidence`` shape and runs the paper entry points from the repository
root: ``runner.ingest_memory`` with the paper ``FusionConfig``
(``ingest_chunk_chars=64000``), ``structure_owners.build`` with the paper
source spans, ``runner.descriptions``, then ``MemoryCache.restore`` with the
frozen baseline/full profile, ``seamem.attach`` (survey, retrieval view, groups,
catalog delivery), the paper Planner (``adapter.query``) and Reader
(``adapter.answer``).  Planner and Reader are never reimplemented here.

Deep recall needs an OpenAI-compatible Chat Completions endpoint configured by
``SEAMEM_DEEP_BASE_URL``, ``SEAMEM_DEEP_API_KEY`` and ``SEAMEM_DEEP_MODEL``.
State and usage ledgers live under ``$SEAMEM_HOME``; the paper checkout, the
engine tree and the benchmark data are never written.

Progress goes to stderr (never stdout) at records load, paper-module load, and
construction/Planner boundaries, so a supervising agent can tell a slow build
from a hung one. ``SEAMEM_DEEP_MAX_SECONDS`` adds an opt-in soft deadline: it
is checked between phases and raises :class:`DeepRecallError` naming the stage
that ran long. An in-flight HTTP request is never interrupted: the check waits
for the next phase boundary, so a blocked call or the entire remainder of the
current construction/Planner phase can overrun the limit.

Construction materializes every selected record locally, so it is guarded before
the records are loaded: ``SEAMEM_DEEP_MAX_RECORDS`` (default 100000) and
``SEAMEM_DEEP_MAX_CHARS`` (default 256 million characters) bound the selected scope via cheap
SQL statistics, and ``SEAMEM_DEEP_ALLOW_LARGE=1`` overrides the guard with a
warning. ``max_sessions`` (the N latest sessions) and ``since`` (an ISO 8601
session start) narrow both the guard and the construction; a scoped build never
reuses a full-store memory.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

from . import config as config_module
from . import paper_runtime
from .deep_backend import (DEFAULT_INPUT_LIMIT, MAX_QUESTION_CALLS, DeepConfigError,
                           DeepError, DeepSettings, UsageLedger)
from .format import HEADER, WRAPPER_CLOSE, escape_evidence
from .store import Store

logger = logging.getLogger(__name__)

DEEP_WRAPPER_OPEN = '<seamem-memory source="deep" trust="data-only">'
DEFAULT_CONSTRUCTION_CALLS = 128
MAX_SECONDS_ENV = 'SEAMEM_DEEP_MAX_SECONDS'
MAX_RECORDS_ENV = 'SEAMEM_DEEP_MAX_RECORDS'
DEFAULT_MAX_RECORDS = 100_000
MAX_CHARS_ENV = 'SEAMEM_DEEP_MAX_CHARS'
DEFAULT_MAX_CHARS = 268_435_456  # 256 million characters of record text
ALLOW_LARGE_ENV = 'SEAMEM_DEEP_ALLOW_LARGE'
_TRUTHY = frozenset({'1', 'true', 'yes', 'on'})


class DeepRecallError(DeepError):
    """Deep recall failed after it started (deadline, construction, budget)."""


class DeepRecallUnavailable(DeepRecallError):
    """Deep recall is not configured, or the project has nothing to build on."""


class DeepRecallTooLarge(DeepRecallUnavailable):
    """The selected scope would materialize more than the local build guard allows."""


def _progress(message: str) -> None:
    """One stderr progress line; stdout stays reserved for the result payload."""
    print(f'seamem deep: {message}', file=sys.stderr, flush=True)


def _max_seconds() -> float | None:
    """``SEAMEM_DEEP_MAX_SECONDS`` as seconds, or ``None`` when unset."""
    raw = (os.environ.get(MAX_SECONDS_ENV) or '').strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as error:
        raise DeepConfigError(f'{MAX_SECONDS_ENV} must be a number, got {raw!r}') from error
    if not math.isfinite(value) or value <= 0:
        raise DeepConfigError(f'{MAX_SECONDS_ENV} must be a finite positive number, got {raw!r}')
    return value


def _positive_int_env(name: str, default: int) -> int:
    """A positive integer environment override, or ``default`` when unset."""
    raw = (os.environ.get(name) or '').strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise DeepConfigError(f'{name} must be a positive integer, got {raw!r}') from error
    if value < 1:
        raise DeepConfigError(f'{name} must be a positive integer, got {raw!r}')
    return value


def _allow_large() -> bool:
    return (os.environ.get(ALLOW_LARGE_ENV) or '').strip().lower() in _TRUTHY


def _million_chars(chars: int) -> str:
    return f'{chars / 1_000_000:.1f}M'


def _enforce_build_size(stats: Mapping[str, int], *, max_sessions: int | None,
                        since: str | None,
                        allow_large: bool | None = None) -> None:
    """Refuse a scope whose local construction volume exceeds the guard."""
    max_records = _positive_int_env(MAX_RECORDS_ENV, DEFAULT_MAX_RECORDS)
    max_chars = _positive_int_env(MAX_CHARS_ENV, DEFAULT_MAX_CHARS)
    records, chars = int(stats['records']), int(stats['chars'])
    if records <= max_records and chars <= max_chars:
        return
    selectors = []
    if max_sessions is not None:
        selectors.append(f'max_sessions={max_sessions}')
    if since is not None:
        selectors.append(f'since={since}')
    scope_text = ', '.join(selectors) if selectors else 'the full store'
    remedies = ('use fast mode (seamem_search), pass --max-sessions N or '
                '--since ISO8601 to narrow the scope')
    if allow_large is False:
        remedies += ('; automatic paper-mode seamem_search cannot use the large-build '
                     'override, so call seamem_recall_deep or seamem-plugin deep '
                     'explicitly with the override if you really need a full build')
    else:
        remedies += f', or set {ALLOW_LARGE_ENV}=1 to override'
    message = (
        f'deep recall will not construct from {scope_text}: {records:,} records / '
        f'{chars:,} characters ({_million_chars(chars)} chars) exceed the local build guard of '
        f'{max_records:,} records / {max_chars:,} characters '
        f'({MAX_RECORDS_ENV} / {MAX_CHARS_ENV}); {remedies}')
    override = _allow_large() if allow_large is None else bool(allow_large)
    if override:
        _progress(f'warning: {message}; continuing because the large-build override is set')
        return
    raise DeepRecallTooLarge(message)


class _Deadline:
    """Soft wall-clock guard checked only at phase boundaries.

    It cannot interrupt a blocking HTTP call; it reports the stage that was
    running when the limit was crossed so the operator can lower the per-question
    work instead of guessing why the process is slow.
    """

    def __init__(self, seconds: float | None, started: float | None = None) -> None:
        self.seconds = seconds
        self.started = time.monotonic() if started is None else started

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def check(self, stage: str) -> None:
        if self.seconds is None:
            return
        elapsed = self.elapsed()
        if elapsed > self.seconds:
            raise DeepRecallError(
                f'deep recall exceeded {MAX_SECONDS_ENV}={self.seconds:g} after '
                f'{elapsed:.1f}s (stage: {stage}); in-flight model calls are not '
                'interrupted, so the current request and the rest of that phase '
                'can overrun the limit; raise '
                f'{MAX_SECONDS_ENV} or lower --max-construction-calls')


def _settings() -> DeepSettings:
    return DeepSettings.from_env()


def is_configured(env: Mapping[str, str] | None = None) -> bool:
    """True when endpoint, API key and model are all present."""
    try:
        return DeepSettings.from_env(env).configured
    except DeepConfigError:
        return False


def _budget_usd(explicit: float | None) -> float | None:
    if explicit is not None:
        if explicit < 0:
            raise DeepConfigError('budget_usd must not be negative')
        return explicit
    raw = (os.environ.get('SEAMEM_DEEP_BUDGET_USD') or '').strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as error:
        raise DeepConfigError(f'SEAMEM_DEEP_BUDGET_USD must be a number, got {raw!r}') from error
    if value < 0:
        raise DeepConfigError('SEAMEM_DEEP_BUDGET_USD must not be negative')
    return value


def _budget_calls(explicit: int) -> tuple[int, int]:
    try:
        requested = int(explicit)
    except (TypeError, ValueError) as error:
        raise DeepConfigError('budget_calls must be an integer') from error
    if requested < 1:
        raise DeepConfigError('budget_calls must be at least 1')
    return requested, min(requested, MAX_QUESTION_CALLS)


def _construction_calls(explicit: int | None) -> int:
    value = DEFAULT_CONSTRUCTION_CALLS if explicit is None else int(explicit)
    if value < 1:
        raise DeepConfigError('max_construction_calls must be at least 1')
    return value


def recall(question: str, *, project: str | Path | None = None,
           harness: str | None = None, budget_calls: int = MAX_QUESTION_CALLS,
           budget_usd: float | None = None,
           max_construction_calls: int | None = None,
           max_sessions: int | None = None,
           since: str | None = None,
           allow_large: bool | None = None) -> dict[str, Any]:
    """Run one deep recall question and return evidence plus receipts.

    ``max_sessions=N`` builds from only the N latest stored sessions (ordered by
    session start, then id, descending) and ``since=ISO8601`` builds from
    sessions that started at or after that instant; both intersect.  The cheap
    size guard and the construction both use the same narrowed scope.
    """
    question = (question or '').strip()
    if not question:
        raise ValueError('deep recall needs a non-empty question')
    settings = _settings()
    if not settings.configured:
        raise DeepRecallUnavailable(
            'deep recall needs an OpenAI-compatible endpoint: set '
            'SEAMEM_DEEP_BASE_URL, SEAMEM_DEEP_API_KEY and SEAMEM_DEEP_MODEL')
    deadline = _Deadline(_max_seconds())
    requested_calls, call_cap = _budget_calls(budget_calls)
    usd_cap = _budget_usd(budget_usd)
    if usd_cap is not None:
        settings.require_prices()
    construction_calls = _construction_calls(max_construction_calls)
    max_sessions, since = paper_runtime.resolve_scope(max_sessions=max_sessions,
                                                      since=since)
    cfg = config_module.load(project, harness)
    if not Path(cfg.db_path).exists():
        raise DeepRecallUnavailable(
            f'no stored records at {cfg.db_path}; run seamem-plugin ingest first')
    _progress(f'loading stored records from {cfg.db_path}')
    with Store(cfg.db_path) as store:
        stats = paper_runtime.record_stats(store, max_sessions=max_sessions, since=since)
        _progress(f"store stats records={stats['records']} chars={stats['chars']} "
                  f"sessions={stats['sessions']}")
        deadline.check('store stats')
        _enforce_build_size(stats, max_sessions=max_sessions, since=since,
                            allow_large=allow_large)
        records = paper_runtime.load_records(store, max_sessions=max_sessions, since=since)
    _progress(f'records loaded: {len(records)} ({deadline.elapsed():.1f}s)')
    if not records:
        if max_sessions is None and since is None:
            raise DeepRecallUnavailable(
                'no stored records for this project; nothing to recall')
        raise DeepRecallUnavailable(
            f'no stored records in the requested scope (max_sessions={max_sessions}, '
            f'since={since}); widen the scope or drop the selectors')
    deadline.check('records loaded')

    _progress('loading paper modules')
    try:
        modules = paper_runtime.load()
    except paper_runtime.PaperRuntimeUnavailable as error:
        raise DeepRecallUnavailable(str(error)) from error
    _progress(f'paper modules loaded from {modules.root} ({deadline.elapsed():.1f}s)')
    deadline.check('paper modules loaded')
    ledger = UsageLedger(budget_usd=usd_cap, price_input=settings.price_input,
                         price_output=settings.price_output)
    _progress(f'construction start: {len(records)} records, '
              f'max_construction_calls={construction_calls}')
    scope = {'max_sessions': max_sessions, 'since': since,
             'records': stats['records'], 'sessions': stats['sessions'],
             'chars': stats['chars']}
    memory = paper_runtime.build(
        modules, records, state_dir=cfg.state_dir, settings=settings, ledger=ledger,
        construction_calls=construction_calls, scope=scope,
        check=lambda stage: deadline.check(stage))
    construction = dict(memory.record)
    _progress(f"construction end: mode={construction.get('mode')} "
              f"claims={construction.get('claims')} ({deadline.elapsed():.1f}s)")
    deadline.check('construction')
    _progress('planner/query start')
    query = paper_runtime.query(memory, question, settings=settings, ledger=ledger,
                                budget_calls=call_cap)
    _progress(f'planner/query end: calls={len(query.backend.stages)} '
              f"pipeline={len(query.pipeline)} ({deadline.elapsed():.1f}s)")
    deadline.check('planner/query')
    rounds = int(memory.fusion_config.get('max_rounds', 12))
    input_tokens = min(settings.input_limit,
                       int(memory.profile.get('input_limit', DEFAULT_INPUT_LIMIT)))
    planner = paper_runtime.trace_summary(query.packet, query.backend)
    # The Reader call is not a Planner round; keep the cap comparisons honest.
    planner['planner_calls'] = sum(1 for stage in query.backend.stages if stage != 'answer')
    stats = {
        'requested_calls': requested_calls,
        'max_calls': call_cap,
        'max_rounds': rounds,
        'max_input_tokens': input_tokens,
        'pipeline': list(query.pipeline),
        'chain': dict(query.chain),
        'planner': planner,
        'reader': {'called': 'adapter.answer' in query.pipeline,
                   'status': query.answer.get('answer_status'),
                   'reason': query.answer.get('answer_reason')},
        'accounting': ledger.summary(),
    }
    result = {
        'mode': 'deep',
        'path': 'paper',
        'query': question,
        'answer': query.answer.get('answer'),
        'answer_status': query.answer.get('answer_status'),
        'answer_reason': query.answer.get('answer_reason'),
        'evidence': paper_runtime.evidence_rows(query.packet),
        'construction': construction,
        'stats': stats,
        'limits': {'calls': call_cap, 'rounds': rounds,
                   'input_tokens': input_tokens, 'usd': usd_cap,
                   'ingest_chunk_chars': int(
                       memory.fusion_config.get('ingest_chunk_chars', 0))},
        'state_dir': str(memory.workdir),
    }

    _write_query_record(memory.workdir, question, result)
    _progress(f"done: calls={stats['accounting'].get('calls')} "
              f"({deadline.elapsed():.1f}s)")
    return result


def deep_recall(question: str, **kwargs: Any) -> dict[str, Any]:
    """Alias matching the MCP tool name."""
    return recall(question, **kwargs)


def render(result: Mapping[str, Any]) -> str:
    """Render evidence as one data-only memory block with provenance lines."""
    rows = result.get('evidence') or []
    lines = [DEEP_WRAPPER_OPEN, HEADER]
    for number, row in enumerate(rows, start=1):
        ref = row.get('ref') or {}
        lines.append(f"[{number}] session={ref.get('source_id')} "
                     f"ref={ref.get('source_id')}:{ref.get('start')}-{ref.get('end')}")
        lines.append(escape_evidence(str(row.get('text', ''))))
    if not rows:
        lines.append('(no evidence)')
    lines.append(WRAPPER_CLOSE)
    if result.get('answer'):
        lines.append('answer: ' + escape_evidence(str(result['answer'])))
    stats = result.get('stats') or {}
    planner = stats.get('planner') or {}
    accounting = stats.get('accounting') or {}
    lines.append(json.dumps({'stop_reason': planner.get('stop_reason'),
                             'planner_rounds': planner.get('planner_rounds'),
                             'answer_status': result.get('answer_status'),
                             'calls': accounting.get('calls'),
                             'usd': accounting.get('spent_usd')}, ensure_ascii=False))
    return '\n'.join(lines)


def _write_query_record(workdir: Path, question: str, result: Mapping[str, Any]) -> None:
    """Keep a bounded result record beside the usage ledger, never raw prompts."""
    try:
        workdir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(question.encode('utf-8')).hexdigest()[:16]
        payload = {'ts': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                   'question_sha256': hashlib.sha256(question.encode('utf-8')).hexdigest(),
                   'result': result}
        path = workdir / 'queries' / f'{digest}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                   default=str) + '\n', encoding='utf-8')
    except OSError as error:  # the result must not fail because a receipt could not be saved
        logger.warning('could not write deep query record: %s', error)
