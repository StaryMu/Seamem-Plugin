"""Opt-in deep recall: real SeaMem construction plus the engine query Planner.

The shipped fast path (``seamem_search``) is 0-call and structure-only.  This
module is its explicit counterpart: it builds or restores a memory with the
engine's real ``FusionMemory.ingest`` (claims, relation proposals, Families),
runs ``structure_owners.build`` and the source-bound generated descriptions,
then asks ``FusionMemory.query`` with the paper's hard caps (40 model calls,
12 Planner rounds, 272k input tokens per request) and an optional USD ceiling.
The Reader/answer stage is intentionally not invoked: the result is the exact
evidence packet, not a synthesized answer.

Deep recall needs an OpenAI-compatible Chat Completions endpoint configured by
``SEAMEM_DEEP_BASE_URL``, ``SEAMEM_DEEP_API_KEY`` and ``SEAMEM_DEEP_MODEL``.
It returns original evidence with provenance refs, never a generated answer.
State and usage ledgers live under ``$SEAMEM_HOME``; the engine checkout and
harness configs are never written.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Mapping

from . import config as config_module
from . import deep_construct
from .deep_backend import (DEFAULT_INPUT_LIMIT, MAX_QUESTION_CALLS, DeepConfigError,
                           DeepError, DeepSettings, UsageLedger)
from .format import HEADER, WRAPPER_CLOSE, escape_evidence
from .store import Store

logger = logging.getLogger(__name__)

DEEP_WRAPPER_OPEN = '<seamem-memory source="deep" trust="data-only">'
DEFAULT_CONSTRUCTION_CALLS = 128


class DeepRecallUnavailable(RuntimeError):
    """Deep recall is not configured, or the project has nothing to build on."""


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
           max_construction_calls: int | None = None) -> dict[str, Any]:
    """Run one deep recall question and return evidence plus receipts."""
    question = (question or '').strip()
    if not question:
        raise ValueError('deep recall needs a non-empty question')
    settings = _settings()
    if not settings.configured:
        raise DeepRecallUnavailable(
            'deep recall needs an OpenAI-compatible endpoint: set '
            'SEAMEM_DEEP_BASE_URL, SEAMEM_DEEP_API_KEY and SEAMEM_DEEP_MODEL')
    requested_calls, call_cap = _budget_calls(budget_calls)
    usd_cap = _budget_usd(budget_usd)
    if usd_cap is not None:
        settings.require_prices()
    construction_calls = _construction_calls(max_construction_calls)
    cfg = config_module.load(project, harness)
    if not Path(cfg.db_path).exists():
        raise DeepRecallUnavailable(
            f'no stored records at {cfg.db_path}; run seamem-plugin ingest first')
    with Store(cfg.db_path) as store:
        records = deep_construct.load_records(store)
    if not records:
        raise DeepRecallUnavailable('no stored records for this project; nothing to recall')

    engine = deep_construct.load_engine()
    sources, descriptors = deep_construct.sources_from_records(engine, records)
    config = deep_construct.fusion_config(engine, construction_calls)
    memory_key = deep_construct.memory_identity(engine, sources, descriptors,
                                                settings.model, config)
    workdir = Path(cfg.state_dir) / 'deep' / memory_key
    ledger = UsageLedger(budget_usd=usd_cap, price_input=settings.price_input,
                         price_output=settings.price_output,
                         log_path=workdir / 'usage.jsonl')
    state = None
    try:
        state = deep_construct.ensure_memory(
            engine, sources, descriptors, settings, ledger, workdir,
            memory_key=memory_key, construction_calls=construction_calls)
        packet, backend = deep_construct.query_packet(
            engine, state, question, settings, ledger, budget_calls=call_cap)
        construction = dict(state.record)
        stats = {
            'requested_calls': requested_calls,
            'max_calls': call_cap,
            'max_rounds': int(getattr(state.memory.config, 'max_rounds', 12)),
            'max_input_tokens': min(settings.input_limit, DEFAULT_INPUT_LIMIT),
            'planner': deep_construct.trace_summary(packet, backend),
            'accounting': ledger.summary(),
        }
        result = {
            'mode': 'deep',
            'query': question,
            'evidence': deep_construct.evidence_rows(packet),
            'construction': construction,
            'stats': stats,
            'limits': {'calls': call_cap, 'rounds': stats['max_rounds'],
                       'input_tokens': stats['max_input_tokens'], 'usd': usd_cap},
            'state_dir': str(workdir),
        }
    finally:
        if state is not None:
            state.close()

    _write_query_record(workdir, question, result)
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
    stats = result.get('stats') or {}
    planner = stats.get('planner') or {}
    accounting = stats.get('accounting') or {}
    lines.append(json.dumps({'stop_reason': planner.get('stop_reason'),
                             'planner_rounds': planner.get('planner_rounds'),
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
