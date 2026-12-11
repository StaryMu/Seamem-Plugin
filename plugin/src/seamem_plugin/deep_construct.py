"""Real construction, restore and Planner execution for opt-in deep recall.

``ensure_memory`` joins the project's stored records into one ``SourceEvidence``
per session and runs the engine's real ``FusionMemory.ingest`` (observation
claims, relation proposals and Families), ``structure_owners.build`` and the
source-bound generated descriptions.  The snapshot and structure are persisted
under ``$SEAMEM_HOME`` and restored on later questions without another
construction call.  ``query_packet`` then runs ``FusionMemory.query`` with a
fresh backend capped at 40 calls and 12 Planner rounds.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import engine_bridge
from .deep_backend import ChatBackend, DeepSettings, UsageLedger
from .deep_state import (MemoryState, PAPER_MAX_ROUNDS, description_spans,
                         fusion_config, ingest_summary, load_json, load_records,
                         load_structure, memory_identity, record as state_record,
                         restore_memory, save_json, source_spans, sources_from_records)

logger = logging.getLogger(__name__)

DEFAULT_MAX_INGEST_CALLS = 128

__all__ = ['DEFAULT_MAX_INGEST_CALLS', 'MemoryState', 'ensure_memory', 'evidence_rows',
           'fusion_config', 'load_engine', 'load_records', 'make_wire', 'memory_identity',
           'query_packet', 'source_spans', 'sources_from_records', 'trace_summary']


def load_engine() -> Any:
    """Load the engine tree (heavy imports happen here, never at module import)."""
    return engine_bridge._load_engine()


def ensure_memory(engine: Any, sources: Sequence[Any], descriptors: Sequence[Mapping[str, Any]],
                  settings: DeepSettings, ledger: UsageLedger, workdir: Path, *,
                  memory_key: str, construction_calls: int = DEFAULT_MAX_INGEST_CALLS,
                  force: bool = False) -> MemoryState:
    """Restore a persisted memory or construct it with the real engine pipeline."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    config = fusion_config(engine, construction_calls)
    kernels = engine_bridge._make_kernels(engine.kernels)
    try:
        if not force and (workdir / 'snapshot.json').is_file() and (workdir / 'restore.json').is_file():
            try:
                memory, receipt = restore_memory(engine, kernels, config,
                                                 workdir / 'snapshot.json', workdir / 'restore.json')
                artifact = load_structure(engine, workdir / 'structure.json', memory.snapshot)
                descriptions = load_json(workdir / 'descriptions.json') or {'status': 'missing'}
                record = state_record(memory, descriptors, memory_key, workdir, 'restored',
                                      receipt, artifact, descriptions)
                return MemoryState(engine=engine, kernels=kernels, memory=memory, workdir=workdir,
                                   record=record, sources=sources, descriptors=descriptors,
                                   descriptions=descriptions, built=False)
            except (OSError, ValueError, KeyError, TypeError, AssertionError) as error:
                logger.warning('deep memory restore failed (%s); rebuilding', error)

        backend = ChatBackend(settings, ledger, wire=make_wire(engine),
                              max_calls=construction_calls)
        memory = engine.runtime.FusionMemory(
            kernels, engine.accounting_bridge(engine.backend_bridge(backend), engine.modules),
            config)
        memory.ingest(tuple(sources))
        snapshot = memory.snapshot
        save_json(workdir / 'snapshot.json', asdict(snapshot))
        fallback_spans = _active_spans(snapshot, sources, descriptors)
        # Let the structure layer cut sections at frozen-unit edges, then reuse
        # those edges for description windows (the runner shares one span list).
        artifact = engine.structure_owners.build(
            snapshot, kernels, engine.modules('owner'))
        save_json(workdir / 'structure.json', artifact)
        spans = description_spans(artifact, snapshot, fallback_spans)
        receipt = {'snapshot_hash': snapshot.snapshot_hash, 'config': asdict(config),
                   'sources': [dict(row) for row in descriptors], 'spans': spans,
                   'ingest': ingest_summary(memory.ingest_receipt),
                   'engine_manifest_sha256': _manifest_hash(engine), 'model': settings.model}
        save_json(workdir / 'restore.json', receipt)
        from . import deep_descriptions

        descriptions = deep_descriptions.build(
            engine, memory, artifact, spans, backend, model=settings.model,
            snapshot_hash=snapshot.snapshot_hash)
        save_json(workdir / 'descriptions.json', descriptions)
        record = state_record(memory, descriptors, memory_key, workdir, 'built',
                              ingest_summary(memory.ingest_receipt), artifact, descriptions)
        return MemoryState(engine=engine, kernels=kernels, memory=memory, workdir=workdir,
                           record=record, sources=sources, descriptors=descriptors,
                           descriptions=descriptions, built=True)
    except BaseException:
        try:
            kernels.close()
        finally:
            raise


def query_packet(engine: Any, state: MemoryState, question: str, settings: DeepSettings,
                 ledger: UsageLedger, *, budget_calls: int) -> tuple[Any, ChatBackend]:
    """Run ``FusionMemory.query`` with a fresh capped backend."""
    if not question.strip():
        raise ValueError('deep recall needs a non-empty question')
    rounds = min(getattr(state.memory.config, 'max_rounds', PAPER_MAX_ROUNDS), PAPER_MAX_ROUNDS)
    state.memory.config = replace(state.memory.config, max_rounds=rounds)
    semantic = engine.modules('semantic')

    def interrupt(message: str) -> BaseException:
        # The vendored stage treats this as a recoverable search boundary:
        # the Planner stops and all admitted evidence is returned.
        return semantic.SearchBudgetExhausted(message)

    backend = ChatBackend(settings, ledger, wire=make_wire(engine), max_calls=budget_calls,
                          interrupt=interrupt)
    state.memory.backend = engine.accounting_bridge(
        engine.backend_bridge(backend), engine.modules)
    packet = state.memory.query(question)
    return packet, backend


def make_wire(engine: Any) -> Any:
    """Return the upstream capped wire builder bound to this engine tree."""
    from fusion.request_views import compact_evidence_views, host_policy_wire_view
    from fusion.wire_reference_view import compact_request
    import json
    import tiktoken

    scope: dict[str, Any] = {
        'json': json, 'compact_evidence_views': compact_evidence_views,
        'host_policy_wire_view': host_policy_wire_view,
        'FINAL_INSTRUCTION': ('Return only the required answer text, without an outer '
                              'answer JSON envelope. Follow the question output requirements.')}
    _functions(engine, 'wire_base.py.txt', ('wire',), scope)
    original = scope['wire']
    scope = {'json': json, 'tiktoken': tiktoken, 'compact_request': compact_request,
             'ORIGINAL_WIRE': original}
    _functions(engine, 'wire_capped.py.txt', ('wire',), scope)
    return scope['wire']


def evidence_rows(packet: Any) -> list[dict[str, Any]]:
    """``QueryPacket.evidence`` as exact original text plus provenance refs."""
    rows: list[dict[str, Any]] = []
    for item in packet.evidence:
        ref = item.ref
        metadata = getattr(item, 'declared_metadata', None)
        rows.append({
            'text': item.text,
            'ref': {'source_id': ref.source_id, 'source_version': ref.source_version,
                    'source_sha256': ref.source_sha256, 'start': ref.start, 'end': ref.end,
                    'span_sha256': ref.span_sha256},
            'claim_ids': list(getattr(item, 'claim_ids', ())),
            'owner_id': getattr(item, 'owner_id', None),
            'declared_metadata': ({'session_id': metadata.session_id,
                                   'speaker': metadata.speaker, 'time': metadata.time}
                                  if metadata is not None else {}),
        })
    return rows


def trace_summary(packet: Any, backend: ChatBackend) -> dict[str, Any]:
    """Compact planner diagnostics without prompt or evidence bodies."""
    rounds = sorted({row.get('round') for row in packet.trace
                     if isinstance(row.get('round'), int)})
    tools = Counter(str(row.get('tool')) for row in packet.trace if row.get('tool'))
    steps = [{key: row.get(key) for key in ('round', 'tool', 'reason', 'obligation_id',
                                             'failure_stage', 'no_progress_count')
              if row.get(key) is not None}
             for row in packet.trace if isinstance(row, Mapping)]
    return {
        'stop_reason': packet.stop_reason,
        'open_needs': list(packet.open_needs),
        'terminal_state': getattr(packet, 'terminal_state', ''),
        'planner_claimed_sufficient': bool(packet.planner_claimed_sufficient),
        'planner_rounds': len(rounds),
        'tools': dict(sorted(tools.items())),
        'planner_calls': backend.calls,
        'planner_stages': list(backend.stages),
        'steps': steps,
        'support_summary': dict(getattr(packet, 'support_summary', {}) or {}),
    }


def _active_spans(snapshot: Any, sources: Sequence[Any],
                  descriptors: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Spans for sources the engine actually kept after a partial ingest."""
    by_key = {source.key: descriptor for source, descriptor in zip(sources, descriptors)}
    kept_sources, kept_descriptors = [], []
    for source in snapshot.sources:
        descriptor = by_key.get(source.key)
        if descriptor is not None:
            kept_sources.append(source)
            kept_descriptors.append(descriptor)
    return source_spans(kept_sources, kept_descriptors)


def _functions(engine: Any, relative: str, names: Sequence[str],
               namespace: dict[str, Any]) -> dict[str, Any]:
    from .deep_descriptions import _functions as helper
    return helper(engine, relative, names, namespace)


def _manifest_hash(engine: Any) -> str:
    path = Path(engine.root) / 'vendor' / 'query_stage_manifest.json'
    try:
        import json

        raw = json.loads(path.read_text(encoding='utf-8'))
        return str(raw['reference']['manifest_sha256'])
    except (OSError, ValueError, KeyError, TypeError):
        return ''
