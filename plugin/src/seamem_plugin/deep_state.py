"""Persistent deep-memory state: records, sources, restore and receipts.

The plugin writes only under ``$SEAMEM_HOME``.  The upstream ``transport.within``
helper rejects absolute paths outside the engine bundle, so this package keeps
its own snapshot/restore/structure artifacts beside the project's other SeaMem
state instead of editing the engine checkout.
"""
from __future__ import annotations

import bisect
from dataclasses import asdict, fields as dataclass_fields, is_dataclass, replace
import hashlib
import json
import logging
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from . import engine_bridge
from .config import write_atomic
from .deep_backend import DeepConfigError, DeepError
from .model import Record

logger = logging.getLogger(__name__)

PAPER_MAX_ROUNDS = 12
SPAN_LIMIT = 64000
FUSION_CONFIG_ENV = 'SEAMEM_DEEP_FUSION_CONFIG'


class NoCallBackend:
    """A construction backend used only while restoring a persisted snapshot."""

    def invoke(self, operation: str, semantic: Mapping[str, Any]) -> Mapping[str, Any]:
        raise DeepError('restored memory has no construction backend attached')


class MemoryState:
    """A built or restored memory plus the kernels that must be closed."""

    def __init__(self, *, engine: Any, kernels: Any, memory: Any, workdir: Path,
                 record: dict[str, Any], sources: tuple[Any, ...],
                 descriptors: Sequence[Mapping[str, Any]], descriptions: Mapping[str, Any],
                 built: bool) -> None:
        self.engine = engine
        self.kernels = kernels
        self.memory = memory
        self.workdir = workdir
        self.record = record
        self.sources = sources
        self.descriptors = descriptors
        self.descriptions = descriptions
        self.built = built

    def close(self) -> None:
        try:
            self.kernels.close()
        except (AttributeError, RuntimeError) as error:  # already closed
            logger.debug('kernel close failed: %s', error)


def load_records(store: Any) -> list[Record]:
    """Every stored record for the project, grouped in transcript order."""
    rows = store.db.execute(
        'SELECT s.harness, s.session_id, r.entry_id, r.seq, r.kind, r.speaker, r.ts, '
        'r.cwd, r.text, r.files, r.redacted FROM records r '
        'JOIN sessions s ON s.id = r.session_key '
        'ORDER BY s.harness, s.session_id, r.seq, r.id').fetchall()
    records: list[Record] = []
    for row in rows:
        records.append(Record(
            harness=row['harness'], session_id=row['session_id'], entry_id=row['entry_id'],
            seq=int(row['seq']), kind=row['kind'], speaker=row['speaker'], ts=row['ts'],
            cwd=row['cwd'], text=row['text'],
            files=tuple(filter(None, row['files'].split('\n'))), redacted=bool(row['redacted'])))
    return records


def sources_from_records(engine: Any, records: Sequence[Record]) -> tuple[
        tuple[Any, ...], list[dict[str, Any]]]:
    """One source per session, joined exactly like the fast path's shard text."""
    grouped: dict[tuple[str, str], list[Record]] = {}
    for record in records:
        grouped.setdefault((record.harness, record.session_id), []).append(record)
    contracts = engine.modules('contracts')
    sources, descriptors = [], []
    for sequence, ((harness, session_id), rows) in enumerate(sorted(grouped.items())):
        rows = sorted(rows, key=lambda row: (row.seq, row.entry_id))
        raw_text, record_map = engine_bridge._join_blocks(rows)
        metadata: dict[str, Any] = {'session_id': session_id}
        time_range = engine_bridge._time_range(rows)
        if time_range:
            metadata['time'] = time_range
        source = contracts.SourceEvidence(
            source_id=f'{harness}:{session_id}', source_version=1, raw_text=raw_text,
            sequence=sequence, declared_metadata=contracts.source_metadata_from_dict(metadata))
        sources.append(source)
        descriptors.append({'source_key': list(source.key), 'record_map': record_map,
                            'records': len(rows), 'length': len(raw_text)})
    if not sources:
        raise DeepError('no stored records to construct a deep memory from')
    return tuple(sources), descriptors


def fusion_config(engine: Any, construction_calls: int) -> Any:
    """Build ``FusionConfig`` with the paper's 12-round and ingest-call caps."""
    raw = os.environ.get(FUSION_CONFIG_ENV)
    values: dict[str, Any] = {}
    if raw:
        try:
            value = json.loads(raw)
        except ValueError as error:
            raise DeepConfigError(f'{FUSION_CONFIG_ENV} is not valid JSON: {error}') from error
        if not isinstance(value, dict):
            raise DeepConfigError(f'{FUSION_CONFIG_ENV} must be a JSON object')
        values.update(value)
    if is_dataclass(engine.runtime.FusionConfig):
        known = {row.name for row in dataclass_fields(engine.runtime.FusionConfig)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise DeepConfigError(f'{FUSION_CONFIG_ENV} has unknown FusionConfig keys: {unknown}')
    ingest = int(values.get('max_ingest_calls', construction_calls))
    if ingest <= 0:
        raise DeepConfigError('max_ingest_calls must be positive')
    values['max_ingest_calls'] = min(ingest, construction_calls)
    rounds = int(values.get('max_rounds', PAPER_MAX_ROUNDS))
    if rounds <= 0:
        raise DeepConfigError('max_rounds must be positive')
    values['max_rounds'] = min(rounds, PAPER_MAX_ROUNDS)
    return engine.runtime.FusionConfig(**values)


def memory_identity(engine: Any, sources: Sequence[Any],
                    descriptors: Sequence[Mapping[str, Any]], model: str,
                    config: Any) -> str:
    """Stable key for one source set, model, config and engine version."""
    payload = {
        'sources': [{'source_id': source.source_id, 'source_version': source.source_version,
                     'text_sha256': source.text_sha256, 'sequence': source.sequence,
                     'declared_metadata': asdict(source.declared_metadata),
                     'record_map': descriptor['record_map']}
                    for source, descriptor in zip(sources, descriptors)],
        'model': model,
        'config': asdict(config) if is_dataclass(config) else dict(config),
        'engine_manifest_sha256': _manifest_hash(engine),
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()[:16]


def source_spans(sources: Sequence[Any],
                 descriptors: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Contiguous <=64k spans covering every source, aligned to record ends when possible."""
    spans: list[dict[str, Any]] = []
    for source, descriptor in zip(sources, descriptors):
        bounds = sorted({int(row['end']) for row in descriptor['record_map']}
                        | {len(source.raw_text)})
        bounds = [value for value in bounds if 0 < value <= len(source.raw_text)]
        start = 0
        while start < len(source.raw_text):
            position = bisect.bisect_right(bounds, start + SPAN_LIMIT)
            end = bounds[position - 1] if position and bounds[position - 1] > start else None
            if end is None:
                end = min(start + SPAN_LIMIT, len(source.raw_text))
            spans.append({'source_key': list(source.key), 'start': start, 'end': end})
            start = end
    return spans


def description_spans(artifact: Mapping[str, Any], snapshot: Any,
                      fallback: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Prefer the structure layer's unit-aligned position edges for window packing.

    The upstream runner shares one prepared source-span list between structure and
    descriptions.  When the structure layer created ``position`` nodes, those
    edges are the equivalent here: packing them yields window segments that match
    positional reads exactly.  Sources without position nodes keep the
    record-aligned fallback spans.
    """
    units = {row['unit_id']: row for row in artifact.get('units', ())}
    positions: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for node in artifact.get('nodes', {}).values():
        if node.get('kind') != 'position' or not node.get('unit_ids'):
            continue
        first = units.get(node['unit_ids'][0])
        if first is None:
            continue
        key = (first['ref']['source_id'], int(first['ref']['source_version']))
        positions.setdefault(key, []).append(
            (int(node['metadata']['start']), int(node['metadata']['end'])))
    fallback_by_key: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for row in fallback:
        fallback_by_key.setdefault(tuple(row['source_key']), []).append(row)
    spans: list[dict[str, Any]] = []
    for source in snapshot.sources:
        edges = sorted(positions.get(source.key, ()))
        contiguous = (bool(edges) and edges[0][0] == 0
                      and edges[-1][1] == len(source.raw_text)
                      and all(left[1] == right[0] for left, right in zip(edges, edges[1:])))
        if contiguous:
            spans.extend({'source_key': list(source.key), 'start': start, 'end': end}
                         for start, end in edges)
        else:
            spans.extend(dict(row) for row in fallback_by_key.get(source.key, ()))
    return spans


def restore_memory(engine: Any, kernels: Any, config: Any, snapshot_path: Path,
                   restore_path: Path) -> tuple[Any, dict[str, Any]]:
    """Rebuild query state from a persisted snapshot, like ``GepaMemory``."""
    contracts = engine.modules('contracts')
    runtime = engine.runtime
    raw = load_json(snapshot_path)
    receipt = load_json(restore_path)
    if not isinstance(raw, dict) or not isinstance(receipt, dict):
        raise ValueError('snapshot/restore artifacts must be JSON objects')
    sources = tuple(contracts.SourceEvidence(
        **{**row, 'declared_metadata': contracts.source_metadata_from_dict(
            row.get('declared_metadata', {}))}) for row in raw['sources'])
    claims = tuple(contracts.Claim(
        **{**row, 'ref': contracts.EvidenceRef(**row['ref']),
           **{key: contracts.TextSpan(**row[key]) for key in ('subject', 'relation', 'value')}})
        for row in raw['claims'])
    proposals = tuple(contracts.RelationProposal(
        **{**row, 'evidence_refs': tuple(contracts.EvidenceRef(**ref)
                                         for ref in row['evidence_refs'])})
        for row in raw['relation_proposals'])
    snapshot = contracts.Snapshot(sources, claims, proposals,
                                  tuple(tuple(key) for key in raw['complete_source_keys']))
    if receipt.get('snapshot_hash') and snapshot.snapshot_hash != receipt['snapshot_hash']:
        raise ValueError('restored snapshot hash differs from its receipt')
    saved_config = receipt.get('config') or {}
    known = {row.name for row in dataclass_fields(runtime.FusionConfig)}
    config = runtime.FusionConfig(**{**asdict(config),
                                     **{key: value for key, value in saved_config.items()
                                        if key in known}})
    memory = runtime.FusionMemory(
        kernels, engine.accounting_bridge(engine.backend_bridge(NoCallBackend()),
                                         engine.modules), config)
    memory.snapshot = snapshot
    memory.indexes = {source.key: memory.owner.build_source(source) for source in sources}
    _align_owners(memory, claims)
    memory.families = engine.modules('family').FamilyCatalog.build(
        snapshot, enabled=memory.config.family)
    memory.claim_graph = (engine.modules('claim_graph').build_claim_graph_view(snapshot)
                          if snapshot.claims else None)
    memory.state_selector = (runtime.StateSelectionResolver(memory.claim_graph)
                             if memory.claim_graph is not None else None)
    memory.owner_space = {}
    memory.ingest_receipt = dict(receipt.get('ingest') or {})
    return memory, memory.ingest_receipt


def load_structure(engine: Any, path: Path, snapshot: Any) -> dict[str, Any]:
    """Load and validate a persisted structure artifact."""
    artifact = load_json(path)
    if not isinstance(artifact, dict):
        raise ValueError('structure artifact is not a JSON object')
    engine.structure_owners.validate(artifact, snapshot.snapshot_hash)
    return artifact


def record(memory: Any, descriptors: Sequence[Mapping[str, Any]], memory_key: str,
           workdir: Path, mode: str, receipt: Mapping[str, Any],
           artifact: Mapping[str, Any], descriptions: Mapping[str, Any]) -> dict[str, Any]:
    """A JSON-safe construction receipt for the CLI/MCP payload."""
    snapshot = memory.snapshot
    return {
        'mode': mode, 'memory_key': memory_key, 'work_dir': str(workdir),
        'sources': len(snapshot.sources),
        'records': sum(int(row.get('records', 0)) for row in descriptors),
        'claims': len(snapshot.claims),
        'relation_proposals': len(snapshot.relation_proposals),
        'complete_sources': len(snapshot.complete_source_keys),
        'owner_units': sum(len(index.units) for index in memory.indexes.values()),
        'family_edges': len(getattr(memory.families, 'edges', ())),
        'structure_nodes': len(artifact.get('nodes', {})),
        'structure_units': len(artifact.get('units', ())),
        'descriptions': description_summary(descriptions),
        'ingest': dict(receipt),
        'snapshot_hash': snapshot.snapshot_hash,
    }


def description_summary(descriptions: Mapping[str, Any]) -> dict[str, Any]:
    return {key: descriptions.get(key) for key in
            ('status', 'window_count', 'gists', 'root', 'field_views', 'position_views',
             'unmatched_position_handles', 'calls', 'errors', 'reason')
            if key in descriptions}


def ingest_summary(receipt: Mapping[str, Any]) -> dict[str, Any]:
    keys = ('calls', 'construction_status', 'answer_eligible', 'delivery_complete',
            'sources', 'claims', 'complete_sources', 'family_edges', 'family_truncated',
            'owner_units', 'claims_with_owner', 'relation_observation')
    result = {key: receipt.get(key) for key in keys if key in receipt}
    rejected = receipt.get('rejected_or_unobserved')
    if isinstance(rejected, list):
        result['rejected_or_unobserved_count'] = len(rejected)
    coverage = receipt.get('source_coverage')
    if isinstance(coverage, Mapping):
        result['source_coverage'] = {key: coverage.get(key) for key in
                                     ('answer_eligible', 'observed_characters',
                                      'source_characters') if key in coverage}
    return result


def _align_owners(memory: Any, claims: Sequence[Any]) -> None:
    """Keep persisted Owner ids authoritative when a later numeric build drifts."""
    mismatches = 0
    for claim in claims:
        index = memory.indexes[claim.ref.source_key]
        if index.owner_for_ref(claim.ref) == claim.owner_id:
            continue
        mismatches += 1
        owner_by_unit = dict(index.owner_by_unit)
        for unit_id, ref in index.ref_by_unit.items():
            if ref.start <= claim.ref.start and claim.ref.end <= ref.end:
                owner_by_unit[unit_id] = claim.owner_id
                break
        memory.indexes[claim.ref.source_key] = replace(
            index, owner_by_unit=MappingProxyType(owner_by_unit))
    if mismatches:
        logger.info('deep restore aligned %d persisted Owner binding(s)', mismatches)


def _manifest_hash(engine: Any) -> str:
    path = Path(engine.root) / 'vendor' / 'query_stage_manifest.json'
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
        return str(raw['reference']['manifest_sha256'])
    except (OSError, ValueError, KeyError, TypeError):
        return ''


def load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None


def save_json(path: Path, value: Any) -> None:
    write_atomic(path, json.dumps(value, ensure_ascii=False, sort_keys=True,
                                  allow_nan=False) + '\n')
