"""Paper-faithful SeaMem query path for the plugin.

The plugin's fast path (``recall.py``/BM25) is unchanged and is *not* paper
execution.  This module is the deep path: it runs the paper entry points from
the repository root (``seamem.py``, ``runner.py``, ``transport.py`` and
``prepare_mab.py``) over the plugin's stored sessions.

Construction follows ``runner.build``: one ``SourceEvidence`` per stored
session, the paper ``FusionConfig`` (``ingest_chunk_chars=64000``), the paper
``ingest_memory`` observe/relate pipeline, ``structure_owners.build`` with the
paper's unit-aligned ``source_spans``, and ``runner.descriptions``.

Queries follow ``runner.query``: ``MemoryCache.restore`` (frozen snapshot,
baseline/full profile), ``seamem.attach`` (survey, retrieval view, groups and
catalog delivery), ``adapter.query`` and the paper Reader ``adapter.answer``.
Neither Planner nor Reader is reimplemented here.
"""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
from types import ModuleType
from typing import Any, Callable, Mapping, Sequence

from .config import write_atomic
from .deep_backend import (ChatBackend, DeepConfigError, DeepError, DeepSettings,
                           UsageLedger)
from .model import Record

logger = logging.getLogger(__name__)

PAPER_ROOT_ENV = 'SEAMEM_PAPER_ROOT'
PAPER_CONFIG_ENV = 'SEAMEM_PAPER_CONFIG'
FUSION_CONFIG_ENV = 'SEAMEM_DEEP_FUSION_CONFIG'
DEFAULT_PAPER_CONFIG = 'gpt-5.4-mini.json'
PAPER_CHUNK_CHARS = 64_000
_REQUIRED = ('seamem.py', 'runner.py', 'transport.py', 'prepare_mab.py',
             'configs/' + DEFAULT_PAPER_CONFIG)
_EMPTY_METADATA = dict(speaker=None, session_id=None, time=None,
                       sessions=[], turns=[], anchors=[])

_PAPER: 'PaperModules | None' = None
_CODE_VERSION: dict[str, str] = {}


class PaperRuntimeUnavailable(DeepError):
    """The paper entry points are missing or cannot be imported."""


class PaperConstructionError(DeepError):
    """The paper construction path refused to produce a queryable memory."""


@dataclass(frozen=True)
class PaperModules:
    """The imported paper entry modules and their repository root."""

    root: Path
    seamem: ModuleType
    runner: ModuleType
    transport: ModuleType
    prepare_mab: ModuleType


@dataclass(frozen=True)
class PaperMemory:
    """Persisted paper construction artifacts for one project's sessions."""

    modules: PaperModules
    workdir: Path
    context: Mapping[str, str]
    descriptor_path: Path
    profile: Mapping[str, Any]
    fusion_config: Mapping[str, Any]
    record: Mapping[str, Any]
    restored: bool


@dataclass(frozen=True)
class PaperQuery:
    """One paper query: restored memory, Planner packet and Reader answer."""

    packet: Any
    answer: Mapping[str, Any]
    backend: ChatBackend
    chain: Mapping[str, Any]
    pipeline: tuple[str, ...]


SCHEMA_RETRIES_ENV = 'SEAMEM_DEEP_SCHEMA_RETRIES'
DEFAULT_SCHEMA_RETRIES = 2
MAX_SCHEMA_RETRIES = 5
_SPINE_KEYS = frozenset({'gist', 'entities'})
_UNSAFE_NAME = re.compile(r'[^A-Za-z0-9._-]+')
_SCHEMA_CORRECTION = (
    'Your previous reply was rejected: {reason}. Reply with exactly one JSON object '
    'and nothing else: no prose, no markdown fences, no explanation. The object must '
    'have exactly the two keys "gist" (a nonempty string of at most 200 words) and '
    '"entities" (a list of nonempty strings). Do not add any other keys.')


def _schema_retries() -> int:
    """Bounded schema retries from ``SEAMEM_DEEP_SCHEMA_RETRIES`` (default 2, range 0-5)."""
    raw = (os.environ.get(SCHEMA_RETRIES_ENV) or '').strip()
    if not raw:
        return DEFAULT_SCHEMA_RETRIES
    try:
        value = int(raw)
    except ValueError as error:
        raise DeepConfigError(f'{SCHEMA_RETRIES_ENV} must be an integer, got {raw!r}') from error
    return max(0, min(MAX_SCHEMA_RETRIES, value))


_FENCE_OPEN = re.compile(r'^```[ \t]*(?:json(?!\w))?[ \t]*(?:\r?\n)?', re.IGNORECASE)


def _strip_fences(text: str) -> str:
    """Drop multi-line or single-line ``` / ```json fences and surrounding whitespace."""
    cleaned = (text or '').strip()
    if cleaned.startswith('```'):
        cleaned = _FENCE_OPEN.sub('', cleaned, count=1).strip()
    if cleaned.endswith('```'):
        cleaned = cleaned[:-3].strip()
    return cleaned


def _canonical_json(text: str) -> str | None:
    """Canonical JSON text when the reply is a JSON object, else ``None``."""
    cleaned = _strip_fences(text)
    try:
        value = json.loads(cleaned)
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except ValueError:
        return None


def _spine_problem(text: str) -> tuple[str | None, str | None]:
    """Return ``(canonical text, reason)``; exactly one of the two is ``None``."""
    cleaned = _strip_fences(text)
    try:
        value = json.loads(cleaned)
    except ValueError:
        return None, 'response is not a JSON object'
    if not isinstance(value, dict):
        return None, 'response is not a JSON object'
    keys = set(value)
    if keys != _SPINE_KEYS:
        missing = sorted(_SPINE_KEYS - keys)
        extra = sorted(keys - _SPINE_KEYS)
        detail = '; '.join(part for part in (
            'missing ' + ', '.join(missing) if missing else '',
            'extra ' + ', '.join(extra) if extra else '') if part)
        return None, f'keys must be exactly gist and entities ({detail})'
    gist, entities = value['gist'], value['entities']
    if not isinstance(gist, str) or not gist.strip():
        return None, 'gist must be a nonempty string'
    if len(gist.split()) > 200:
        return None, 'gist must be at most 200 words'
    if not isinstance(entities, list) or not all(
            isinstance(item, str) and item.strip() for item in entities):
        return None, 'entities must be a list of nonempty strings'
    return json.dumps(value, ensure_ascii=False, allow_nan=False), None


def _is_spine_stage(logical: str) -> bool:
    """``descriptions/<context>/<window>`` only; merge and field keep their own binder."""
    parts = logical.split('/')
    return len(parts) == 3 and parts[0] == 'descriptions' and all(parts[1:])


def _stage_name(logical: str) -> str:
    return str(logical.rsplit('/', 1)[-1])


def _invalid_name(logical: str) -> str:
    name = _UNSAFE_NAME.sub('_', logical).strip('._-')
    return (name or 'response')[:120]


class PaperCalls:
    """``runner.descriptions`` transport: raw assistant text through ChatBackend."""

    def __init__(self, root: Path, backend: ChatBackend) -> None:
        self.root = Path(root)
        self.backend = backend
        self.calls = 0
        self.logical: list[str] = []
        self.schema_retries = 0

    def call(self, logical: str, request: Mapping[str, Any],
             profile: Mapping[str, Any]) -> str:
        del profile  # the request is already projected by transport.configured_request
        if not _is_spine_stage(logical):
            self.calls += 1
            self.logical.append(logical)
            text = self.backend.dispatch_raw(logical, dict(request), stage=_stage_name(logical))
            return _canonical_json(text) or _strip_fences(text)
        retries = _schema_retries()
        working = copy.deepcopy(dict(request))
        reason = ''
        for attempt in range(retries + 1):
            if attempt:
                self.schema_retries += 1
                logger.warning('spine schema retry %d at %s: %s', attempt, logical, reason)
                _append_schema_correction(working, reason)
            self.calls += 1
            self.logical.append(logical)
            text = self.backend.dispatch_raw(logical, working, stage=_stage_name(logical))
            canonical, reason = _spine_problem(text)
            if canonical is not None:
                return canonical
        saved = self._save_invalid(logical, text, reason)
        raise PaperConstructionError(
            f'spine response rejected at {logical}: {reason}; raw response saved to {saved}')

    def _save_invalid(self, logical: str, raw: str, reason: str) -> Path:
        path = self.root.parent / 'invalid' / (_invalid_name(logical) + '.json')
        _write_json(path, dict(stage=logical, reason=reason, raw_response=raw))
        return path


def _append_schema_correction(request: dict[str, Any], reason: str) -> None:
    messages = request.get('messages')
    if not isinstance(messages, list):
        raise DeepConfigError('request shape lost its messages; refusing to retry')
    messages.append({'role': 'user', 'content': _SCHEMA_CORRECTION.format(reason=reason)})


def plugin_root() -> Path:
    return Path(__file__).resolve().parents[2]


def paper_root() -> Path:
    override = os.environ.get(PAPER_ROOT_ENV)
    if override:
        return Path(override).expanduser().resolve()
    return plugin_root().parent


def load(force: bool = False) -> PaperModules:
    """Import the paper entry points from the repository containing ``engine/``."""
    global _PAPER
    root = paper_root()
    if _PAPER is not None and _PAPER.root == root and not force:
        return _PAPER
    missing = [name for name in _REQUIRED if not (root / name).is_file()]
    if missing:
        raise PaperRuntimeUnavailable(
            f'paper entry points not found under {root}: missing {", ".join(missing)}; '
            f'set {PAPER_ROOT_ENV} to the SeaMem checkout that contains seamem.py and engine/')
    cache = _tokenizer_cache()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        import prepare_mab  # noqa: F401  (paper configuration values)
        import runner  # noqa: F401
        import seamem  # noqa: F401  (sets engine paths and the wire functions)
        import transport  # noqa: F401
    except Exception as error:  # pragma: no cover - environment-dependent
        raise PaperRuntimeUnavailable(
            f'paper entry points failed to import: {error}; '
            'run `seamem-plugin bootstrap --paper` to install the optional paper extras') from error
    if Path(seamem.__file__).resolve().parent != root:
        raise PaperRuntimeUnavailable(
            f'imported seamem from {seamem.__file__}, not from {root}; '
            'another checkout is already on sys.path')
    # seamem.py resets TIKTOKEN_CACHE_DIR to <root>/token-cache; keep the
    # plugin-seeded cache that engine_bridge verified.
    os.environ['TIKTOKEN_CACHE_DIR'] = str(cache)
    _PAPER = PaperModules(root, seamem, runner, transport, prepare_mab)
    return _PAPER


def _tokenizer_cache() -> Path:
    from . import engine_bridge

    try:
        engine = engine_bridge._resolve_engine(plugin_root())
        return engine_bridge._require_cache(plugin_root(), engine)
    except Exception as error:
        raise PaperRuntimeUnavailable(f'paper runtime needs a seeded tiktoken cache: {error}') from error


def _code_version(modules: PaperModules) -> str:
    key = str(modules.root)
    if key not in _CODE_VERSION:
        _CODE_VERSION[key] = modules.seamem.code_version()
    return _CODE_VERSION[key]


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _write_json(path: Path, value: Any) -> None:
    write_atomic(Path(path), json.dumps(value, ensure_ascii=False, sort_keys=True,
                                        allow_nan=False) + '\n')


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_scope(*, max_sessions: int | None = None,
                  since: str | None = None) -> tuple[int | None, str | None]:
    """Validate and normalize the record-scope selectors.

    ``max_sessions`` must be a positive integer.  ``since`` must be an ISO 8601
    timestamp (date-only values and a trailing ``Z`` are accepted); it is
    normalized to UTC ``YYYY-MM-DDTHH:MM:SSZ``, the exact form the store writes
    into ``records.ts``, so SQLite's text comparison stays chronological.
    """
    if max_sessions is not None:
        if isinstance(max_sessions, bool):
            raise DeepConfigError(
                f'max_sessions must be a positive integer, got {max_sessions!r}')
        try:
            value = int(max_sessions)
        except (TypeError, ValueError) as error:
            raise DeepConfigError(
                f'max_sessions must be a positive integer, got {max_sessions!r}') from error
        if value < 1:
            raise DeepConfigError(f'max_sessions must be at least 1, got {max_sessions!r}')
        max_sessions = value
    if since is not None:
        if not isinstance(since, str) or not since.strip():
            raise DeepConfigError(f'since must be an ISO 8601 timestamp, got {since!r}')
        cleaned = since.strip()
        if cleaned.endswith(('Z', 'z')):
            cleaned = cleaned[:-1] + '+00:00'
        try:
            moment = datetime.fromisoformat(cleaned)
        except ValueError as error:
            raise DeepConfigError(
                f'since must be an ISO 8601 timestamp, got {since!r}') from error
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        since = moment.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    return max_sessions, since


def _scope_clause(max_sessions: int | None, since: str | None) -> tuple[str, tuple[Any, ...]]:
    """The shared ``WHERE`` tail used by both scoped stats and record loading."""
    clauses: list[str] = []
    params: list[Any] = []
    if max_sessions is not None:
        # "Latest" is the session's newest recorded turn, not the import-time
        # sessions.started_at (which is identical for a bulk-imported store).
        clauses.append(
            's.id IN (SELECT session_key FROM records GROUP BY session_key '
            'ORDER BY MAX(ts) DESC, session_key DESC LIMIT ?)')
        params.append(max_sessions)
    if since is not None:
        # Filter by the real transcript timestamp; sessions.started_at is the
        # ingest time for imported history and would select the whole store.
        clauses.append('r.ts >= ?')
        params.append(since)
    if not clauses:
        return '', ()
    return ' WHERE ' + ' AND '.join(clauses), tuple(params)


def record_stats(store: Any, *, max_sessions: int | None = None,
                 since: str | None = None) -> dict[str, int]:
    """Count records, sessions and characters over exactly the loading scope.

    SQL aggregates only: no record text leaves SQLite, so this is safe to call
    on a store too large to materialize.  ``max_sessions`` and ``since`` are the
    same selectors as :func:`load_records` and apply identically.
    """
    max_sessions, since = resolve_scope(max_sessions=max_sessions, since=since)
    where, params = _scope_clause(max_sessions, since)
    row = store.db.execute(
        'SELECT COUNT(*) AS records, COUNT(DISTINCT r.session_key) AS sessions, '
        'COALESCE(SUM(length(r.text)), 0) AS chars '
        'FROM records r JOIN sessions s ON s.id = r.session_key' + where, params).fetchone()
    return {'records': int(row['records'] or 0), 'sessions': int(row['sessions'] or 0),
            'chars': int(row['chars'] or 0)}


def load_records(store: Any, *, max_sessions: int | None = None,
                 since: str | None = None) -> list[Record]:
    """Stored records for the project, grouped in transcript order.

    With neither selector this returns the whole store, exactly as before.
    ``max_sessions=N`` keeps only the N latest sessions, ordered by each
    session's newest ``records.ts`` (the real transcript timestamp), not by the
    import-time session start.  ``since=ISO8601`` keeps records whose ``ts`` is
    at or after that instant (normalized to UTC); only the matching records are
    loaded, so a week of activity in a large imported store is a small scope.
    Both selectors intersect.
    """
    max_sessions, since = resolve_scope(max_sessions=max_sessions, since=since)
    where, params = _scope_clause(max_sessions, since)
    rows = store.db.execute(
        'SELECT s.harness, s.session_id, r.entry_id, r.seq, r.kind, r.speaker, r.ts, '
        'r.cwd, r.text, r.files, r.redacted FROM records r '
        'JOIN sessions s ON s.id = r.session_key' + where +
        ' ORDER BY s.harness, s.session_id, r.seq, r.id', params).fetchall()
    records: list[Record] = []
    for row in rows:
        records.append(Record(
            harness=row['harness'], session_id=row['session_id'], entry_id=row['entry_id'],
            seq=int(row['seq']), kind=row['kind'], speaker=row['speaker'], ts=row['ts'],
            cwd=row['cwd'], text=row['text'],
            files=tuple(filter(None, row['files'].split('\n'))), redacted=bool(row['redacted'])))
    return records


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
    """Compact Planner diagnostics without prompt or evidence bodies."""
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


def ingest_summary(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """The JSON-safe construction receipt subset used in plugin results."""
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


def _config(modules: PaperModules, construction_calls: int) -> dict[str, Any]:
    """The paper's construction values, optionally narrowed to a call cap."""
    config = dict(modules.prepare_mab.CONFIG)
    raw = os.environ.get(FUSION_CONFIG_ENV)
    if raw:
        try:
            overrides = json.loads(raw)
        except ValueError as error:
            raise DeepConfigError(f'{FUSION_CONFIG_ENV} is not valid JSON: {error}') from error
        if not isinstance(overrides, dict):
            raise DeepConfigError(f'{FUSION_CONFIG_ENV} must be a JSON object')
        from dataclasses import fields

        # The descriptor config is later passed to the frozen query-stage
        # FusionConfig by runner.ingest_memory and GepaMemory; validate against
        # that stage, not a newer native runtime with extra fields.
        stage_config = modules.runner.stage()('runtime').FusionConfig

        unknown = sorted(set(overrides) - {row.name for row in fields(stage_config)})
        if unknown:
            raise DeepConfigError(f'{FUSION_CONFIG_ENV} has unknown FusionConfig keys: {unknown}')
        config.update(overrides)
    if int(config.get('ingest_chunk_chars', 0)) <= 0:
        raise DeepConfigError('paper FusionConfig needs a positive ingest_chunk_chars')
    if int(construction_calls) < 1:
        raise DeepConfigError('max_construction_calls must be at least 1')
    config['max_ingest_calls'] = min(int(config.get('max_ingest_calls', construction_calls)),
                                     int(construction_calls))
    return config


def _profile(modules: PaperModules, model: str) -> dict[str, Any]:
    """The paper provider profile; the plugin's configured model always wins."""
    raw = os.environ.get(PAPER_CONFIG_ENV)
    if raw:
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = modules.root / 'configs' / raw
            if not candidate.is_file():
                candidate = modules.root / raw
    else:
        candidate = None
        for path in sorted((modules.root / 'configs').glob('*.json')):
            value = _read_json(path)
            if (value.get('internal') or {}).get('model') == model:
                candidate = path
                break
        if candidate is None:
            candidate = modules.root / 'configs' / DEFAULT_PAPER_CONFIG
    if not Path(candidate).is_file():
        raise PaperRuntimeUnavailable(f'paper provider profile not found: {candidate}')
    profile = dict(_read_json(Path(candidate)).get('internal') or {})
    profile['model'] = model
    # Do not let a paper-shell SEAMEM_MODEL override the plugin's configured model.
    profile['model_env'] = 'SEAMEM_PAPER_MODEL'
    return profile


def _paper_settings(settings: DeepSettings, profile: Mapping[str, Any]) -> DeepSettings:
    """DeepSettings carrying the paper profile, with explicit plugin overrides."""
    profile_parameters = dict(profile.get('parameters') or {})
    profile_omit = tuple(profile.get('omit') or ())
    profile_rename = dict(profile.get('rename') or {})
    return DeepSettings(
        base_url=settings.base_url, model=settings.model, api_key=settings.api_key,
        price_input=settings.price_input, price_output=settings.price_output,
        timeout=settings.timeout,
        input_limit=min(int(profile.get('input_limit') or settings.input_limit),
                        settings.input_limit),
        omit=tuple(dict.fromkeys((*profile_omit, *settings.omit))),
        rename={**profile_rename, **dict(settings.rename)},
        parameters={**profile_parameters, **dict(settings.parameters)})


def _source_rows(records: Sequence[Record]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One paper SourceEvidence per session, joined exactly like the fast path."""
    from . import engine_bridge

    grouped: dict[tuple[str, str], list[Record]] = {}
    for record in records:
        grouped.setdefault((record.harness, record.session_id), []).append(record)
    sources: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for sequence, ((harness, session_id), rows) in enumerate(sorted(grouped.items())):
        rows = sorted(rows, key=lambda row: (row.seq, row.entry_id))
        raw_text, record_map = engine_bridge._join_blocks(rows)
        metadata = dict(_EMPTY_METADATA, session_id=session_id)
        time_range = engine_bridge._time_range(rows)
        if time_range:
            metadata['time'] = time_range
        sources.append(dict(source_id=f'{harness}:{session_id}', source_version=1,
                            raw_text=raw_text, sequence=sequence,
                            declared_metadata=metadata))
        summaries.append(dict(source_id=f'{harness}:{session_id}', harness=harness,
                              session_id=session_id, sequence=sequence,
                              records=len(rows), length=len(raw_text),
                              sha256=hashlib.sha256(raw_text.encode('utf-8')).hexdigest(),
                              record_map=record_map))
    return sources, summaries


def _maybe_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _scope_record(scope: Mapping[str, Any] | None,
                  records: Sequence[Record]) -> dict[str, Any]:
    """The effective construction scope, always carrying all five keys.

    A caller that already ran :func:`record_stats` passes the observed counts;
    a direct caller gets them derived from the records about to be built.  The
    selectors stay ``None`` for a full-store build so the record is explicit
    about what the source set covers.
    """
    given: Mapping[str, Any] = scope or {}
    return {
        'max_sessions': given.get('max_sessions'),
        'since': given.get('since'),
        'records': (_maybe_int(given.get('records')) if given.get('records') is not None
                    else len(records)),
        'sessions': (_maybe_int(given.get('sessions')) if given.get('sessions') is not None
                     else len({(row.harness, row.session_id) for row in records})),
        'chars': (_maybe_int(given.get('chars')) if given.get('chars') is not None
                  else sum(len(row.text or '') for row in records)),
    }


def _restored_scope(receipt: Mapping[str, Any],
                    sources: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Scope from a COMPLETE.json receipt; pre-scope receipts get best-effort counts."""
    raw = receipt.get('scope')
    if isinstance(raw, Mapping):
        return {key: (_maybe_int(raw.get(key)) if key in ('records', 'sessions', 'chars')
                      else raw.get(key))
                for key in ('max_sessions', 'since', 'records', 'sessions', 'chars')}
    return {'max_sessions': None, 'since': None,
            'records': _maybe_int(receipt.get('records')),
            'sessions': len(sources),
            'chars': sum(len(str(row.get('raw_text') or '')) for row in sources)}


def _checkpoint(check: Callable[[str], None] | None, stage: str) -> None:
    """Report one construction boundary so a caller deadline can interrupt."""
    if check is not None:
        check(stage)


def _memory_key(modules: PaperModules, sources: Sequence[Mapping[str, Any]],
                config: Mapping[str, Any], model: str,
                scope: Mapping[str, Any] | None = None) -> str:
    payload = {
        'sources': [dict(source_id=row['source_id'], source_version=row['source_version'],
                         text_sha256=hashlib.sha256(row['raw_text'].encode('utf-8')).hexdigest(),
                         sequence=row['sequence'], declared_metadata=row['declared_metadata'])
                    for row in sources],
        'config': dict(config), 'model': model,
        'paper_code_version': _code_version(modules),
    }
    selectors = {key: (scope or {}).get(key) for key in ('max_sessions', 'since')}
    if any(value is not None for value in selectors.values()):
        payload['scope'] = selectors
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()[:16]


def _description_summary(views: Mapping[str, Any], details: Mapping[str, Any],
                         calls: int, schema_retries: int = 0) -> dict[str, Any]:
    gists = details.get('gists') or []
    unmatched = list(details.get('unmatched_position_handles') or [])
    return {
        'status': 'partial' if unmatched else 'complete',
        'window_count': len(gists), 'gists': len(gists),
        'root': bool(details.get('root')),
        'field_views': sum(1 for row in views.values()
                           if row.get('structure_type') == 'unordered_declared_field_group'),
        'position_views': sum(1 for row in views.values()
                              if row.get('structure_type') == 'ordered_section'),
        'unmatched_position_handles': unmatched,
        'calls': int(calls),
        'schema_retries': int(schema_retries),
    }


def _construction_record(descriptor: Mapping[str, Any], snapshot: Mapping[str, Any],
                         artifact: Mapping[str, Any], views: Mapping[str, Any],
                         details: Mapping[str, Any], ingest: Mapping[str, Any],
                         memory_key: str, workdir: Path, mode: str, records: int,
                         description_calls: int, schema_retries: int = 0,
                         scope: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        'mode': mode, 'memory_key': memory_key, 'work_dir': str(workdir),
        'path': 'paper', 'records': int(records), 'scope': dict(scope or {}),
        'sources': len(snapshot.get('sources') or ()),
        'claims': len(snapshot.get('claims') or ()),
        'relation_proposals': len(snapshot.get('relation_proposals') or ()),
        'complete_sources': len(snapshot.get('complete_source_keys') or ()),
        'owner_units': int(ingest.get('owner_units') or 0),
        'family_edges': int(ingest.get('family_edges') or 0),
        'structure_nodes': len(artifact.get('nodes') or {}),
        'structure_units': len(artifact.get('units') or ()),
        'descriptions': _description_summary(views, details, description_calls,
                                             schema_retries),
        'ingest': ingest_summary(ingest),
        'snapshot_hash': snapshot.get('snapshot_hash'),
        'fusion_config': dict(descriptor.get('config') or {}),
    }


def _complete_path(workdir: Path, context_id: str) -> Path:
    return workdir / 'contexts' / context_id / 'COMPLETE.json'


def _verify_complete(workdir: Path, context_id: str) -> dict[str, Any] | None:
    path = _complete_path(workdir, context_id)
    if not path.is_file():
        return None
    try:
        receipt = _read_json(path)
        files = receipt.get('files') or {}
        if not isinstance(files, dict):
            return None
        for relative, expected in files.items():
            candidate = workdir / relative
            if not candidate.is_file() or _sha256_file(candidate) != expected:
                return None
        return receipt
    except (OSError, ValueError, TypeError):
        return None


def _memory_from_files(modules: PaperModules, workdir: Path, context_id: str,
                       profile: Mapping[str, Any], config: Mapping[str, Any],
                       receipt: Mapping[str, Any], restored: bool) -> PaperMemory:
    folder = workdir / 'contexts' / context_id
    descriptor = _read_json(workdir / 'descriptor.json')
    payload_sources = list((descriptor.get('payload') or {}).get('sources') or ())
    snapshot = _read_json(folder / 'snapshot.json')
    artifact = _read_json(folder / 'structure.json')
    views = _read_json(folder / 'descriptions.json')
    details = _read_json(folder / 'construction-details.json')
    context = {
        'context_id': context_id,
        'restore': str(folder / 'restore.json'),
        'descriptor': str(workdir / 'descriptor.json'),
        'structure': str(folder / 'structure.json'),
        'descriptions': str(folder / 'descriptions.json'),
        'source_spans': str(folder / 'source-spans.json'),
    }
    ingest = dict(((receipt.get('context') or {}).get('ingest')) or {})
    if not ingest:
        ingest = dict(_read_json(folder / 'restore.json')['historical_contexts'][context_id]['ingest'])
    record = _construction_record(
        descriptor, snapshot, artifact, views, details, ingest, context_id, workdir,
        'restored' if restored else 'built', int(receipt.get('records') or 0),
        int(receipt.get('description_calls') or 0),
        int(receipt.get('schema_retries') or 0),
        scope=_restored_scope(receipt, payload_sources))
    return PaperMemory(modules=modules, workdir=workdir, context=context,
                       descriptor_path=workdir / 'descriptor.json', profile=profile,
                       fusion_config=config, record=record, restored=restored)


def build(modules: PaperModules, records: Sequence[Record], *, state_dir: str | Path,
          settings: DeepSettings, ledger: UsageLedger,
          construction_calls: int = 128, force: bool = False,
          scope: Mapping[str, Any] | None = None,
          check: Callable[[str], None] | None = None) -> PaperMemory:
    """Build or reuse the paper memory for these stored records.

    ``runner.build``'s CLI shell is bound to ``ROOT``/``data/membership.json``,
    ``transport.Calls`` and ``transport.within`` (which rejects plugin state
    paths).  This function therefore runs the same paper construction steps in
    the same order -- ``runner.ingest_memory``, the paper ``source_spans`` and
    ``structure_owners.build``, then ``runner.descriptions`` -- and writes the
    same snapshot/restore/structure/descriptions artifact set.

    ``scope`` records which record scope the caller loaded (``max_sessions``,
    ``since`` and the observed ``records``/``sessions``/``chars``) in the
    construction record and ``COMPLETE.json``; scoped source sets get their own
    memory key and are never served a full-store cache entry.  ``check`` is
    called at ``construction/sources``, ``construction/ingest``,
    ``construction/structure`` and ``construction/descriptions`` so a caller
    deadline can interrupt the local build between phases.
    """
    if not records:
        raise PaperConstructionError('no stored records to construct a paper memory from')
    profile = _profile(modules, settings.model)
    config = _config(modules, construction_calls)
    scope_record = _scope_record(scope, records)
    sources, summaries = _source_rows(records)
    _checkpoint(check, 'construction/sources')
    context_id = _memory_key(modules, sources, config, settings.model, scope_record)
    workdir = Path(state_dir) / 'paper' / context_id
    folder = workdir / 'contexts' / context_id
    if getattr(ledger, 'log_path', None) is None:
        ledger.log_path = workdir / 'usage.jsonl'
        ledger.log_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = None if force else _verify_complete(workdir, context_id)
    if receipt is not None:
        return _memory_from_files(modules, workdir, context_id, profile, config, receipt,
                                  restored=True)

    if folder.exists():
        shutil.rmtree(folder)
    calls_dir = workdir / 'calls'
    if calls_dir.exists():
        shutil.rmtree(calls_dir)
    folder.mkdir(parents=True, exist_ok=True)
    descriptor = dict(context_id=context_id, payload=dict(sources=sources), config=config)
    _write_json(workdir / 'descriptor.json', descriptor)
    _write_json(workdir / 'sources.json', dict(sources=summaries))

    from harness.kernels import BundledKernels, preload
    import structure_owners

    kernels = BundledKernels()
    preload(kernels)
    try:
        backend = ChatBackend(_paper_settings(settings, profile), ledger,
                              wire=modules.runner.construction_wire,
                              max_calls=construction_calls)
        try:
            memory = modules.runner.ingest_memory(descriptor, backend, kernels)
        except modules.transport.Stopped as error:
            raise PaperConstructionError(f'paper construction stopped: {error}') from error
        _checkpoint(check, 'construction/ingest')
        snapshot = memory.snapshot
        if not snapshot.claims:
            raise PaperConstructionError(
                'the paper query path requires at least one admitted exact Claim, but '
                'construction returned none; the model did not quote any source span')
        _write_json(folder / 'snapshot.json', asdict(snapshot))
        stage = modules.runner.stage()
        spans = modules.prepare_mab.source_spans(
            descriptor, kernels, stage('owner'), stage('contracts'))
        _write_json(folder / 'source-spans.json', dict(spans=spans))
        artifact = structure_owners.build(snapshot, kernels, stage('owner'),
                                          section_spans=spans)
        _write_json(folder / 'structure.json', artifact)
        _checkpoint(check, 'construction/structure')
        binding = dict(snapshot_path=str(folder / 'snapshot.json'),
                       snapshot_hash=snapshot.snapshot_hash,
                       config=descriptor['config'], ingest=memory.ingest_receipt)
        spec = dict(stage_root='engine/vendor/query_stage', stage_arm='reference',
                    token_controls={}, historical_contexts={context_id: binding})
        _write_json(folder / 'restore.json', spec)
        context = {
            'context_id': context_id,
            'restore': str(folder / 'restore.json'),
            'descriptor': str(workdir / 'descriptor.json'),
            'structure': str(folder / 'structure.json'),
            'descriptions': str(folder / 'descriptions.json'),
            'source_spans': str(folder / 'source-spans.json'),
        }
        calls = PaperCalls(workdir / 'calls', backend)
        try:
            views, details = modules.runner.descriptions(
                snapshot, context, artifact, calls, profile)
        except modules.transport.Stopped as error:
            raise PaperConstructionError(f'paper description step stopped: {error}') from error
        except ValueError as error:
            raise PaperConstructionError(f'paper description binding failed: {error}') from error
        _checkpoint(check, 'construction/descriptions')
        _write_json(folder / 'descriptions.json', views)
        _write_json(folder / 'construction-details.json', details)
        files = {}
        for path in (workdir / 'descriptor.json', workdir / 'sources.json',
                     folder / 'snapshot.json', folder / 'source-spans.json',
                     folder / 'structure.json', folder / 'restore.json',
                     folder / 'descriptions.json', folder / 'construction-details.json'):
            files[path.relative_to(workdir).as_posix()] = _sha256_file(path)
        receipt = dict(memory_key=context_id, records=len(records),
                       scope=scope_record,
                       description_calls=calls.calls, schema_retries=calls.schema_retries,
                       files=files,
                       snapshot_hash=snapshot.snapshot_hash,
                       paper_code_version=_code_version(modules),
                       context=dict(ingest=memory.ingest_receipt))
        _write_json(_complete_path(workdir, context_id), receipt)
    finally:
        kernels.close()
    return _memory_from_files(modules, workdir, context_id, profile, config, receipt,
                              restored=False)


def query(memory: PaperMemory, question: str, *, settings: DeepSettings,
          ledger: UsageLedger, budget_calls: int) -> PaperQuery:
    """Restore the paper memory, run the paper Planner and Reader."""
    if not question.strip():
        raise ValueError('deep recall needs a non-empty question')
    modules = memory.modules
    semantic = modules.runner.stage()('semantic')
    from harness.kernels import BundledKernels, preload

    kernels = BundledKernels()
    preload(kernels)
    pipeline: list[str] = []
    try:
        backend = ChatBackend(_paper_settings(settings, memory.profile), ledger,
                              wire=modules.seamem.wire, max_calls=budget_calls,
                              interrupt=lambda message: semantic.SearchBudgetExhausted(message))
        cache = modules.runner.MemoryCache(kernels, capacity=1)
        adapter = cache.restore(dict(memory.context), backend)
        pipeline.append('MemoryCache.restore')
        chain = _verify_chain(adapter, memory.context['descriptions'])
        pipeline.extend(('frozen_restore:baseline/full',
                         'attach:survey/view/groups/catalog'))
        packet = adapter.query(question)
        pipeline.append('adapter.query')
        try:
            answer = adapter.answer(question, packet,
                                    output_instruction=modules.seamem.FINAL_INSTRUCTION)
            pipeline.append('adapter.answer')
        except semantic.SearchBudgetExhausted as error:
            # Reader capacity is protected by the paper; a tiny call budget can
            # leave only the packet. Keep the evidence instead of failing.
            answer = dict(answer=None, answer_status='budget_exhausted',
                          answer_reason=str(error))
            pipeline.append('adapter.answer:budget_exhausted')
        if is_dataclass(answer):
            answer = asdict(answer)
        if not isinstance(answer, Mapping):
            answer = dict(answer=str(answer))
        return PaperQuery(packet=packet, answer=dict(answer), backend=backend,
                          chain=chain, pipeline=tuple(pipeline))
    finally:
        kernels.close()


def _verify_chain(adapter: Any, descriptions_path: str) -> dict[str, Any]:
    """Assert the restored object is the paper baseline with the four overlays."""
    memory = getattr(adapter, 'memory', None)
    query_function = getattr(getattr(memory, 'query', None), '__func__', None)
    delivery = getattr(getattr(memory, '_v1_original_query', None), '__func__', None)
    binding = str(getattr(memory, '_semantic_binding_source', ''))
    chain = {
        'adapter': type(adapter).__name__,
        'memory': type(memory).__name__ if memory is not None else None,
        'profile': Path(binding).name if binding else None,
        'survey_fraction': getattr(memory, '_survey_fraction', None),
        'survey_fixed': getattr(memory, '_survey_fixed', None),
        'query_overlay': getattr(query_function, '__module__', None),
        'delivery_overlay': getattr(delivery, '__module__', None),
        'descriptions_path': str(descriptions_path),
    }
    if (chain['adapter'] != 'GepaMemory' or chain['memory'] != 'SemanticHybridMemory'
            or chain['profile'] != 'baseline' or chain['survey_fraction'] != 0.5
            or chain['survey_fixed'] is not False
            or not str(chain['query_overlay']).endswith('retrieval_view')
            or not str(chain['delivery_overlay']).endswith('catalog_delivery')):
        raise PaperConstructionError(
            f'restored memory is not the paper baseline chain: {chain}')
    return chain
