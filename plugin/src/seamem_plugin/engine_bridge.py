"""Zero-call SeaMem construction for one transcript session.

``build_shard`` joins a session's records into one ``SourceEvidence``, runs a
provider-free ``FusionMemory.ingest`` plus ``structure_owners.build``, then
writes ``snapshot.json``, ``structure.json`` and ``manifest.json`` under
``<state_dir>/shards/<harness>/<session_id>/<epoch>/``.  The engine is imported
lazily, so hooks and recall never need its heavy dependencies.  Harness rides in
``source_id`` (``f"{harness}:{session_id}"``) and in the manifest.
"""
from __future__ import annotations

from dataclasses import asdict, fields as dataclass_fields, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, NamedTuple, Sequence

from .config import Config, write_atomic
from .model import Record

logger = logging.getLogger(__name__)

PLUGIN_ROOT = Path(__file__).resolve().parents[2]
ENGINE_ROOT_ENV = 'SEAMEM_ENGINE_ROOT'
ENGINE_VERSION_ENV = 'SEAMEM_ENGINE_VERSION'
TIKTOKEN_ENV = 'TIKTOKEN_CACHE_DIR'
TIKTOKEN_OVERRIDE_ENV = 'SEAMEM_TIKTOKEN_CACHE'
FUSION_CONFIG_ENV = 'SEAMEM_FUSION_CONFIG'
FALLBACK_ENV = 'SEAMEM_FALLBACK_PYTHON'
_ENGINE_FILES = ('bridge/stage_query_bridge.py', 'structure/structure_owners.py',
                 'harness/kernels.py', 'fusion/adapters.py')
_BLOB_NAME = re.compile(r'[0-9a-f]{40,64}')
_SAFE_COMPONENT = re.compile(r'[^A-Za-z0-9 ._@+-]')
_PROBE_TIMEOUT = 300


class EngineUnavailable(RuntimeError):
    """The SeaMem engine tree cannot be located, imported or executed."""


_Engine = NamedTuple('_Engine', [('root', Path), ('modules', Any), ('contracts', Any),
                                 ('runtime', Any), ('structure_owners', Any), ('kernels', Any),
                                 ('backend_bridge', Any), ('accounting_bridge', Any)])


class _ZeroCallBackend:
    """Construction backend that reports each window inspected and proposes no claims."""

    identity = 'seamem-plugin/zero-call'

    def __init__(self) -> None:
        self.invocations = 0

    def invoke(self, operation: str, semantic: Mapping[str, Any]) -> dict[str, Any]:
        if operation != 'fusion_observe':
            raise RuntimeError(f'unexpected engine operation: {operation}')
        self.invocations += 1
        sources = semantic['payload']['sources']
        return {'claims': [], 'complete_sources': [row['source'] for row in sources]}

def engine_root(plugin_root: Path | None = None) -> Path | None:
    """Return the repository that contains ``engine/`` (or the engine dir itself)."""
    base = Path(plugin_root).expanduser() if plugin_root else PLUGIN_ROOT
    override = os.environ.get(ENGINE_ROOT_ENV)
    if override:
        return Path(override).expanduser().resolve()
    candidate = base.resolve().parent
    return candidate if _engine_dir(candidate) is not None else None


def _engine_dir(root: str | Path) -> Path | None:
    root = Path(root)
    for candidate in (root / 'engine', root):
        if ((candidate / 'bridge' / 'stage_query_bridge.py').is_file()
                and (candidate / 'structure' / 'structure_owners.py').is_file()):
            return candidate.resolve()
    return None


def _resolve_engine(plugin_root: Path | None) -> Path:
    if os.environ.get(FALLBACK_ENV) == '1':
        raise EngineUnavailable('the SeaMem launcher fell back to system python3; '
                                'run `bin/seamem-plugin bootstrap` and retry')
    root = engine_root(plugin_root)
    if root is None:
        raise EngineUnavailable(
            'SeaMem engine not found: set SEAMEM_ENGINE_ROOT to the repository containing '
            'engine/ (the SeaMem checkout beside the plugin)')
    engine = _engine_dir(root)
    if engine is None:
        raise EngineUnavailable(
            f'SEAMEM_ENGINE_ROOT={root} has no engine/bridge/stage_query_bridge.py and '
            'engine/structure/structure_owners.py; point it at the SeaMem repository root')
    missing = [name for name in _ENGINE_FILES if not (engine / name).is_file()]
    if missing:
        raise EngineUnavailable(f'SeaMem engine at {engine} is missing {", ".join(missing)}; '
                                'reinstall it or fix SEAMEM_ENGINE_ROOT')
    return engine


def _extend_sys_path(engine: Path) -> None:
    for path in reversed((engine, engine / 'bridge', engine / 'structure')):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _is_tiktoken_blob(path: Path) -> bool:
    try:
        return path.is_file() and bool(_BLOB_NAME.fullmatch(path.name)) and path.stat().st_size > 0
    except OSError:
        return False

def _has_tiktoken_blob(directory: Path) -> bool:
    try:
        return any(_is_tiktoken_blob(row) for row in directory.iterdir())
    except OSError:
        return False

def _tiktoken_cache_dir(plugin_root: Path) -> Path:
    options = [Path(plugin_root) / '.cache' / 'tiktoken']
    if os.environ.get(TIKTOKEN_OVERRIDE_ENV):
        options.insert(0, Path(os.environ[TIKTOKEN_OVERRIDE_ENV]).expanduser())
    if os.environ.get('SEAMEM_HOME'):
        options.append(Path(os.environ['SEAMEM_HOME']).expanduser() / 'tiktoken-cache')
    options.append(Path(tempfile.gettempdir()) / 'seamem-tiktoken-cache')
    for option in options:
        try:
            option.mkdir(parents=True, exist_ok=True)
            if os.access(option, os.W_OK):
                return option
        except OSError:
            continue
    raise EngineUnavailable('no writable tiktoken cache; set SEAMEM_TIKTOKEN_CACHE')

def _prepare_tiktoken(plugin_root: Path | None, engine: Path) -> Path:
    """Point tiktoken at a plugin-local cache, seeded from local copies only."""
    base = Path(plugin_root) if plugin_root else PLUGIN_ROOT
    cache = _tiktoken_cache_dir(base)
    seeds = [base / '.cache' / 'tiktoken', engine / 'token-cache', engine.parent / 'token-cache',
             Path(tempfile.gettempdir()) / 'data-gym-cache']
    if os.environ.get(TIKTOKEN_ENV):
        seeds.insert(0, Path(os.environ[TIKTOKEN_ENV]).expanduser())
    resolved = cache.resolve()
    for seed in seeds:
        try:
            if not seed.is_dir() or seed.resolve() == resolved:
                continue
        except OSError:
            continue
        for blob in seed.iterdir():
            target = cache / blob.name
            if _is_tiktoken_blob(blob) and not target.exists():
                try:
                    shutil.copy2(blob, target)
                except OSError as error:
                    logger.warning('could not seed tiktoken blob %s: %s', blob.name, error)
    os.environ[TIKTOKEN_ENV] = str(cache)
    return cache


def _require_cache(plugin_root: Path | None, engine: Path) -> Path:
    cache = _prepare_tiktoken(plugin_root, engine)
    if not _has_tiktoken_blob(cache):
        raise EngineUnavailable(
            f'tiktoken cache {cache} is empty and no local seed was found. Seed it once with '
            'network access, copy the blob into the cache, or point SEAMEM_TIKTOKEN_CACHE at a '
            'pre-seeded cache')
    return cache


def _make_kernels(factory: Any) -> Any:
    try:
        return factory()
    except (OSError, RuntimeError, ValueError) as error:
        raise EngineUnavailable(f'SeaMem kernel bundle failed verification: {error}') from error


def _load_engine(plugin_root: Path | None = None) -> _Engine:
    engine = _resolve_engine(plugin_root)
    _require_cache(plugin_root, engine)
    _extend_sys_path(engine)
    try:
        import structure_owners
        from fusion.adapters import _BackendBridge
        from harness.kernels import BundledKernels
        from stage_query_bridge import AccountingBridge, load_stage
        modules = load_stage()
        contracts, runtime = modules('contracts'), modules('runtime')
    except (ImportError, ModuleNotFoundError) as error:
        raise EngineUnavailable(
            f'SeaMem engine at {engine} could not be imported ({error}); run the plugin with '
            'the engine virtualenv (numpy, scikit-learn, tiktoken) or bootstrap it first'
        ) from error
    except (OSError, RuntimeError, ValueError) as error:
        raise EngineUnavailable(
            f'SeaMem engine at {engine} failed its integrity or manifest checks: {error}'
        ) from error
    return _Engine(engine, modules, contracts, runtime, structure_owners,
                   BundledKernels, _BackendBridge, AccountingBridge)


def engine_available(python: str | None = None) -> tuple[bool, str]:
    """Return ``(ok, detail)``; probe in ``python`` when given, never raise or download."""
    try:
        engine = _resolve_engine(None)
        _require_cache(PLUGIN_ROOT, engine)
    except EngineUnavailable as error:
        return False, str(error)
    if python:
        paths = [str(engine), str(engine / 'bridge'), str(engine / 'structure')]
        try:
            done = subprocess.run([python, '-c', _PROBE_SOURCE, *paths], capture_output=True,
                                  text=True, timeout=_PROBE_TIMEOUT, env=dict(os.environ))
        except (OSError, subprocess.SubprocessError) as error:
            return False, f'engine probe could not run: {error}'
        return done.returncode == 0, (done.stdout.strip() or done.stderr.strip())[-1200:]
    try:
        _load_engine()
    except EngineUnavailable as error:
        return False, str(error)
    return True, f'engine at {engine} importable in-process (Python {sys.version.split()[0]})'


_PROBE_SOURCE = (
    'import sys\n'
    'sys.path[:0] = sys.argv[1:4]\n'
    "from stage_query_bridge import load_stage\n"
    "from harness.kernels import BundledKernels\n"
    "from fusion.adapters import _BackendBridge\n"
    "import structure_owners\n"
    "modules = load_stage(); modules('contracts'); modules('owner')\n"
    "kernels = BundledKernels(); kernels.close()\n"
    "print('engine-ok')\n"
)


def build_shard(config: Config, records: Sequence[Record], *, force: bool = False) -> dict:
    """Build (or reuse) one session's shard; identical raw text keeps its epoch."""
    ordered = _prepare_records(records)
    harness, session_id = ordered[0].harness, ordered[0].session_id
    raw_text, record_map = _join_blocks(ordered)
    epoch = hashlib.sha256(raw_text.encode('utf-8')).hexdigest()[:16]
    shard_root = (Path(config.state_dir) / 'shards' / _component(harness)
                  / _component(session_id) / epoch)
    manifest_path = shard_root / 'manifest.json'
    if not force and manifest_path.exists() and (shard_root / 'structure.json').exists():
        try:
            return _read_json(manifest_path)
        except (OSError, ValueError) as error:
            logger.warning('rebuilding unreadable manifest %s: %s', manifest_path, error)

    engine = _load_engine()
    kernels = _make_kernels(engine.kernels)
    try:
        metadata = {'session_id': session_id, 'time': _time_range(ordered)}
        source = engine.contracts.SourceEvidence(
            source_id=f'{harness}:{session_id}', source_version=1, raw_text=raw_text,
            sequence=0, declared_metadata=engine.contracts.source_metadata_from_dict(metadata))
        try:
            memory = engine.runtime.FusionMemory(
                kernels,
                engine.accounting_bridge(engine.backend_bridge(_ZeroCallBackend()),
                                         engine.modules),
                engine.runtime.FusionConfig(**_fusion_overrides(engine.runtime)))
            memory.ingest((source,))
            artifact = engine.structure_owners.build(memory.snapshot, kernels,
                                                     engine.modules('owner'))
        except (ImportError, ModuleNotFoundError) as error:
            raise EngineUnavailable('SeaMem engine could not construct a snapshot '
                                    f'({error}); run the plugin with the engine virtualenv') from error
        snapshot, snapshot_hash = asdict(memory.snapshot), memory.snapshot.snapshot_hash
    finally:
        kernels.close()

    snapshot_text = _dumps(snapshot)
    structure_text = _dumps(artifact)
    manifest = {
        'harness': harness, 'session_id': session_id, 'epoch': epoch,
        'source_id': source.source_id, 'source_sha256': source.text_sha256,
        'snapshot_hash': snapshot_hash,
        'artifact_sha256': hashlib.sha256(structure_text.encode('utf-8')).hexdigest(),
        'built_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'provider_calls': 0, 'record_map': record_map,
        'engine_version': os.environ.get(ENGINE_VERSION_ENV, '').strip(),
    }
    write_atomic(shard_root / 'snapshot.json', snapshot_text)
    write_atomic(shard_root / 'structure.json', structure_text)
    write_atomic(manifest_path, _dumps(manifest))
    logger.info('built shard %s/%s/%s (%d records, %d nodes, %d units)', harness, session_id,
                epoch, len(ordered), len(artifact['nodes']), len(artifact['units']))
    return manifest


def build_session(config: Config, session_id: str, *, force: bool = False) -> dict:
    """Load one session's stored records from ``Store`` and build its shard."""
    from .store import Store

    if not Path(config.db_path).exists():
        raise ValueError(f'no transcript store at {config.db_path}; run ingest first')
    with Store(config.db_path) as store:
        rows = store.db.execute(
            'SELECT s.harness, s.session_id, r.entry_id, r.seq, r.kind, r.speaker, r.ts, '
            'r.cwd, r.text, r.files, r.redacted FROM records r '
            'JOIN sessions s ON s.id = r.session_key WHERE s.session_id = ? '
            'ORDER BY r.seq, r.entry_id', (session_id,)).fetchall()
    if not rows:
        raise ValueError(f'no stored records for session {session_id!r}')
    harnesses = {row['harness'] for row in rows}
    if len(harnesses) > 1:
        if config.harness not in harnesses:
            raise ValueError(f'session {session_id!r} spans harnesses {sorted(harnesses)}')
        rows = [row for row in rows if row['harness'] == config.harness]
    records = [Record(harness=row['harness'], session_id=row['session_id'],
                      entry_id=row['entry_id'], seq=row['seq'], kind=row['kind'],
                      speaker=row['speaker'], ts=row['ts'], cwd=row['cwd'], text=row['text'],
                      files=tuple(row['files'].split('\n')) if row['files'] else (),
                      redacted=bool(row['redacted'])) for row in rows]
    return build_shard(config, records, force=force)


def _prepare_records(records: Sequence[Record]) -> list[Record]:
    ordered = list(records)
    if not ordered:
        raise ValueError('cannot build a shard without records')
    for field in ('harness', 'session_id'):
        if len({getattr(record, field) for record in ordered}) > 1:
            raise ValueError(f'records span several {field}s')
    if not ordered[0].harness.strip() or not ordered[0].session_id.strip():
        raise ValueError('records need a non-blank harness and session_id')
    return sorted(ordered, key=lambda record: (record.seq, record.entry_id))


def _join_blocks(records: Sequence[Record]) -> tuple[str, list[dict[str, Any]]]:
    parts: list[str] = []
    record_map: list[dict[str, Any]] = []
    cursor = 0
    for record in records:
        block = f'[{record.ts}] {record.speaker}: {record.text}'
        if parts:
            cursor += 2
        start, end = cursor, cursor + len(block)
        parts.append(block)
        record_map.append({'start': start, 'end': end, 'entry_id': record.entry_id,
                           'ts': record.ts, 'kind': record.kind})
        cursor = end
    raw_text = '\n\n'.join(parts)
    for row in record_map:
        if not raw_text[row['start']:row['end']].startswith('['):
            raise RuntimeError('record map drifted from the joined text')
    return raw_text, record_map

def _time_range(records: Sequence[Record]) -> str | None:
    first, last = records[0].ts.strip(), records[-1].ts.strip()
    if not first and not last:
        return None
    return first if first == last else f'{first}..{last}'

def _component(value: str) -> str:
    cleaned = _SAFE_COMPONENT.sub('_', value.strip()).strip('. ')
    if not cleaned:
        raise ValueError(f'unsafe empty path component from {value!r}')
    return cleaned

def _fusion_overrides(runtime: Any) -> dict[str, Any]:
    raw = os.environ.get(FUSION_CONFIG_ENV)
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError as error:
        raise EngineUnavailable(f'{FUSION_CONFIG_ENV} is not valid JSON: {error}') from error
    if not isinstance(value, dict):
        raise EngineUnavailable(f'{FUSION_CONFIG_ENV} must be a JSON object')
    if is_dataclass(runtime.FusionConfig):
        known = {row.name for row in dataclass_fields(runtime.FusionConfig)}
        unknown = sorted(set(value) - known)
        if unknown:
            raise EngineUnavailable(f'{FUSION_CONFIG_ENV} has unknown FusionConfig keys: {unknown}')
    return value

def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False) + '\n'

def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'{path} does not hold a JSON object')
    return value
