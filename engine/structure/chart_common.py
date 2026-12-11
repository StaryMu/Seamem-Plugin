"""Experiment-owned IO and source-unit adapters for Chart/Survey."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import socket

from safe_paths import checked

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'work/structure'
EVIDENCE = REPO / 'work/structure'
IDENTITY = 'seamem:structure'


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True,
                      separators=(',', ':'), allow_nan=False).encode()


def read(path):
    return json.loads(checked(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return digest(checked(path).read_bytes())


def save(path, value):
    path = checked(path)
    if not (path.is_relative_to(ROOT) or path.is_relative_to(EVIDENCE)):
        raise ValueError('Chart output is outside its owned directories')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise ValueError('Preserve existing Chart artifact: ' + str(path))
        return
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=True, indent=2, allow_nan=False)
        stream.write('\n')


def blocked(*args, **kwargs):
    raise RuntimeError('Phase 0 forbids network and provider calls')


def offline():
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked


@dataclass(frozen=True)
class Unit:
    unit_id: str
    ref: dict
    text: str

    @property
    def text_hash(self):
        return digest(self.text.encode('utf-8'))

    def member(self):
        if self.text_hash != self.ref['span_sha256']:
            raise ValueError('Unit text differs from its source hash')
        return dict(unit_id=self.unit_id, ref=self.ref, text_sha256=self.text_hash)


def leaves(source, frozen, owner_module):
    """Reuse the frozen pre-Owner unitization, without fitting another Owner tree."""
    contracts = frozen.ar('contracts')
    ar_source_id = 'fusion-source-' + owner_module.canonical_hash(source.key)
    observation_id = 'fusion-observation-' + owner_module.canonical_hash(
        (source.key, source.text_sha256, asdict(source.declared_metadata)))
    observation = contracts.ObservationContext(observation_id=observation_id,
        address=contracts.SourceAddress(source_id=ar_source_id,
            source_version=source.source_version, char_start=0,
            char_end=len(source.raw_text), text_sha256=source.text_sha256),
        sequence=source.sequence, raw_text=source.raw_text,
        source_declared_metadata=owner_module._declared_metadata(source, contracts))
    substrate = frozen.ar('span_substrate').RawSpanSubstrateBuilder().build(observation)
    units = frozen.ar('ar_p003_semantic_owner').build_semantic_leaf_units(substrate)
    result = []
    for unit in units:
        ref = source.ref(unit.char_start, unit.char_end)
        row = Unit(unit.unit_id, asdict(ref), source.read(ref))
        if row.text_hash != unit.text_sha256:
            raise ValueError('Frozen unitization differs from exact source')
        result.append(row)
    return tuple(result)
