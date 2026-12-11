"""Explicit Constructor/Planner composition over the existing Fusion workflow."""
from copy import copy, deepcopy
from dataclasses import dataclass, replace
import json
from pathlib import Path

from .contracts import canonical_hash
from .gepa_constructor import candidate_text as constructor_text, configure_owner_generation
from .gepa_optimizer import PolicyBackend, candidate_text as planner_text


@dataclass(frozen=True)
class ComponentPolicies:
    memory_generation_instruction: str
    evidence_control_instruction: str

    def __post_init__(self):
        constructor_text(self.constructor)
        planner_text(self.planner)

    @property
    def constructor(self):
        return {'memory_generation_instruction': self.memory_generation_instruction}

    @property
    def planner(self):
        return {'evidence_control_instruction': self.evidence_control_instruction}

    @property
    def receipt(self):
        return {'constructor_sha256': canonical_hash(self.constructor),
                'planner_sha256': canonical_hash(self.planner)}

    @classmethod
    def load(cls, path):
        """Load exact policy text; hashes protect against silent artifact drift."""
        row = json.loads(Path(path).read_text(encoding='utf-8'))
        if row['schema'] != 'fusion_component_policies_v1':
            raise ValueError('component_policy_schema_invalid')
        result = cls(**row['constructor'], **row['planner'])
        if result.receipt != row['policy_hashes']:
            raise ValueError('component_policy_hash_changed')
        return result


def bind_query_memory(base, provider_backend, policies, *, annotations=None, owner_growth=False):
    """Reuse construction, isolate mutable notes, and bind both policies once.

    No calls are issued. Existing annotations must match the Constructor policy
    and source snapshot. Planner changes do not invalidate those annotations.
    """
    from .adapters import _BackendBridge

    if type(owner_growth) is not bool:
        raise ValueError('owner_growth must be a boolean')

    if isinstance(provider_backend, PolicyBackend):
        if provider_backend.instruction != policies.evidence_control_instruction:
            raise ValueError('component_policy_backend_policy_mismatch')
        wrapped = provider_backend
    else:
        wrapped = PolicyBackend(provider_backend, policies.planner)
    memory = copy(base)
    memory.indexes = {key: replace(index, annotations={})
                      for key, index in base.indexes.items()}
    memory.backend = _BackendBridge(wrapped)
    configure_owner_generation(memory, policies.constructor)
    if annotations is None:
        annotations = [note for index in base.indexes.values()
                       for note in index.annotations.values()]
    for original in annotations:
        note = deepcopy(original)
        if note['owner_memory_hash'] != memory.memory_content.content_hash:
            raise ValueError('component_policy_annotation_binding_changed')
        index = memory.memory_content.owners[note['owner_handle'].partition('@')[0]][0]
        index.annotations[note['node_id']] = note
        memory.memory_content.view(note['node_id'])
    if owner_growth:
        from .owner_growth import prepare_memory
        memory, _ = prepare_memory(memory)
    return memory
