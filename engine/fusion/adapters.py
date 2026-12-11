"""Opaque benchmark boundary; task labels and scoring data stay outside memory."""
from __future__ import annotations

from dataclasses import asdict
from collections import OrderedDict
from threading import RLock
from typing import Mapping

from .contracts import SourceEvidence, StatePolicyReceipt, canonical_hash, source_metadata_from_dict
from .runtime import FusionConfig, FusionMemory
from .semantic import SemanticRequest
from .state_resolution import SelectionPolicy


class _BackendBridge:
    def __init__(self, provider_backend):
        self.provider_backend = provider_backend

    def complete(self, request: SemanticRequest):
        return self.provider_backend.invoke("fusion_" + request.stage, asdict(request))

    def supports(self, stage: str) -> bool:
        caps = getattr(self.provider_backend, "stage_caps", None)
        return caps is None or stage in caps

    @property
    def residual_accounting_supported(self):
        backend = self.provider_backend
        visited = set()
        while id(backend) not in visited:
            visited.add(id(backend))
            if getattr(backend, 'residual_accounting_supported', False):
                return True
            backend = getattr(backend, 'backend', None)
            if backend is None:
                return False
        return False


class FusionSubjectAdapter:
    """Implements shared SubjectAdapter without embedding a dataset or metric.

    Dataset adapters translate their source geometry into this payload. Source
    updates, task-specific answer formatting and evaluator inputs remain
    explicit boundaries. This module neither downloads data nor opens a provider.
    """
    identity = "seamem/fusion"

    def __init__(self, frozen, config: FusionConfig | None = None, *, result_factory=None, packet_sink=None,
                 component_policies=None):
        self.frozen = frozen
        self.config = config or FusionConfig()
        self.result_factory = result_factory or frozen.shared("interfaces").SubjectResult
        self.packet_sink = packet_sink
        self.component_policies = component_policies
        if component_policies is not None and not self.config.owner_annotations:
            raise ValueError('component_policies_require_owner_annotations')
        self._contexts = OrderedDict()
        self._lock = RLock()

    def execute(self, subject_input, backend):
        # No case_id is passed to either memory or the model.
        payload = subject_input.payload
        if not isinstance(payload, Mapping) or set(payload) - {
                "sources", "question", "output_instruction", "state_policy",
                "selection_policy"}:
            raise ValueError("subject payload contains evaluator fields or unsupported inputs")
        if payload.get("state_policy") and payload.get("selection_policy"):
            raise ValueError("subject payload contains competing selection policies")
        sources = []
        for row in payload["sources"]:
            if set(row) - {"source_id", "source_version", "raw_text", "sequence", "declared_metadata"}:
                raise ValueError("source payload must contain only source-declared fields")
            sources.append(SourceEvidence(**{**row, "declared_metadata":
                           source_metadata_from_dict(row.get("declared_metadata", {}))}))
        policy = None
        if payload.get("state_policy"):
            row = payload["state_policy"]
            policy = StatePolicyReceipt(row["policy_id"], row["authority"], {
                (entry["source_id"], entry["source_version"]): entry["serial"]
                for entry in row["source_serials"]})
        shared_policy = None
        if payload.get("selection_policy"):
            row = payload["selection_policy"]
            if not isinstance(row, Mapping):
                raise ValueError("selection policy payload must be an object")
            shared_policy = SelectionPolicy(**row)
        context_key = canonical_hash({
            "sources": [(s.key, s.text_sha256, s.sequence, asdict(s.declared_metadata)) for s in sources],
            "state_policy": payload.get("state_policy"),
            "selection_policy": payload.get("selection_policy"),
            "config": asdict(self.config), "manifest": self.frozen.manifest_sha256,
            "backend_identity": str(getattr(backend, "identity", id(backend)))})
        # Construction is reused for queries over exactly the same source set.
        # Serialize this adapter instance until a runner supplies per-context
        # instances; do not mutate a model handle during another query.
        with self._lock:
            reused = context_key in self._contexts
            if reused:
                memory = self._contexts.pop(context_key)
            else:
                memory = FusionMemory(self.frozen, _BackendBridge(backend), self.config)
                memory.ingest(tuple(sources), state_policy=policy,
                              selection_policy=shared_policy)
            memory.backend = _BackendBridge(backend)
            if self.component_policies is not None:
                from .component_policy import bind_query_memory
                memory = bind_query_memory(memory, backend, self.component_policies)
            self._contexts[context_key] = memory
            while len(self._contexts) > 16:
                self._contexts.popitem(last=False)
            packet = memory.query(payload["question"])
            if self.packet_sink is not None:
                self.packet_sink(packet)
            response = memory.answer(payload["question"], packet,
                                     output_instruction=payload.get("output_instruction", ""))
        answer_outcome = {
            "status": response.get("answer_status", "answered"),
            "reason": response.get("answer_reason", "reader_answer"),
        }
        return self.result_factory(dict(response), {
            "ingest": memory.ingest_receipt, "query": asdict(packet),
            "construction_reused": reused, "context_key": context_key,
            "dependency_manifest_sha256": self.frozen.manifest_sha256,
            "config": asdict(self.config), "answer_outcome": answer_outcome,
            **({'component_policies': self.component_policies.receipt}
               if self.component_policies is not None else {}),
            "claim_surface": "unmeasured_subject_output"})
