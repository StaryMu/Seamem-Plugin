"""Generic provenance-bound synthesis over already admitted exact evidence."""
from __future__ import annotations

from dataclasses import asdict
from typing import Mapping, Sequence

from .contracts import DerivedUnit, ReadEvidence, ToolResult, canonical_hash
from .obligations import EvidenceObligation
from .semantic import SemanticBackend, SemanticRequest


SYNTHESIS_KINDS = frozenset({"direct", "composed", "best_supported"})
SYNTHESIS_COVERAGE = frozenset({"complete", "partial"})

SYNTHESIS_INSTRUCTION = """Resolve the selected evidence obligation using only the supplied
exact evidence as the source of events and attributes. Return JSON
{conclusions:[{statement,inference_kind,coverage,witnesses}],unresolved:[]} with at most three
conclusions. inference_kind is direct when the answer is explicit, composed when it
combines multiple supplied facts, or best_supported when ordinary semantic knowledge
identifies a described entity, category, or relationship. Use only listed evidence
handles and cite every exact witness needed for the conclusion. A conclusion is a
proposal for the Reader, not new source truth. Do not invent an event, attribute,
speaker, time, or relationship absent from the evidence. If the evidence cannot answer
the obligation, return no conclusions and briefly identify the remaining gap. Set
coverage=complete only when the conclusion covers every requested part supported by
the visible evidence. For a list, count, aggregation, comparison, or multi-part request,
do not label a known subset complete; return it as partial and name the remaining search
gap. A composed conclusion must cite at least two distinct witnesses."""


class EvidenceSynthesisTool:
    def __init__(self, backend: SemanticBackend) -> None:
        self.backend = backend

    def execute(self, question: str, obligation: EvidenceObligation,
                evidence: Sequence[ReadEvidence]) -> ToolResult:
        evidence = tuple(evidence)
        if not evidence:
            return ToolResult(unresolved=("synthesis_evidence_required",),
                              reason="no_visible_evidence")
        handles = {f"e{index}": item for index, item in enumerate(evidence)}
        response = self.backend.complete(SemanticRequest(
            "resolve", SYNTHESIS_INSTRUCTION,
            {"question": question, "obligation": asdict(obligation),
             "evidence": [{"handle": handle, **asdict(item)}
                          for handle, item in handles.items()],
             "capability": "evidence_synthesis"},
        ))
        rows = response.get("conclusions", []) if isinstance(response, Mapping) else []
        reported_unresolved = response.get("unresolved", []) if isinstance(response, Mapping) else []
        if not isinstance(rows, list):
            rows = []
        unresolved = ([] if isinstance(reported_unresolved, list)
                      and all(isinstance(value, str) for value in reported_unresolved)
                      else ["invalid_synthesis_unresolved"])
        if not unresolved:
            unresolved.extend(reported_unresolved)
        units = []
        for number, row in enumerate(rows[:3]):
            try:
                if not isinstance(row, Mapping) or set(row) != {
                        "statement", "inference_kind", "coverage", "witnesses"}:
                    raise ValueError("unsupported synthesis conclusion fields")
                statement = row["statement"]
                kind = row["inference_kind"]
                coverage = row["coverage"]
                witness_handles = row["witnesses"]
                if (not isinstance(statement, str) or not statement.strip()
                        or kind not in SYNTHESIS_KINDS
                        or coverage not in SYNTHESIS_COVERAGE
                        or not isinstance(witness_handles, list) or not witness_handles
                        or any(handle not in handles for handle in witness_handles)):
                    raise ValueError("synthesis conclusion is not bound to admitted inputs")
                refs = tuple(dict.fromkeys(handles[handle].ref for handle in witness_handles))
                if kind == "composed" and len(refs) < 2:
                    raise ValueError("composed synthesis requires two distinct witnesses")
                conclusion = {
                    "statement": statement,
                    "inference_kind": kind,
                    "coverage": coverage,
                    "obligation_id": obligation.obligation_id,
                }
                identity = canonical_hash({
                    "capability": "evidence_synthesis", "conclusion": conclusion,
                    "witness_refs": [asdict(ref) for ref in refs],
                })
                units.append(DerivedUnit(
                    "derived:" + identity, "evidence_synthesis", conclusion, refs,
                    producer="llm_tool_proposal"))
                if coverage == "partial":
                    unresolved.append(f"synthesis_conclusion_{number}:partial_coverage")
            except (KeyError, TypeError, ValueError) as exc:
                unresolved.append(f"synthesis_conclusion_{number}:{exc}")
        reason = "complete" if units and not unresolved else ("partial" if units else "no_synthesis")
        return ToolResult(
            unresolved=tuple(unresolved or (() if units else ("synthesis_open",))),
            cost={"resolver_calls": 1, "derived_units": len(units)}, reason=reason,
            derived_units=tuple(units),
        )
