"""Host-owned evidence obligations for benchmark-neutral iteration."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import re
from typing import Mapping, Sequence

from .contracts import EvidenceRef, VerifiedProof, canonical_hash
from .proofs import SUPPORTING_PROOF_STATUSES


_STATUSES = frozenset({"open", "closed", "exhausted"})
_CLOSURE_MODES = frozenset({"evidence", "verified_proof"})
_SUPPORT_LEVELS = frozenset({"unsupported", "partial", "supported", "contested"})
_CARDINALITIES = frozenset({"one", "many", "all", "count"})
_OPERATORS = frozenset({"identity", "relation", "temporal", "state",
                        "aggregate", "inference"})
_POLARITIES = frozenset({"supports", "contradicts"})
_TERMINAL_STATES = frozenset({"verified_complete", "best_supported_stable",
                              "bounded_unresolved"})


def _requirement_key(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("obligation requirement must be nonblank")
    return " ".join(re.findall(r"[^\W_]+", value.casefold()))


@dataclass(frozen=True)
class EvidenceObligation:
    obligation_id: str
    requirement: str
    dependencies: tuple[str, ...] = ()
    status: str = "open"
    witness_refs: tuple[EvidenceRef, ...] = ()
    derived_ids: tuple[str, ...] = ()
    closure_mode: str = "evidence"
    verified_proof_ids: tuple[str, ...] = ()
    attempts: int = 0
    no_progress_count: int = 0

    def __post_init__(self) -> None:
        if (not isinstance(self.obligation_id, str) or not self.obligation_id.strip()
                or not isinstance(self.requirement, str) or not self.requirement.strip()
                or self.status not in _STATUSES
                or self.closure_mode not in _CLOSURE_MODES
                or len(set(self.dependencies)) != len(self.dependencies)
                or len(set(self.witness_refs)) != len(self.witness_refs)
                or len(set(self.derived_ids)) != len(self.derived_ids)
                or len(set(self.verified_proof_ids)) != len(self.verified_proof_ids)
                or any(not isinstance(value, str) or not value.strip()
                       for value in (*self.derived_ids, *self.verified_proof_ids))
                or type(self.attempts) is not int or self.attempts < 0
                or type(self.no_progress_count) is not int or self.no_progress_count < 0):
            raise ValueError("invalid evidence obligation")


class ObligationLedger:
    """Mutable host ledger; model output can describe needs but never mint IDs."""

    def __init__(self, question: str) -> None:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("obligation ledger requires a question")
        self.root_id = "obl:" + canonical_hash({"root_question": question})[:24]
        self._rows = {self.root_id: EvidenceObligation(self.root_id, question)}
        self._need_ids: dict[str, str] = {}

    def get(self, obligation_id: str) -> EvidenceObligation:
        if obligation_id not in self._rows:
            raise ValueError("unknown obligation identity")
        return self._rows[obligation_id]

    def resolve_action_id(self, value: object, active_need_ids: Sequence[str] = ()) -> str:
        active = tuple(value for value in active_need_ids if value in self._rows)
        if len(active) == 1 and (not isinstance(value, str) or value == self.root_id):
            return active[0]
        if isinstance(value, str) and value in self._rows:
            return value
        return active[0] if len(active) == 1 else self.root_id

    def sync_needs(self, needs: Sequence[str]) -> tuple[str, ...]:
        if (not isinstance(needs, Sequence) or isinstance(needs, (str, bytes))
                or any(not isinstance(value, str) or not value.strip() for value in needs)):
            raise ValueError("planner needs must be nonblank strings")
        active = []
        for requirement in needs:
            key = _requirement_key(requirement)
            if key not in self._need_ids:
                identity = "obl:" + canonical_hash({
                    "parent": self.root_id, "requirement_key": key,
                })[:24]
                self._need_ids[key] = identity
                self._rows[identity] = EvidenceObligation(
                    identity, requirement, dependencies=(self.root_id,))
            active.append(self._need_ids[key])
        return tuple(dict.fromkeys(active))

    def require_verified_proof(self, obligation_id: str) -> EvidenceObligation:
        """Upgrade one obligation exactly once; evidence can never downgrade it."""
        row = self.get(obligation_id)
        if row.closure_mode == "verified_proof":
            return row
        updated = replace(row, closure_mode="verified_proof")
        self._rows[obligation_id] = updated
        return updated

    def record_attempt(self, obligation_id: str, witnesses: Sequence[EvidenceRef],
                       derived_ids: Sequence[str] = (),
                       verified_proofs: Sequence[VerifiedProof] = ()) -> EvidenceObligation:
        row = self.get(obligation_id)
        if any(not isinstance(proof, VerifiedProof) for proof in verified_proofs):
            raise ValueError("obligation proof closure requires typed VerifiedProof objects")
        new = tuple(ref for ref in witnesses if ref not in row.witness_refs)
        new_derived = tuple(value for value in derived_ids if value not in row.derived_ids)
        new_proofs = tuple(
            proof.proof_id for proof in verified_proofs
            if proof.status in SUPPORTING_PROOF_STATUSES
            and proof.proof_id not in row.verified_proof_ids)
        closes_proof = row.closure_mode == "verified_proof" and bool(new_proofs)
        updated = replace(
            row,
            witness_refs=(*row.witness_refs, *new),
            derived_ids=(*row.derived_ids, *new_derived),
            verified_proof_ids=(*row.verified_proof_ids, *new_proofs),
            status="closed" if closes_proof else row.status,
            attempts=row.attempts + 1,
            no_progress_count=(
                0 if new or new_derived or new_proofs else row.no_progress_count + 1),
        )
        self._rows[obligation_id] = updated
        if obligation_id != self.root_id:
            root = self._rows[self.root_id]
            root_new = tuple(ref for ref in witnesses if ref not in root.witness_refs)
            self._rows[self.root_id] = replace(
                root,
                witness_refs=(*root.witness_refs, *root_new),
                derived_ids=(*root.derived_ids, *(value for value in derived_ids
                              if value not in root.derived_ids)),
                verified_proof_ids=(*root.verified_proof_ids, *(
                    value for value in new_proofs if value not in root.verified_proof_ids)),
                attempts=root.attempts + 1,
                no_progress_count=(
                    0 if root_new or new_derived or new_proofs
                    else root.no_progress_count + 1),
            )
        return updated

    def finish(self, *, sufficient: bool) -> None:
        status = "closed" if sufficient else "exhausted"
        self._rows = {key: replace(value, status=status if value.status == "open" else value.status)
                      for key, value in self._rows.items()}

    @property
    def all_supported(self) -> bool:
        return all(
            bool(row.verified_proof_ids)
            if row.closure_mode == "verified_proof"
            else bool(row.witness_refs or row.derived_ids)
            for row in self._rows.values())

    @property
    def unsupported_requirements(self) -> tuple[str, ...]:
        return tuple(row.requirement for row in self.rows
                     if (not row.verified_proof_ids
                         if row.closure_mode == "verified_proof"
                         else not row.witness_refs and not row.derived_ids))

    def exhaust_open(self) -> None:
        self.finish(sufficient=False)

    @property
    def rows(self) -> tuple[EvidenceObligation, ...]:
        return tuple(self._rows[key] for key in sorted(self._rows))

    def payload(self) -> tuple[Mapping[str, object], ...]:
        return tuple(asdict(row) for row in self.rows)


@dataclass(frozen=True)
class QuestionSpan:
    surface: str
    start: int
    end: int

    def validate(self, question: str) -> None:
        if (not isinstance(self.surface, str) or not self.surface
                or type(self.start) is not int or type(self.end) is not int
                or not 0 <= self.start < self.end <= len(question)
                or question[self.start:self.end] != self.surface):
            raise ValueError("question contract span is not exact")


@dataclass(frozen=True)
class ObligationSpec:
    obligation_id: str
    description: str
    question_spans: tuple[QuestionSpan, ...]
    answer_slot: str
    cardinality: str = "one"
    required_operators: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    essential: bool = True

    def __post_init__(self) -> None:
        if (not isinstance(self.obligation_id, str) or not self.obligation_id.strip()
                or not isinstance(self.description, str) or not self.description.strip()
                or not isinstance(self.answer_slot, str) or not self.answer_slot.strip()
                or self.cardinality not in _CARDINALITIES
                or type(self.essential) is not bool
                or not isinstance(self.question_spans, tuple) or not self.question_spans
                or not all(isinstance(span, QuestionSpan) for span in self.question_spans)
                or not isinstance(self.required_operators, tuple)
                or not set(self.required_operators).issubset(_OPERATORS)
                or len(set(self.required_operators)) != len(self.required_operators)
                or len(set(self.dependencies)) != len(self.dependencies)):
            raise ValueError("invalid obligation specification")

    @property
    def required_slots(self) -> tuple[str, ...]:
        return (self.answer_slot, *self.required_operators)


@dataclass(frozen=True)
class QuestionContract:
    question_sha256: str
    obligations: tuple[ObligationSpec, ...]
    locked: bool = True

    def __post_init__(self) -> None:
        identities = {row.obligation_id for row in self.obligations}
        if (not isinstance(self.question_sha256, str) or not self.question_sha256
                or not self.locked or not self.obligations
                or len(identities) != len(self.obligations)
                or not any(row.essential for row in self.obligations)
                or any(not set(row.dependencies).issubset(identities)
                       for row in self.obligations)):
            raise ValueError("invalid locked question contract")


@dataclass(frozen=True)
class EvidenceContribution:
    obligation_id: str
    polarity: str
    candidate_value: str | None = None
    filled_slots: tuple[str, ...] = ()
    witness_refs: tuple[EvidenceRef, ...] = ()
    derived_id: str | None = None
    verified_proof_id: str | None = None
    coverage: str = "complete"
    reason: str = ""
    remaining_requirements: tuple[str, ...] = ()
    value_role: str = "answer"

    def __post_init__(self) -> None:
        if (not isinstance(self.obligation_id, str) or not self.obligation_id.strip()
                or self.polarity not in _POLARITIES
                or self.candidate_value is not None
                and (not isinstance(self.candidate_value, str)
                     or not self.candidate_value.strip())
                or not isinstance(self.filled_slots, tuple)
                or len(set(self.filled_slots)) != len(self.filled_slots)
                or self.coverage not in {"complete", "partial", "irrelevant"}
                or self.value_role not in {"answer", "premise"}
                or self.value_role == "premise" and (
                    self.filled_slots or not self.candidate_value)
                or self.coverage == "complete" and not self.filled_slots and self.value_role == "answer"
                or self.coverage != "complete" and (self.filled_slots or self.candidate_value)
                or not isinstance(self.reason, str)
                or not isinstance(self.remaining_requirements, tuple)
                or any(not isinstance(value, str) or not value.strip()
                       for value in self.remaining_requirements)
                or self.coverage == "complete" and self.remaining_requirements
                or self.coverage == "partial" and not self.remaining_requirements
                or not isinstance(self.witness_refs, tuple)
                or len(set(self.witness_refs)) != len(self.witness_refs)
                or self.derived_id is not None
                and (not isinstance(self.derived_id, str) or not self.derived_id.strip())
                or self.verified_proof_id is not None
                and (not isinstance(self.verified_proof_id, str)
                     or not self.verified_proof_id.strip())
                or not self.witness_refs and self.derived_id is None
                and self.verified_proof_id is None):
            raise ValueError("invalid evidence contribution")


@dataclass(frozen=True)
class EvidenceDismissal:
    """A semantic decision that exact evidence is irrelevant to one obligation."""

    obligation_id: str
    witness_refs: tuple[EvidenceRef, ...]
    reason: str

    def __post_init__(self) -> None:
        if (not isinstance(self.obligation_id, str) or not self.obligation_id.strip()
                or not isinstance(self.witness_refs, tuple) or not self.witness_refs
                or len(set(self.witness_refs)) != len(self.witness_refs)
                or not all(isinstance(ref, EvidenceRef) for ref in self.witness_refs)
                or not isinstance(self.reason, str) or not self.reason.strip()
                or len(self.reason) > 512):
            raise ValueError("invalid evidence dismissal")


@dataclass(frozen=True)
class AnswerEquivalence:
    """A query-local semantic assessment; original answer values stay intact."""
    obligation_id: str
    values: tuple[str, ...]
    witness_refs: tuple[EvidenceRef, ...]
    reason: str

    def __post_init__(self):
        if (not self.obligation_id or not isinstance(self.values, tuple)
                or len(set(self.values)) < 2 or len(set(self.values)) != len(self.values)
                or any(not isinstance(v, str) or not v.strip() for v in self.values)
                or not isinstance(self.witness_refs, tuple) or not self.witness_refs
                or any(not isinstance(r, EvidenceRef) for r in self.witness_refs)
                or not isinstance(self.reason, str) or not self.reason.strip()):
            raise ValueError("invalid answer equivalence")


@dataclass(frozen=True)
class ObligationState:
    obligation_id: str
    support_level: str = "unsupported"
    candidate_values: tuple[str, ...] = ()
    contradicted_values: tuple[str, ...] = ()
    supporting_refs: tuple[EvidenceRef, ...] = ()
    contradicting_refs: tuple[EvidenceRef, ...] = ()
    pending_refs: tuple[EvidenceRef, ...] = ()
    dismissals: tuple[EvidenceDismissal, ...] = ()
    derived_ids: tuple[str, ...] = ()
    verified_proof_ids: tuple[str, ...] = ()
    filled_slots: tuple[str, ...] = ()
    missing_slots: tuple[str, ...] = ()
    attempts: int = 0
    semantic_no_progress_count: int = 0
    equivalences: tuple[AnswerEquivalence, ...] = ()
    premises: tuple[EvidenceContribution, ...] = ()

    def __post_init__(self) -> None:
        if (not isinstance(self.obligation_id, str) or not self.obligation_id.strip()
                or self.support_level not in _SUPPORT_LEVELS
                or any(len(set(values)) != len(values) for values in (
                    self.candidate_values, self.contradicted_values,
                    self.supporting_refs, self.contradicting_refs, self.pending_refs,
                    self.dismissals, self.derived_ids, self.verified_proof_ids,
                    self.filled_slots, self.missing_slots))
                or any(row.obligation_id != self.obligation_id for row in self.dismissals)
                or set(self.pending_refs) & (set(self.supporting_refs)
                    | set(self.contradicting_refs) | set(self.dismissed_refs))
                or set(self.dismissed_refs) & (set(self.supporting_refs)
                    | set(self.contradicting_refs))
                or type(self.attempts) is not int or self.attempts < 0
                or type(self.semantic_no_progress_count) is not int
                or self.semantic_no_progress_count < 0):
            raise ValueError("invalid obligation support state")

    @property
    def dismissed_refs(self) -> tuple[EvidenceRef, ...]:
        return tuple(dict.fromkeys(
            ref for dismissal in self.dismissals for ref in dismissal.witness_refs))

    def payload(self):
        row = asdict(self)
        if not self.premises:
            row.pop("premises")  # Historical payload when no premise was proposed.
        return row


class ProgressiveObligationLedger:
    """Host-owned graded support; model proposals cannot rewrite the contract."""

    def __init__(self, question: str, *, contestable_closure: bool = True) -> None:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("progressive ledger requires a question")
        if type(contestable_closure) is not bool:
            raise ValueError("contestable closure flag must be boolean")
        self.question = question
        self.contestable_closure = contestable_closure
        self.root_id = "pobl:" + canonical_hash({"root_question": question})[:24]
        root_span = QuestionSpan(question, 0, len(question))
        root = ObligationSpec(self.root_id, question, (root_span,), "answer")
        self.contract = QuestionContract(canonical_hash(question), (root,))
        self._states = {self.root_id: ObligationState(
            self.root_id, missing_slots=root.required_slots)}
        self._initialized = False
        self.contract_source = "root_fallback"
        self._contract_error: str | None = None

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def contract_error(self) -> str | None:
        return self._contract_error

    @property
    def specs(self) -> tuple[ObligationSpec, ...]:
        return self.contract.obligations

    @property
    def states(self) -> tuple[ObligationState, ...]:
        return tuple(self._states[row.obligation_id] for row in self.specs)

    def spec(self, obligation_id: str) -> ObligationSpec:
        for row in self.specs:
            if row.obligation_id == obligation_id:
                return row
        raise ValueError("unknown progressive obligation identity")

    def state(self, obligation_id: str) -> ObligationState:
        if obligation_id not in self._states:
            raise ValueError("unknown progressive obligation identity")
        return self._states[obligation_id]

    def initialize_contract(self, proposal: object,
                            inherited_refs: Sequence[EvidenceRef] = ()) -> bool:
        if self._initialized:
            return False
        if not self.contestable_closure:
            self._initialized = True
        try:
            if (not isinstance(inherited_refs, Sequence)
                    or isinstance(inherited_refs, (str, bytes))
                    or any(not isinstance(ref, EvidenceRef) for ref in inherited_refs)):
                raise ValueError("inherited evidence must contain exact references")
            if not isinstance(proposal, Mapping) or set(proposal) != {"obligations"}:
                raise ValueError("contract proposal must contain obligations")
            rows = proposal["obligations"]
            if not isinstance(rows, list) or not 1 <= len(rows) <= 8:
                raise ValueError("contract needs one to eight obligations")
            keys = [row.get("key") if isinstance(row, Mapping) else None for row in rows]
            if (any(not isinstance(key, str) or not key.strip() for key in keys)
                    or len(set(keys)) != len(keys)):
                raise ValueError("contract obligation keys must be unique")
            identities = {key: "pobl:" + canonical_hash({
                "root": self.root_id, "key": key, "ordinal": index,
            })[:24] for index, key in enumerate(keys)}
            specs = []
            for row in rows:
                allowed = {"key", "description", "question_spans", "answer_slot",
                           "cardinality", "required_operators", "dependencies", "essential"}
                if not isinstance(row, Mapping) or set(row) - allowed:
                    raise ValueError("unsupported contract obligation fields")
                spans = tuple(QuestionSpan(**span) for span in row.get("question_spans", ()))
                for span in spans:
                    span.validate(self.question)
                dependencies = row.get("dependencies", [])
                if (not isinstance(dependencies, list)
                        or any(key not in identities for key in dependencies)):
                    raise ValueError("contract dependency is unknown")
                operators = row.get("required_operators", [])
                if not isinstance(operators, list):
                    raise ValueError("contract operators must be a list")
                specs.append(ObligationSpec(
                    identities[row["key"]], row.get("description", ""), spans,
                    row.get("answer_slot", "answer"), row.get("cardinality", "one"),
                    tuple(operators), tuple(identities[key] for key in dependencies),
                    row.get("essential", True)))
            self._validate_acyclic(tuple(specs))
            contract = QuestionContract(canonical_hash(self.question), tuple(specs))
        except (KeyError, TypeError, ValueError) as exc:
            self.contract_source = "root_fallback"
            self._contract_error = f"{type(exc).__name__}: {exc}"
            return False
        inherited = (tuple(dict.fromkeys(inherited_refs))
                     if self.contestable_closure else ())
        self.contract = contract
        self._states = {row.obligation_id: ObligationState(
            row.obligation_id, pending_refs=(inherited if row.essential else ()),
            missing_slots=row.required_slots) for row in specs}
        self._initialized = True
        self.contract_source = "planner_locked"
        self._contract_error = None
        return True

    @staticmethod
    def _validate_acyclic(specs: tuple[ObligationSpec, ...]) -> None:
        dependencies = {row.obligation_id: row.dependencies for row in specs}
        visiting, visited = set(), set()

        def visit(identity: str) -> None:
            if identity in visiting:
                raise ValueError("contract dependencies contain a cycle")
            if identity in visited:
                return
            visiting.add(identity)
            for dependency in dependencies[identity]:
                visit(dependency)
            visiting.remove(identity)
            visited.add(identity)

        for identity in dependencies:
            visit(identity)

    def resolve_action_id(self, value: object) -> str:
        if isinstance(value, str) and value in self._states:
            return value
        for row in self.specs:
            if row.essential and self._states[row.obligation_id].support_level != "supported":
                return row.obligation_id
        return self.specs[0].obligation_id

    @staticmethod
    def _support_level(spec: ObligationSpec, *, candidates: Sequence[str],
                       contradicted_values: Sequence[str], missing_slots: Sequence[str],
                       pending_refs: Sequence[EvidenceRef], has_support: bool = False,
                       equivalences: Sequence[AnswerEquivalence] = ()) -> str:
        parent = {v: v for v in (*candidates, *contradicted_values)}

        def root(value):
            while parent[value] != value:
                value = parent[value]
            return value

        for assessment in equivalences:
            values = [v for v in assessment.values if v in parent]
            for value in values[1:]:
                parent[root(value)] = root(values[0])
        supported = {root(v) for v in candidates}
        contested = bool(supported & {root(v) for v in contradicted_values})
        if spec.cardinality in {"one", "count"} and len(supported) > 1:
            contested = True
        if contested:
            return "contested"
        if not candidates:
            return "partial" if has_support else "unsupported"
        if missing_slots or pending_refs:
            return "partial"
        return "supported"

    def record_attempt(self, obligation_id: str,
                       new_refs: Sequence[EvidenceRef] = ()) -> ObligationState:
        if (not isinstance(new_refs, Sequence) or isinstance(new_refs, (str, bytes))
                or any(not isinstance(ref, EvidenceRef) for ref in new_refs)):
            raise ValueError("attempt evidence must contain exact references")
        spec, row = self.spec(obligation_id), self.state(obligation_id)
        accounted = (set(row.supporting_refs) | set(row.contradicting_refs)
                     | set(row.dismissed_refs))
        pending = (tuple(dict.fromkeys((*row.pending_refs, *(
            ref for ref in new_refs if ref not in accounted))))
                   if self.contestable_closure else ())
        updated = replace(
            row,
            support_level=self._support_level(
                spec, candidates=row.candidate_values,
                contradicted_values=row.contradicted_values,
                missing_slots=row.missing_slots, pending_refs=pending,
                has_support=bool(row.supporting_refs), equivalences=row.equivalences),
            pending_refs=pending,
            attempts=row.attempts + 1,
            semantic_no_progress_count=row.semantic_no_progress_count + 1)
        self._states[obligation_id] = updated
        return updated

    def apply_contributions(self, contributions: Sequence[EvidenceContribution]) -> tuple[str, ...]:
        if any(not isinstance(row, EvidenceContribution) for row in contributions):
            raise ValueError("progressive ledger needs typed contributions")
        changed = []
        by_id: dict[str, list[EvidenceContribution]] = {}
        for contribution in contributions:
            self.spec(contribution.obligation_id)
            if contribution.coverage == "irrelevant":
                # An irrelevant tool conclusion does not classify its source
                # witnesses as irrelevant; source dismissals remain separate.
                continue
            by_id.setdefault(contribution.obligation_id, []).append(contribution)
        for obligation_id, rows in by_id.items():
            spec, before = self.spec(obligation_id), self.state(obligation_id)
            allowed_slots = set(spec.required_slots)
            if any(not set(row.filled_slots).issubset(allowed_slots) for row in rows):
                raise ValueError("contribution fills an unknown answer slot")
            support_rows = [row for row in rows if row.polarity == "supports"]
            contradict_rows = [row for row in rows if row.polarity == "contradicts"]
            candidates = tuple(dict.fromkeys((*before.candidate_values, *(
                row.candidate_value for row in support_rows
                if row.candidate_value and row.value_role == "answer"))))
            contradicted_values = tuple(dict.fromkeys((*before.contradicted_values, *(
                row.candidate_value for row in contradict_rows
                if row.candidate_value and row.value_role == "answer"))))
            premises = tuple(dict.fromkeys((*before.premises, *(
                row for row in rows if row.value_role == "premise"))))
            support_refs = tuple(dict.fromkeys((*before.supporting_refs, *(
                ref for row in support_rows for ref in row.witness_refs))))
            contradict_refs = tuple(dict.fromkeys((*before.contradicting_refs, *(
                ref for row in contradict_rows for ref in row.witness_refs))))
            accounted_refs = set(support_refs) | set(contradict_refs)
            pending_refs = tuple(ref for ref in before.pending_refs
                                 if ref not in accounted_refs)
            retained_dismissals = []
            for dismissal in before.dismissals:
                refs = tuple(ref for ref in dismissal.witness_refs
                             if ref not in accounted_refs)
                if refs:
                    retained_dismissals.append(EvidenceDismissal(
                        dismissal.obligation_id, refs, dismissal.reason))
            derived = tuple(dict.fromkeys((*before.derived_ids, *(
                row.derived_id for row in support_rows if row.derived_id))))
            proofs = tuple(dict.fromkeys((*before.verified_proof_ids, *(
                row.verified_proof_id for row in support_rows if row.verified_proof_id))))
            slots = tuple(dict.fromkeys((*before.filled_slots, *(
                slot for row in support_rows for slot in row.filled_slots))))
            missing = tuple(slot for slot in spec.required_slots if slot not in slots)
            level = self._support_level(
                spec, candidates=candidates, contradicted_values=contradicted_values,
                missing_slots=missing, pending_refs=pending_refs,
                has_support=bool(support_refs), equivalences=before.equivalences)
            updated = replace(before, support_level=level, candidate_values=candidates,
                              premises=premises,
                              contradicted_values=contradicted_values,
                              supporting_refs=support_refs,
                              contradicting_refs=contradict_refs,
                              pending_refs=pending_refs,
                              dismissals=tuple(retained_dismissals),
                              derived_ids=derived, verified_proof_ids=proofs,
                              filled_slots=slots, missing_slots=missing)
            material_change = any(getattr(updated, name) != getattr(before, name) for name in (
                "support_level", "candidate_values", "contradicted_values",
                "supporting_refs", "contradicting_refs", "pending_refs",
                "dismissals", "derived_ids", "verified_proof_ids", "filled_slots",
                "missing_slots", "premises"))
            if material_change:
                updated = replace(updated, semantic_no_progress_count=0)
                changed.append(obligation_id)
            self._states[obligation_id] = updated
        return tuple(changed)

    def apply_equivalences(self, assessments: Sequence[AnswerEquivalence]) -> tuple[str, ...]:
        # Validate the entire batch before mutating any state. A model cannot
        # introduce values, discard a contradiction, or discharge missing slots.
        for assessment in assessments:
            if not isinstance(assessment, AnswerEquivalence):
                raise ValueError("answer equivalence must be typed")
            state = self.state(assessment.obligation_id)
            if (not set(assessment.values).issubset(
                    (*state.candidate_values, *state.contradicted_values))
                    or not set(assessment.witness_refs).issubset(
                        (*state.supporting_refs, *state.contradicting_refs))):
                raise ValueError("answer equivalence must bind known values and assessed evidence")
        changed = []
        for assessment in assessments:
            before = self.state(assessment.obligation_id)
            if any(set(old.values) == set(assessment.values) for old in before.equivalences):
                continue
            equivalences = (*before.equivalences, assessment)
            level = self._support_level(self.spec(assessment.obligation_id),
                candidates=before.candidate_values, contradicted_values=before.contradicted_values,
                missing_slots=before.missing_slots, pending_refs=before.pending_refs,
                has_support=bool(before.supporting_refs), equivalences=equivalences)
            self._states[assessment.obligation_id] = replace(before, equivalences=equivalences,
                support_level=level, semantic_no_progress_count=0)
            changed.append(assessment.obligation_id)
        return tuple(dict.fromkeys(changed))

    def apply_dismissals(self, dismissals: Sequence[EvidenceDismissal]) -> tuple[str, ...]:
        if any(not isinstance(row, EvidenceDismissal) for row in dismissals):
            raise ValueError("progressive ledger needs typed dismissals")
        changed = []
        by_id: dict[str, list[EvidenceDismissal]] = {}
        for dismissal in dismissals:
            self.spec(dismissal.obligation_id)
            by_id.setdefault(dismissal.obligation_id, []).append(dismissal)
        for obligation_id, rows in by_id.items():
            spec, before = self.spec(obligation_id), self.state(obligation_id)
            refs = tuple(dict.fromkeys(ref for row in rows for ref in row.witness_refs))
            if not set(refs).issubset(before.pending_refs):
                raise ValueError("dismissal may only account for pending exact evidence")
            pending = tuple(ref for ref in before.pending_refs if ref not in refs)
            accepted = tuple(dict.fromkeys((*before.dismissals, *rows)))
            updated = replace(
                before,
                support_level=self._support_level(
                    spec, candidates=before.candidate_values,
                    contradicted_values=before.contradicted_values,
                    missing_slots=before.missing_slots, pending_refs=pending,
                    has_support=bool(before.supporting_refs), equivalences=before.equivalences),
                pending_refs=pending, dismissals=accepted,
                semantic_no_progress_count=0)
            if updated != before:
                changed.append(obligation_id)
            self._states[obligation_id] = updated
        return tuple(changed)

    def no_progress_count(self, obligation_id: str) -> int:
        return self.state(obligation_id).semantic_no_progress_count

    @property
    def deficits(self) -> tuple[Mapping[str, object], ...]:
        priority = {"contested": 0, "unsupported": 1, "partial": 2, "supported": 3}
        rows = []
        for spec in self.specs:
            state = self.state(spec.obligation_id)
            if state.support_level != "supported":
                rows.append({
                    "obligation_id": spec.obligation_id,
                    "description": spec.description,
                    "support_level": state.support_level,
                    "missing_slots": list(state.missing_slots),
                    "candidate_values": list(state.candidate_values),
                    "pending_evidence_count": len(state.pending_refs),
                    "essential": spec.essential,
                    "priority": priority[state.support_level] + (0 if spec.essential else 10),
                })
        return tuple(sorted(rows, key=lambda row: (row["priority"], row["obligation_id"])))

    def terminal_state(self, *, request_finish: bool, bounded: bool = False) -> str | None:
        essentials = [(spec, self.state(spec.obligation_id))
                      for spec in self.specs if spec.essential]
        complete = ((self._initialized or not self.contestable_closure)
                    and all(state.support_level == "supported" for _, state in essentials))
        if complete:
            return "verified_complete"
        has_candidate = any(state.candidate_values for _, state in essentials)
        contested = any(state.support_level == "contested" for _, state in essentials)
        pending = any(state.pending_refs for _, state in essentials)
        explicit_incomplete = any(
            spec.cardinality in {"all", "count"} and state.support_level != "supported"
            for spec, state in essentials)
        operator_incomplete = any(
            set(spec.required_operators) & set(state.missing_slots)
            for spec, state in essentials)
        if (request_finish and has_candidate and not contested
                and not explicit_incomplete and not operator_incomplete and not pending):
            return "best_supported_stable"
        if request_finish or bounded:
            return "bounded_unresolved"
        return None

    def payload(self) -> Mapping[str, object]:
        contract = asdict(self.contract)
        contract["locked"] = self._initialized
        return {
            "contract_source": self.contract_source,
            "contract_error": self._contract_error,
            "contract": contract,
            "states": [row.payload() for row in self.states],
            "deficits": list(self.deficits),
        }

    def answer_card(self, terminal_state: str) -> Mapping[str, object]:
        if terminal_state not in _TERMINAL_STATES:
            raise ValueError("unknown progressive terminal state")
        return {
            "terminal_state": terminal_state,
            "requested_answer_shape": [
                {"obligation_id": spec.obligation_id, "answer_slot": spec.answer_slot,
                 "cardinality": spec.cardinality, "essential": spec.essential}
                for spec in self.specs],
            "support": [row.payload() for row in self.states],
        }
