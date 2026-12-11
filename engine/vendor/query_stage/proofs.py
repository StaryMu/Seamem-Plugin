"""Host-verifiable proof helpers shared by every fusion adapter."""
from __future__ import annotations

from dataclasses import asdict, replace
from typing import Callable, Mapping

from .contracts import Snapshot, VerifiedProof, canonical_hash, text_hash


PROOF_STATUSES = frozenset({"certified", "provisional", "ambiguous", "unavailable"})
SUPPORTING_PROOF_STATUSES = frozenset({"certified", "provisional"})
_ANSWER_KEYS = frozenset({
    "answer", "endpoint", "endpoint_key", "endpoint_surface", "selected_claim_ids",
})


def proof_payload(proof: VerifiedProof) -> dict[str, object]:
    row = asdict(proof)
    row.pop("proof_sha256", None)
    return row


def proof_sha256(proof: VerifiedProof) -> str:
    return canonical_hash(proof_payload(proof))


def seal_proof(proof: VerifiedProof) -> VerifiedProof:
    if proof.proof_sha256:
        raise ValueError("proof is already sealed")
    return replace(proof, proof_sha256=proof_sha256(proof))


def verify_proof(
    proof: VerifiedProof,
    snapshot: Snapshot,
    question: str,
    *,
    capability_verifiers: Mapping[str, Callable[[VerifiedProof], bool]] | None = None,
) -> bool:
    try:
        witnesses_valid = all(snapshot.read(ref) != "" for ref in proof.witness_refs)
    except (KeyError, TypeError, ValueError):
        return False
    if (proof.status not in PROOF_STATUSES
            or proof.snapshot_hash != snapshot.snapshot_hash
            or proof.question_sha256 != text_hash(question)
            or proof.proof_sha256 != proof_sha256(proof)
            or not witnesses_valid):
        return False
    if proof.status in SUPPORTING_PROOF_STATUSES:
        if not proof.witness_refs or not proof.conclusion:
            return False
    elif any(key in proof.conclusion for key in _ANSWER_KEYS):
        return False
    verifier = (capability_verifiers or {}).get(proof.capability)
    return verifier(proof) if verifier is not None else True


def dependency_closure(proofs: tuple[VerifiedProof, ...]) -> bool:
    by_id = {proof.proof_id: proof for proof in proofs}
    if len(by_id) != len(proofs) or any(
            not set(proof.dependency_proof_ids).issubset(by_id)
            for proof in proofs):
        return False
    visiting, complete = set(), set()

    def visit(identity: str) -> bool:
        if identity in complete:
            return True
        if identity in visiting:
            return False
        visiting.add(identity)
        if not all(visit(dependency) for dependency in by_id[identity].dependency_proof_ids):
            return False
        visiting.remove(identity)
        complete.add(identity)
        return True

    return all(visit(identity) for identity in by_id)


__all__ = [
    "PROOF_STATUSES", "SUPPORTING_PROOF_STATUSES", "dependency_closure",
    "proof_payload", "proof_sha256", "seal_proof", "verify_proof",
]
