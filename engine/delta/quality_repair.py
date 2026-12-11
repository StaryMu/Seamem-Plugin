"""Opt-in 039 repairs for exact anchor binding and cached policy restoration.

No provider calls, new Claims, inferred serial order, or answer rewriting.
Frozen runtime modules remain untouched.
"""
from collections.abc import Mapping
from types import MethodType
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys


def restore_declared_policy(adapter, descriptor):
    """Restore the historical policy only after its original hash verifies."""
    expected = adapter.ingest_receipt.get("selection_policy_receipt_sha256")
    raw = descriptor["payload"].get("state_policy")
    if raw is None:
        if expected is not None:
            raise ValueError("cached policy receipt exists but descriptor policy is missing")
        if adapter.memory.selection_policy is not None:
            raise ValueError("undeclared selection policy on cached memory")
        return {"status": "not_declared", "receipt_sha256": None}
    if expected is None:
        raise ValueError("descriptor policy has no historical receipt binding")
    serials = {}
    for row in raw["source_serials"]:
        key = (row["source_id"], row["source_version"])
        if key in serials:
            raise ValueError("duplicate source in historical policy descriptor")
        serials[key] = row["serial"]
    contracts = adapter.stage("contracts")
    receipt = contracts.StatePolicyReceipt(raw["policy_id"], raw["authority"], serials)
    policy = adapter.stage("state_resolution").selection_policy_from_source_order(adapter.snapshot, receipt)
    if policy.receipt_sha256 != expected:
        raise ValueError("restored policy does not match historical ingest receipt")
    existing = adapter.memory.selection_policy
    if existing is not None and existing.receipt_sha256 != expected:
        raise ValueError("cached runtime already carries a different policy")
    adapter.memory.selection_policy = policy
    return {"status": "restored", "receipt_sha256": expected}


def validate_relation_anchor(relation_module, graph, question, args, config):
    """Reject narrowing a whole question/phrase to an arbitrary stored entity.

    The kernel may repair coordinates for an exact entity surface. A composite
    anchor is accepted only through its existing source-backed descriptor path.
    A missing graph entity must be repaired through evidence acquisition, not
    by selecting another entity somewhere inside a broader question span.
    """
    if graph is None or not isinstance(args, Mapping) or "anchor" not in args:
        return  # Preserve the runtime's original unavailable/schema handling.
    resolver = relation_module.RelationProofResolver(graph, config=config)
    resolved, audit, _ = resolver._resolve_anchor(question, args["anchor"])
    if audit["operation"] == "canonical_subspan":
        normal = relation_module.normal_key
        if normal(args["anchor"]["surface"]) != normal(resolved["surface"]):
            raise relation_module.RelationProofError(
                "relation anchor must name the intended entity, not a question or broader phrase; "
                "automatic canonical-subspan selection is disabled. Locate the intended entity's "
                "evidence and submit its exact question span; if no Claim exists, report missing "
                "graph coverage instead of substituting another entity."
            )


def operand_module(adapter):
    """Bind owned compatibility code to the exact runtime's dataclass package."""
    package = adapter.stage("relation_proof").__package__
    for filename, suffix in (("operand_spans.py", "operand_spans_quality"),
                             ("query_operands.py", "query_operands_quality")):
        name = package + "." + suffix
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / filename)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
    return sys.modules[package + ".query_operands_quality"]


class OperandInstructionBackend:
    """Expose the read-evidence operand extension only on relation plan views."""
    def __init__(self, backend, operands):
        self.backend, self.operands = backend, operands

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def complete(self, request):
        control = request.payload.get("progressive_control") or {}
        contract = control.get("contract") or {}
        obligations = contract.get("obligations") or []
        relation_required = any("relation" in row.get("required_operators", ()) for row in obligations)
        if (request.stage != "plan" or request.payload.get("control_phase") == "settle"
                or "relation_proof_contract" not in request.payload or not relation_required):
            return self.backend.complete(request)
        payload = dict(request.payload)
        payload["query_local_relation_operands"] = {
            "operands": self.operands.OPERAND_SCHEMA,
            "rule": "Only prove_relation_path accepts this extension. Use explicit temporal_scope and requested_addresses when applying the restored ordering policy.",
        }
        instruction = self.operands.OPERAND_INSTRUCTION.replace(
            "select_state or prove_relation_path", "prove_relation_path")
        return self.backend.complete(replace(request, payload=payload,
            instruction=request.instruction + "\n" + instruction))


def install_quality_repair(adapter, descriptor, *, enable_operands=False):
    """Install after the existing 039 runtime and delivery stack are assembled."""
    policy_receipt = restore_declared_policy(adapter, descriptor)
    memory = adapter.memory
    if getattr(memory, "_delta_quality_repair_installed", False):
        return policy_receipt
    original = memory._prove_relation_tool
    relation = adapter.stage("relation_proof")
    operands = operand_module(adapter) if enable_operands else None

    def guarded(self, question, args, admitted_evidence, verified_proofs, **limits):
        if operands is not None and "operands" in args:
            bindings = operands.bind_operands(args["operands"], admitted_evidence)
            scoped = operands.local_memory(self, question, bindings, tuple(admitted_evidence.values()))
            validate_relation_anchor(relation, scoped.claim_graph, question, args,
                                     self.config.relation_proof_config())
            return operands.execute(self, "_prove_relation_tool", question, args,
                                    admitted_evidence, verified_proofs, **limits)
        validate_relation_anchor(relation, self.claim_graph, question, args,
                                 self.config.relation_proof_config())
        return original(question, args, admitted_evidence, verified_proofs, **limits)

    memory._prove_relation_tool = MethodType(guarded, memory)
    if operands is not None:
        original_verify = memory._verify_verified_proof
        def verify(self, proof, question, proofs, evidence):
            if "query_local" in proof.audit:
                try:
                    return operands.verify(self, proof, question, proofs, evidence)
                except (ValueError, KeyError, TypeError):
                    return False
            return original_verify(proof, question, proofs, evidence)
        memory._verify_verified_proof = MethodType(verify, memory)
        memory.backend = OperandInstructionBackend(memory.backend, operands)
    memory._delta_quality_repair_installed = True
    return policy_receipt
