"""Bounded, source-injected residual proposal and repair control."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from types import MappingProxyType
from typing import Any, Mapping, Protocol, runtime_checkable

from .canonical import (
    canonical_json_bytes,
    canonical_sha256,
    reject_forbidden_keys,
    require_identifier,
    require_sha256,
)


RESIDUAL_REQUEST_SCHEMA_ID = "seamem_shared_residual_request_v1"
RESIDUAL_STOP_REASONS = frozenset(
    {
        "attempt_limit",
        "converged",
        "no_residual",
        "protocol_retry_exhausted",
        "residual_cycle",
        "round_limit",
    }
)
RESIDUAL_ATTEMPT_STATUSES = frozenset({"accepted", "retryable_rejected"})


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _copy_payload(value: Mapping[str, Any], *, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a JSON object")
    try:
        encoded = canonical_json_bytes(value)
        decoded = json.loads(encoded.decode("utf-8"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must be canonical-JSON compatible") from error
    return _freeze_json(decoded)


def _codes(values: tuple[str, ...], *, field_name: str, allow_empty: bool) -> tuple[str, ...]:
    if type(values) is not tuple:
        raise ValueError(f"{field_name} must be an exact tuple")
    if not values and not allow_empty:
        raise ValueError(f"{field_name} must not be empty")
    for value in values:
        require_identifier(value, field=field_name)
    if tuple(sorted(set(values))) != values:
        raise ValueError(f"{field_name} must be unique and sorted")
    return values


@dataclass(frozen=True, slots=True)
class ResidualRepairLimits:
    max_rounds: int = 2
    max_protocol_retries_per_round: int = 1
    max_total_attempts: int = 4

    def __post_init__(self) -> None:
        if type(self.max_rounds) is not int or self.max_rounds < 1:
            raise ValueError("max_rounds must be a positive exact integer")
        if (
            type(self.max_protocol_retries_per_round) is not int
            or self.max_protocol_retries_per_round < 0
        ):
            raise ValueError(
                "max_protocol_retries_per_round must be a non-negative exact integer"
            )
        if type(self.max_total_attempts) is not int or self.max_total_attempts < 1:
            raise ValueError("max_total_attempts must be a positive exact integer")

    def as_payload(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ResidualPacket:
    context_sha256: str
    state_sha256: str
    round_index: int
    issue_codes: tuple[str, ...]
    payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        require_sha256(self.context_sha256, field="residual.context_sha256")
        require_sha256(self.state_sha256, field="residual.state_sha256")
        if type(self.round_index) is not int or self.round_index < 0:
            raise ValueError("residual.round_index must be a non-negative exact integer")
        _codes(self.issue_codes, field_name="residual.issue_code", allow_empty=False)
        object.__setattr__(
            self,
            "payload",
            _copy_payload(self.payload, field_name="residual.payload"),
        )

    @property
    def content_sha256(self) -> str:
        return canonical_sha256(
            {"issue_codes": self.issue_codes, "payload": self.payload}
        )

    @property
    def packet_sha256(self) -> str:
        return canonical_sha256(self.as_payload())

    def as_payload(self) -> dict[str, object]:
        return {
            "context_sha256": self.context_sha256,
            "state_sha256": self.state_sha256,
            "round_index": self.round_index,
            "issue_codes": self.issue_codes,
            "payload": self.payload,
        }


@dataclass(frozen=True, slots=True)
class ResidualRequest:
    policy_id: str
    packet: ResidualPacket
    attempt_index: int
    retry_issue_codes: tuple[str, ...] = ()
    retry_feedback: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require_identifier(self.policy_id, field="residual_request.policy_id")
        if not isinstance(self.packet, ResidualPacket):
            raise ValueError("residual_request.packet must be a ResidualPacket")
        if type(self.attempt_index) is not int or self.attempt_index < 0:
            raise ValueError(
                "residual_request.attempt_index must be a non-negative exact integer"
            )
        _codes(
            self.retry_issue_codes,
            field_name="residual_request.retry_issue_code",
            allow_empty=True,
        )
        object.__setattr__(
            self,
            "retry_feedback",
            _copy_payload(
                self.retry_feedback,
                field_name="residual_request.retry_feedback",
            ),
        )
        if self.attempt_index == 0 and (
            self.retry_issue_codes or self.retry_feedback
        ):
            raise ValueError("the first residual attempt may not contain retry feedback")
        if self.attempt_index > 0 and not self.retry_issue_codes:
            raise ValueError("a residual retry requires at least one issue code")

    @property
    def request_sha256(self) -> str:
        return canonical_sha256(self.as_payload())

    def as_payload(self) -> dict[str, object]:
        return {
            "schema_id": RESIDUAL_REQUEST_SCHEMA_ID,
            "policy_id": self.policy_id,
            "packet": self.packet.as_payload(),
            "attempt_index": self.attempt_index,
            "retry_issue_codes": self.retry_issue_codes,
            "retry_feedback": self.retry_feedback,
        }


class RetryableProposalError(ValueError):
    """A proposal failed a bounded, model-visible protocol check."""

    def __init__(
        self,
        issue_codes: tuple[str, ...],
        feedback: Mapping[str, Any],
    ) -> None:
        self.issue_codes = _codes(
            issue_codes,
            field_name="retryable_proposal.issue_code",
            allow_empty=False,
        )
        self.feedback = _copy_payload(
            feedback,
            field_name="retryable_proposal.feedback",
        )
        super().__init__("proposal failed a retryable protocol check")


@dataclass(frozen=True, slots=True)
class ResidualRoundResult:
    state_payload: Mapping[str, Any]
    accepted_delta_count: int
    rejected_delta_count: int
    next_packet: ResidualPacket | None
    diagnostic_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "state_payload",
            _copy_payload(self.state_payload, field_name="residual_result.state_payload"),
        )
        for field_name in ("accepted_delta_count", "rejected_delta_count"):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field_name} must be a non-negative exact integer")
        if self.next_packet is not None and not isinstance(
            self.next_packet, ResidualPacket
        ):
            raise ValueError("next_packet must be a ResidualPacket or None")
        _codes(
            self.diagnostic_codes,
            field_name="residual_result.diagnostic_code",
            allow_empty=True,
        )

    @property
    def state_sha256(self) -> str:
        return canonical_sha256(self.state_payload)


@dataclass(frozen=True, slots=True)
class ResidualAttemptReceipt:
    round_index: int
    attempt_index: int
    request_sha256: str
    response_sha256: str | None
    status: str
    issue_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("round_index", "attempt_index"):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field_name} must be a non-negative exact integer")
        require_sha256(self.request_sha256, field="attempt.request_sha256")
        if self.response_sha256 is not None:
            require_sha256(self.response_sha256, field="attempt.response_sha256")
        if self.status not in RESIDUAL_ATTEMPT_STATUSES:
            raise ValueError("residual attempt status is unsupported")
        _codes(
            self.issue_codes,
            field_name="attempt.issue_code",
            allow_empty=True,
        )
        if self.status == "accepted" and self.issue_codes:
            raise ValueError("an accepted residual attempt may not report issue codes")
        if self.status == "retryable_rejected" and not self.issue_codes:
            raise ValueError("a rejected residual attempt requires issue codes")

    def as_payload(self) -> dict[str, object]:
        return {
            "round_index": self.round_index,
            "attempt_index": self.attempt_index,
            "request_sha256": self.request_sha256,
            "response_sha256": self.response_sha256,
            "status": self.status,
            "issue_codes": self.issue_codes,
        }


@dataclass(frozen=True, slots=True)
class BoundedResidualRepairResult:
    policy_id: str
    source_identity: str
    compiler_identity: str
    limits: ResidualRepairLimits
    initial_state_sha256: str
    final_state_payload: Mapping[str, Any]
    completed_round_count: int
    attempts: tuple[ResidualAttemptReceipt, ...]
    stop_reason: str
    remaining_packet: ResidualPacket | None

    def __post_init__(self) -> None:
        require_identifier(self.policy_id, field="repair_result.policy_id")
        require_identifier(self.source_identity, field="repair_result.source_identity")
        require_identifier(self.compiler_identity, field="repair_result.compiler_identity")
        require_sha256(self.initial_state_sha256, field="repair_result.initial_state_sha256")
        object.__setattr__(
            self,
            "final_state_payload",
            _copy_payload(
                self.final_state_payload,
                field_name="repair_result.final_state_payload",
            ),
        )
        if type(self.completed_round_count) is not int or self.completed_round_count < 0:
            raise ValueError("completed_round_count must be a non-negative exact integer")
        if self.stop_reason not in RESIDUAL_STOP_REASONS:
            raise ValueError("residual stop reason is unsupported")
        if self.remaining_packet is not None and not isinstance(
            self.remaining_packet, ResidualPacket
        ):
            raise ValueError("remaining_packet must be a ResidualPacket or None")

    @property
    def final_state_sha256(self) -> str:
        return canonical_sha256(self.final_state_payload)

    def as_receipt(self) -> dict[str, object]:
        return {
            "policy_id": self.policy_id,
            "source_identity": self.source_identity,
            "compiler_identity": self.compiler_identity,
            "limits": self.limits.as_payload(),
            "initial_state_sha256": self.initial_state_sha256,
            "final_state_sha256": self.final_state_sha256,
            "completed_round_count": self.completed_round_count,
            "attempt_count": len(self.attempts),
            "attempts": tuple(item.as_payload() for item in self.attempts),
            "stop_reason": self.stop_reason,
            "remaining_packet_sha256": (
                self.remaining_packet.packet_sha256
                if self.remaining_packet is not None
                else None
            ),
        }


@runtime_checkable
class ResidualProposalSource(Protocol):
    identity: str

    def propose(self, request: ResidualRequest) -> Mapping[str, Any]: ...


@runtime_checkable
class ResidualDeltaCompiler(Protocol):
    identity: str

    def apply(
        self,
        state_payload: Mapping[str, Any],
        request: ResidualRequest,
        proposal: Mapping[str, Any],
    ) -> ResidualRoundResult: ...


def run_bounded_residual_repair(
    *,
    policy_id: str,
    initial_state_payload: Mapping[str, Any],
    initial_packet: ResidualPacket,
    source: ResidualProposalSource,
    compiler: ResidualDeltaCompiler,
    limits: ResidualRepairLimits = ResidualRepairLimits(),
    forbidden_request_keys: frozenset[str] = frozenset(),
) -> BoundedResidualRepairResult:
    """Run bounded delta proposals while preserving the last accepted state."""

    require_identifier(policy_id, field="policy_id")
    source_identity = require_identifier(source.identity, field="source.identity")
    compiler_identity = require_identifier(compiler.identity, field="compiler.identity")
    state_payload = _copy_payload(
        initial_state_payload,
        field_name="initial_state_payload",
    )
    initial_state_sha256 = canonical_sha256(state_payload)
    if initial_packet.state_sha256 != initial_state_sha256:
        raise ValueError("initial residual packet binds a different state")
    reject_forbidden_keys(
        initial_packet.as_payload(),
        forbidden_request_keys,
        context="initial residual request",
    )

    packet = initial_packet
    seen_content_sha256s = {packet.content_sha256}
    attempts: list[ResidualAttemptReceipt] = []
    completed_round_count = 0

    def finish(
        stop_reason: str,
        remaining_packet: ResidualPacket | None,
    ) -> BoundedResidualRepairResult:
        return BoundedResidualRepairResult(
            policy_id=policy_id,
            source_identity=source_identity,
            compiler_identity=compiler_identity,
            limits=limits,
            initial_state_sha256=initial_state_sha256,
            final_state_payload=state_payload,
            completed_round_count=completed_round_count,
            attempts=tuple(attempts),
            stop_reason=stop_reason,
            remaining_packet=remaining_packet,
        )

    while completed_round_count < limits.max_rounds:
        retry_issue_codes: tuple[str, ...] = ()
        retry_feedback: Mapping[str, Any] = MappingProxyType({})
        attempt_index = 0
        while True:
            if len(attempts) >= limits.max_total_attempts:
                return finish("attempt_limit", packet)
            request = ResidualRequest(
                policy_id=policy_id,
                packet=packet,
                attempt_index=attempt_index,
                retry_issue_codes=retry_issue_codes,
                retry_feedback=retry_feedback,
            )
            reject_forbidden_keys(
                request.as_payload(),
                forbidden_request_keys,
                context="residual request",
            )
            response = source.propose(request)
            response_sha256: str | None = None
            proposal: Mapping[str, Any] | None = None
            try:
                proposal = _copy_payload(response, field_name="residual proposal")
                response_sha256 = canonical_sha256(proposal)
            except (TypeError, ValueError):
                issue_codes = ("response_not_canonical_object",)
                feedback = MappingProxyType(
                    {"required_action": "return_a_canonical_object"}
                )
            if proposal is not None:
                try:
                    reject_forbidden_keys(
                        proposal,
                        forbidden_request_keys,
                        context="residual proposal",
                    )
                except ValueError:
                    issue_codes = ("response_contains_forbidden_field",)
                    feedback = MappingProxyType(
                        {"required_action": "omit_forbidden_fields"}
                    )
                else:
                    try:
                        outcome = compiler.apply(state_payload, request, proposal)
                    except RetryableProposalError as error:
                        issue_codes = error.issue_codes
                        feedback = error.feedback
                    else:
                        next_state_sha256 = outcome.state_sha256
                        current_state_sha256 = canonical_sha256(state_payload)
                        if (
                            outcome.accepted_delta_count == 0
                            and next_state_sha256 != current_state_sha256
                        ):
                            raise ValueError("state changed without an accepted delta")
                        if (
                            outcome.accepted_delta_count > 0
                            and next_state_sha256 == current_state_sha256
                        ):
                            raise ValueError("accepted deltas did not change the state")
                        next_packet = outcome.next_packet
                        if next_packet is None:
                            attempts.append(
                                ResidualAttemptReceipt(
                                    round_index=packet.round_index,
                                    attempt_index=attempt_index,
                                    request_sha256=request.request_sha256,
                                    response_sha256=response_sha256,
                                    status="accepted",
                                )
                            )
                            completed_round_count += 1
                            state_payload = outcome.state_payload
                            return finish(
                                (
                                    "converged"
                                    if outcome.accepted_delta_count > 0
                                    else "no_residual"
                                ),
                                None,
                            )
                        if next_packet.context_sha256 != packet.context_sha256:
                            raise ValueError(
                                "next residual packet changed context identity"
                            )
                        if next_packet.round_index != packet.round_index + 1:
                            raise ValueError(
                                "next residual packet did not advance one round"
                            )
                        if next_packet.state_sha256 != next_state_sha256:
                            raise ValueError(
                                "next residual packet binds a different state"
                            )
                        attempts.append(
                            ResidualAttemptReceipt(
                                round_index=packet.round_index,
                                attempt_index=attempt_index,
                                request_sha256=request.request_sha256,
                                response_sha256=response_sha256,
                                status="accepted",
                            )
                        )
                        completed_round_count += 1
                        state_payload = outcome.state_payload
                        if next_packet.content_sha256 in seen_content_sha256s:
                            return finish("residual_cycle", next_packet)
                        seen_content_sha256s.add(next_packet.content_sha256)
                        packet = next_packet
                        break

            attempts.append(
                ResidualAttemptReceipt(
                    round_index=packet.round_index,
                    attempt_index=attempt_index,
                    request_sha256=request.request_sha256,
                    response_sha256=response_sha256,
                    status="retryable_rejected",
                    issue_codes=issue_codes,
                )
            )
            if attempt_index >= limits.max_protocol_retries_per_round:
                return finish("protocol_retry_exhausted", packet)
            retry_issue_codes = issue_codes
            retry_feedback = feedback
            attempt_index += 1

    return finish("round_limit", packet)
