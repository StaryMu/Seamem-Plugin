"""Injected boundaries with opaque payloads and separated scoring inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

from .canonical import canonical_json_bytes, canonical_sha256, require_identifier


JsonObject = Mapping[str, Any]


class AdapterError(RuntimeError):
    """An injected adapter violated its local contract."""


class ProviderError(RuntimeError):
    """An injected provider failed without a timeout."""


def _validate_payload(value: object, *, field_name: str) -> None:
    if not isinstance(value, Mapping):
        raise AdapterError(f"{field_name} must be a JSON object")
    try:
        canonical_json_bytes(value)
    except (TypeError, ValueError) as error:
        raise AdapterError(f"{field_name} must be canonical-JSON compatible") from error


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    case_id: str
    subject_payload: JsonObject
    metric_payload: JsonObject

    def __post_init__(self) -> None:
        require_identifier(self.case_id, field="case_id")
        if self.subject_payload is self.metric_payload:
            raise AdapterError("subject and metric payloads must be separate objects")
        _validate_payload(self.subject_payload, field_name="subject_payload")
        _validate_payload(self.metric_payload, field_name="metric_payload")

    def for_subject(self) -> "SubjectInput":
        return SubjectInput(self.case_id, self.subject_payload)


@dataclass(frozen=True, slots=True)
class SubjectInput:
    case_id: str
    payload: JsonObject

    def __post_init__(self) -> None:
        require_identifier(self.case_id, field="subject_input.case_id")
        _validate_payload(self.payload, field_name="subject_input.payload")


@dataclass(frozen=True, slots=True)
class SubjectResult:
    payload: JsonObject
    metadata: JsonObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_payload(self.payload, field_name="subject_result.payload")
        _validate_payload(self.metadata, field_name="subject_result.metadata")

    @property
    def digest(self) -> str:
        return canonical_sha256({"payload": self.payload, "metadata": self.metadata})


@dataclass(frozen=True, slots=True)
class MetricResult:
    values: JsonObject

    def __post_init__(self) -> None:
        _validate_payload(self.values, field_name="metric_result.values")

    @property
    def digest(self) -> str:
        return canonical_sha256(self.values)


@runtime_checkable
class ProviderBackend(Protocol):
    identity: str

    def invoke(self, operation: str, request: JsonObject) -> JsonObject: ...


@runtime_checkable
class DatasetAdapter(Protocol):
    identity: str

    def materialize(self, case_id: str) -> EvaluationCase: ...


@runtime_checkable
class SubjectAdapter(Protocol):
    identity: str

    def execute(self, subject_input: SubjectInput, backend: ProviderBackend) -> SubjectResult: ...


@runtime_checkable
class MetricAdapter(Protocol):
    identity: str

    def evaluate(self, evaluation_case: EvaluationCase, result: SubjectResult) -> MetricResult: ...
