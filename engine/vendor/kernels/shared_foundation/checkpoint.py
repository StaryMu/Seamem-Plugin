"""Namespace-bound terminal checkpoints with atomic JSON replacement."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import Any, Mapping
from uuid import uuid4

from .canonical import (
    canonical_json_bytes,
    canonical_sha256,
    require_exact_keys,
    require_identifier,
)


CHECKPOINT_SCHEMA_ID = "seamem_shared_terminal_checkpoint_v1"


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _copy_payload(value: Mapping[str, Any]) -> Mapping[str, Any]:
    encoded = canonical_json_bytes(value)
    decoded = json.loads(encoded.decode("utf-8"))
    return _freeze_json(decoded)


@dataclass(frozen=True, slots=True)
class TerminalRecord:
    record_id: str
    status: str
    payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        require_identifier(self.record_id, field="terminal.record_id")
        require_identifier(self.status, field="terminal.status")
        if not isinstance(self.payload, Mapping):
            raise ValueError("terminal.payload must be a JSON object")
        object.__setattr__(self, "payload", _copy_payload(self.payload))

    def as_payload(self) -> dict[str, object]:
        return {"record_id": self.record_id, "status": self.status, "payload": self.payload}


@dataclass(frozen=True, slots=True)
class CheckpointState:
    schema_id: str
    namespace_id: str
    terminal_statuses: tuple[str, ...]
    records: tuple[TerminalRecord, ...] = ()

    def __post_init__(self) -> None:
        if self.schema_id != CHECKPOINT_SCHEMA_ID:
            raise ValueError("checkpoint schema identity mismatch")
        require_identifier(self.namespace_id, field="checkpoint.namespace_id")
        if not self.terminal_statuses:
            raise ValueError("checkpoint requires at least one terminal status")
        for status in self.terminal_statuses:
            require_identifier(status, field="checkpoint.terminal_status")
        if tuple(sorted(set(self.terminal_statuses))) != self.terminal_statuses:
            raise ValueError("checkpoint terminal statuses must be unique and sorted")
        record_ids = tuple(record.record_id for record in self.records)
        if len(record_ids) != len(set(record_ids)):
            raise ValueError("a checkpoint may contain only one terminal record per identity")
        if tuple(sorted(record_ids)) != record_ids:
            raise ValueError("checkpoint records must be sorted by identity")
        if any(record.status not in self.terminal_statuses for record in self.records):
            raise ValueError("checkpoint record has a status outside its terminal vocabulary")

    @property
    def by_record_id(self) -> Mapping[str, TerminalRecord]:
        return {record.record_id: record for record in self.records}

    @property
    def digest(self) -> str:
        return canonical_sha256(self.as_payload())

    def as_payload(self) -> dict[str, object]:
        return {
            "schema_id": self.schema_id,
            "namespace_id": self.namespace_id,
            "terminal_statuses": self.terminal_statuses,
            "records": tuple(record.as_payload() for record in self.records),
        }


class JsonCheckpointStore:
    def __init__(
        self,
        path: Path,
        *,
        namespace_id: str,
        terminal_statuses: frozenset[str],
    ):
        self.path = Path(path)
        self.namespace_id = require_identifier(namespace_id, field="namespace_id")
        if not isinstance(terminal_statuses, frozenset) or not terminal_statuses:
            raise ValueError("terminal_statuses must be a non-empty frozenset")
        normalized = tuple(sorted(terminal_statuses))
        for status in normalized:
            require_identifier(status, field="terminal_status")
        self.terminal_statuses = normalized
        self._lock = RLock()

    def _empty(self) -> CheckpointState:
        return CheckpointState(
            CHECKPOINT_SCHEMA_ID,
            self.namespace_id,
            self.terminal_statuses,
        )

    def load(self) -> CheckpointState:
        with self._lock:
            if not self.path.exists():
                return self._empty()
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, Mapping):
                raise ValueError("checkpoint root must be a JSON object")
            require_exact_keys(
                raw,
                {"schema_id", "namespace_id", "terminal_statuses", "records"},
                context="checkpoint",
            )
            if not isinstance(raw["terminal_statuses"], list):
                raise ValueError("checkpoint terminal statuses must be a JSON list")
            if not isinstance(raw["records"], list):
                raise ValueError("checkpoint records must be a JSON list")
            records: list[TerminalRecord] = []
            for item in raw["records"]:
                if not isinstance(item, Mapping):
                    raise ValueError("checkpoint record must be a JSON object")
                require_exact_keys(
                    item,
                    {"record_id", "status", "payload"},
                    context="checkpoint record",
                )
                records.append(TerminalRecord(item["record_id"], item["status"], item["payload"]))
            state = CheckpointState(
                schema_id=raw["schema_id"],
                namespace_id=raw["namespace_id"],
                terminal_statuses=tuple(raw["terminal_statuses"]),
                records=tuple(records),
            )
            if state.namespace_id != self.namespace_id:
                raise ValueError("checkpoint namespace identity mismatch")
            if state.terminal_statuses != self.terminal_statuses:
                raise ValueError("checkpoint terminal vocabulary mismatch")
            return state

    def append(self, record: TerminalRecord) -> CheckpointState:
        if not isinstance(record, TerminalRecord):
            raise ValueError("checkpoint append requires a TerminalRecord")
        if record.status not in self.terminal_statuses:
            raise ValueError("record status is not terminal for this checkpoint")
        with self._lock:
            state = self.load()
            existing = state.by_record_id.get(record.record_id)
            if existing is not None:
                if existing != record:
                    raise ValueError("terminal record may not be overwritten")
                return state
            next_state = CheckpointState(
                state.schema_id,
                state.namespace_id,
                state.terminal_statuses,
                tuple(sorted((*state.records, record), key=lambda item: item.record_id)),
            )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.{uuid4().hex}.tmp")
            try:
                with temporary.open("xb") as stream:
                    stream.write(canonical_json_bytes(next_state.as_payload()))
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.path)
            finally:
                if temporary.exists():
                    temporary.unlink()
            return next_state
