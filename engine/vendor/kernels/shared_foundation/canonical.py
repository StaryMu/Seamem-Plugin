"""Canonical JSON, identities, and closed-schema validation."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from hashlib import sha256
import json
import re
from typing import Any, Mapping


SHA256_RE = re.compile(r"[0-9a-f]{64}")
GIT_OID_RE = re.compile(r"[0-9a-f]{40}")


def _plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("canonical JSON object keys must be exact strings")
            result[key] = _plain(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """Return sorted compact UTF-8 JSON without a trailing newline."""

    return json.dumps(
        _plain(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return sha256(canonical_json_bytes(value)).hexdigest()


def raw_sha256(value: bytes) -> str:
    if type(value) is not bytes:
        raise ValueError("raw hash input must be exact bytes")
    return sha256(value).hexdigest()


def require_identifier(value: object, *, field: str) -> str:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{field} must be a non-empty canonical string")
    if any(character.isspace() for character in value):
        raise ValueError(f"{field} may not contain whitespace")
    return value


def require_sha256(value: object, *, field: str) -> str:
    if type(value) is not str or SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{field} must be lowercase SHA-256")
    return value


def require_git_oid(value: object, *, field: str) -> str:
    if type(value) is not str or GIT_OID_RE.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase 40-hex Git object id")
    return value


def require_exact_keys(
    value: Mapping[str, Any], expected: set[str] | frozenset[str], *, context: str
) -> None:
    if not isinstance(value, Mapping) or set(value) != set(expected):
        raise ValueError(f"{context} has missing or unexpected fields")


def reject_forbidden_keys(value: object, forbidden: frozenset[str], *, context: str) -> None:
    normalized: set[str] = set()
    for key in forbidden:
        if type(key) is not str or not key:
            raise ValueError("forbidden field names must be non-empty exact strings")
        normalized.add(key.casefold())

    def visit(current: object) -> None:
        if isinstance(current, Mapping):
            for key, nested in current.items():
                if type(key) is not str:
                    raise ValueError(f"{context} contains a non-string key")
                if key.casefold() in normalized:
                    raise ValueError(f"{context} contains forbidden field {key}")
                visit(nested)
        elif isinstance(current, (list, tuple)):
            for nested in current:
                visit(nested)

    visit(value)
