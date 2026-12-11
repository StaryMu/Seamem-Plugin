"""Write-once JSON artifacts with portable hash bindings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .canonical import (
    canonical_json_bytes,
    raw_sha256,
    reject_forbidden_keys,
    require_sha256,
)


def _normalized_relative_path(relative_path: str) -> str:
    if type(relative_path) is not str or not relative_path:
        raise ValueError("artifact relative path must be non-empty")
    candidate = Path(relative_path)
    if candidate.is_absolute() or candidate.drive or any(
        part in ("", ".", "..") for part in candidate.parts
    ):
        raise ValueError("artifact path must be a normalized relative path")
    return candidate.as_posix()


def safe_artifact_path(root: Path, relative_path: str) -> Path:
    root = Path(root).resolve()
    normalized = _normalized_relative_path(relative_path)
    candidate = (root / Path(normalized)).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError("artifact path escapes its declared root") from error
    return candidate


@dataclass(frozen=True, slots=True)
class ArtifactBinding:
    path: str
    sha256: str
    bytes: int
    row_count: int | None

    def __post_init__(self) -> None:
        normalized = _normalized_relative_path(self.path)
        if normalized != self.path:
            raise ValueError("artifact binding path must use normalized separators")
        require_sha256(self.sha256, field="artifact_sha256")
        if type(self.bytes) is not int or self.bytes < 0:
            raise ValueError("artifact bytes must be a non-negative integer")
        if self.row_count is not None and (
            type(self.row_count) is not int or self.row_count < 0
        ):
            raise ValueError("artifact row_count must be null or a non-negative integer")


def write_json_exclusive(
    root: Path,
    relative_path: str,
    payload: Mapping[str, object],
    *,
    allowed_fields: frozenset[str],
    forbidden_fields: frozenset[str],
    row_count: int | None = None,
) -> ArtifactBinding:
    if not isinstance(payload, Mapping) or set(payload) != set(allowed_fields):
        raise ValueError("artifact has missing or unexpected top-level fields")
    reject_forbidden_keys(payload, forbidden_fields, context="artifact")
    if row_count is not None and (type(row_count) is not int or row_count < 0):
        raise ValueError("row_count must be null or a non-negative exact integer")
    normalized = _normalized_relative_path(relative_path)
    path = safe_artifact_path(root, normalized)
    encoded = canonical_json_bytes(dict(payload))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    return ArtifactBinding(normalized, raw_sha256(encoded), len(encoded), row_count)


def verify_artifact_index(root: Path, bindings: tuple[ArtifactBinding, ...]) -> None:
    paths = [binding.path for binding in bindings]
    if paths != sorted(paths) or len(set(paths)) != len(paths):
        raise RuntimeError("artifact index must be unique and lexically sorted")
    for binding in bindings:
        raw = safe_artifact_path(root, binding.path).read_bytes()
        if len(raw) != binding.bytes or raw_sha256(raw) != binding.sha256:
            raise RuntimeError("artifact bytes differ from their index binding")
