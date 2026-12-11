"""Locked, evaluation-only dataset adapter for the AR-P001 census.

This module reads one already-present MemoryAgentBench parquet snapshot.  It
does not download data, call a provider, or expose benchmark metadata to an AR
expert request.  Raw questions, references, and query-side oracle metadata are
held only in the evaluation-side records used by :mod:`ar_p001_profile`.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from typing import Mapping

import pyarrow.parquet as parquet

from shared_foundation.canonical import canonical_sha256, require_sha256

from .contracts import SourceDeclaredMetadata
from .longmem_source_structure import parse_longmem_source_declared_metadata


DATASET_NAME = "ai-hyz/MemoryAgentBench"
DATASET_REVISION = "7ea066982b140a19337e17e60d45d4076e042faf"
DATASET_SPLIT = "Accurate_Retrieval"
DATA_FILE_NAME = "Accurate_Retrieval-00000-of-00001.parquet"
DATA_FILE_SHA256 = "56c3cd80fb6731a3e53cd1a6be3148f54df60ff2d290ee50e28f8acebf9655c1"
MICROSET_SALT = "seamem-ar-p001-outcome-blind-microset-v1"

# Only the already-tested snapshot-reading pattern is admitted from e010.  No
# e010 mechanism, membership, score, or runtime import is used here.
ADMITTED_ADAPTER_COMMIT = "13351255e7588451eeb36a03e73a96ece9b757e0"
ADMITTED_ADAPTER_PATH = (
    "benchmark/seamem/v2/evaluations/e010/"
    "mab_207_formal_candidate_r5/dataset.py"
)
ADMITTED_ADAPTER_BLOB_OID = (
    "09f2fa4966118326c6fdc26ff2ce7aba0d03dc7d"
)


@dataclass(frozen=True, slots=True)
class ARSourceSpec:
    task: str
    source: str
    context_count: int
    query_count: int
    microset_count: int = 8


SOURCE_SPECS = (
    ARSourceSpec("QA1", "ruler_qa1_197K", 1, 100),
    ARSourceSpec("QA2", "ruler_qa2_421K", 1, 100),
    ARSourceSpec("LongMemEval", "longmemeval_s*", 5, 300),
    ARSourceSpec("EventQA", "eventqa_full", 5, 500),
)
SPEC_BY_SOURCE = {row.source: row for row in SOURCE_SPECS}
SPEC_BY_TASK = {row.task: row for row in SOURCE_SPECS}


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _nonempty_string(value: object, *, field: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _exact_list(value: object, *, field: str, length: int) -> list[object]:
    if type(value) is not list or len(value) != length:
        raise ValueError(f"{field} must contain exactly {length} rows")
    return value


@dataclass(frozen=True, slots=True)
class ARQueryIdentity:
    task: str
    source: str
    context_index: int
    query_index: int
    qa_pair_id: str
    context_sha256: str
    identity_sha256: str
    selection_rank_sha256: str

    @classmethod
    def build(
        cls,
        *,
        spec: ARSourceSpec,
        context_index: int,
        query_index: int,
        qa_pair_id: str,
        context_sha256: str,
    ) -> "ARQueryIdentity":
        seed = {
            "dataset_revision": DATASET_REVISION,
            "split": DATASET_SPLIT,
            "task": spec.task,
            "source": spec.source,
            "context_index": context_index,
            "query_index": query_index,
            "qa_pair_id": qa_pair_id,
            "context_sha256": context_sha256,
        }
        identity_sha256 = canonical_sha256(seed)
        return cls(
            task=spec.task,
            source=spec.source,
            context_index=context_index,
            query_index=query_index,
            qa_pair_id=qa_pair_id,
            context_sha256=context_sha256,
            identity_sha256=identity_sha256,
            selection_rank_sha256=canonical_sha256(
                {"salt": MICROSET_SALT, "identity_sha256": identity_sha256}
            ),
        )

    def __post_init__(self) -> None:
        spec = SPEC_BY_SOURCE.get(self.source)
        if spec is None or self.task != spec.task:
            raise ValueError("AR query identity has an unknown task/source pair")
        if self.context_index < 0 or self.query_index < 0:
            raise ValueError("AR query identity ordinals must be non-negative")
        _nonempty_string(self.qa_pair_id, field="qa_pair_id")
        require_sha256(self.context_sha256, field="context_sha256")
        require_sha256(self.identity_sha256, field="identity_sha256")
        require_sha256(self.selection_rank_sha256, field="selection_rank_sha256")

    def public_manifest_row(self) -> dict[str, object]:
        """Return identity-only fields; no query, reference, or oracle text."""

        return {
            "task": self.task,
            "source": self.source,
            "context_index": self.context_index,
            "query_index": self.query_index,
            "qa_pair_id_sha256": canonical_sha256(self.qa_pair_id),
            "context_sha256": self.context_sha256,
            "identity_sha256": self.identity_sha256,
            "selection_rank_sha256": self.selection_rank_sha256,
        }


@dataclass(frozen=True, slots=True)
class ARQueryRecord:
    """Evaluation-only materialization for one query.

    The raw fields in this object must never be serialized into P001 artifacts
    or passed to ``RawSpanSubstrateBuilder``.
    """

    identity: ARQueryIdentity
    question: str
    reference_answers: tuple[str, ...]
    question_type: str | None
    question_date: str | None
    haystack_sessions: object | None
    previous_event: str | None

    def __post_init__(self) -> None:
        _nonempty_string(self.question, field="question")
        if not self.reference_answers or any(
            type(value) is not str or not value.strip()
            for value in self.reference_answers
        ):
            raise ValueError("reference answers must be non-empty strings")
        if self.question_type is not None:
            _nonempty_string(self.question_type, field="question_type")
        if self.question_date is not None:
            _nonempty_string(self.question_date, field="question_date")
        if self.previous_event is not None:
            _nonempty_string(self.previous_event, field="previous_event")


@dataclass(frozen=True, slots=True)
class ARContextRecord:
    spec: ARSourceSpec
    context_index: int
    context: str
    context_sha256: str
    queries: tuple[ARQueryRecord, ...]
    source_declared_metadata: SourceDeclaredMetadata = SourceDeclaredMetadata()

    def __post_init__(self) -> None:
        _nonempty_string(self.context, field="context")
        require_sha256(self.context_sha256, field="context_sha256")
        if sha256(self.context.encode("utf-8")).hexdigest() != self.context_sha256:
            raise ValueError("context hash does not bind the exact context")
        if not self.queries:
            raise ValueError("AR context requires queries")
        for index, query in enumerate(self.queries):
            identity = query.identity
            if (
                identity.task != self.spec.task
                or identity.source != self.spec.source
                or identity.context_index != self.context_index
                or identity.query_index != index
                or identity.context_sha256 != self.context_sha256
            ):
                raise ValueError("query identity does not bind its AR context")


class ARDatasetSnapshot:
    """Read and validate the locked four-task, 12-context, 1000-query census."""

    def __init__(self, root: Path | None = None) -> None:
        if root is None:
            profile = os.environ.get("USERPROFILE")
            if not profile:
                raise FileNotFoundError("USERPROFILE is required")
            root = (
                Path(profile)
                / ".cache"
                / "huggingface"
                / "hub"
                / "datasets--ai-hyz--MemoryAgentBench"
                / "snapshots"
                / DATASET_REVISION
            )
        self.root = Path(root).resolve()
        self.data_path = self.root / "data" / DATA_FILE_NAME
        if self.root.name != DATASET_REVISION or not self.data_path.is_file():
            raise FileNotFoundError("locked MemoryAgentBench AR snapshot is unavailable")
        observed_sha256 = _file_sha256(self.data_path)
        if observed_sha256 != DATA_FILE_SHA256:
            raise ValueError("locked MemoryAgentBench AR parquet hash mismatch")
        self.data_file_sha256 = observed_sha256
        self._contexts: tuple[ARContextRecord, ...] | None = None

    @staticmethod
    def _source(row: Mapping[str, object]) -> str:
        metadata = row.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError("MemoryAgentBench row metadata is missing")
        return str(metadata.get("source") or "")

    @staticmethod
    def _answers(raw: object, *, query_index: int) -> tuple[str, ...]:
        values = raw if type(raw) is list else [raw]
        normalized = tuple(
            _nonempty_string(value, field=f"answers[{query_index}]")
            for value in values
        )
        if not normalized:
            raise ValueError("query reference answer list is empty")
        return normalized

    @staticmethod
    def _optional_query_value(
        metadata: Mapping[str, object],
        field: str,
        *,
        query_count: int,
        query_index: int,
    ) -> object | None:
        raw = metadata.get(field)
        if raw is None:
            return None
        return _exact_list(raw, field=f"metadata.{field}", length=query_count)[query_index]

    def _build_context(
        self,
        row: Mapping[str, object],
        *,
        spec: ARSourceSpec,
        context_index: int,
    ) -> ARContextRecord:
        context = _nonempty_string(row.get("context"), field="context")
        context_sha256 = sha256(context.encode("utf-8")).hexdigest()
        questions = row.get("questions")
        answers = row.get("answers")
        metadata = row.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError("MemoryAgentBench row metadata is missing")
        if type(questions) is not list or type(answers) is not list:
            raise ValueError("MemoryAgentBench questions or answers are missing")
        query_count = len(questions)
        if query_count != len(answers) or query_count < 1:
            raise ValueError("MemoryAgentBench query/answer cardinality mismatch")
        raw_ids = metadata.get("qa_pair_ids") or metadata.get("question_ids")
        ids = _exact_list(raw_ids, field="stable query identifiers", length=query_count)

        queries: list[ARQueryRecord] = []
        for query_index in range(query_count):
            qa_pair_id = _nonempty_string(ids[query_index], field="qa_pair_id")
            identity = ARQueryIdentity.build(
                spec=spec,
                context_index=context_index,
                query_index=query_index,
                qa_pair_id=qa_pair_id,
                context_sha256=context_sha256,
            )
            question_type = self._optional_query_value(
                metadata,
                "question_types",
                query_count=query_count,
                query_index=query_index,
            )
            question_date = self._optional_query_value(
                metadata,
                "question_dates",
                query_count=query_count,
                query_index=query_index,
            )
            previous_event = self._optional_query_value(
                metadata,
                "previous_events",
                query_count=query_count,
                query_index=query_index,
            )
            queries.append(
                ARQueryRecord(
                    identity=identity,
                    question=_nonempty_string(
                        questions[query_index], field=f"questions[{query_index}]"
                    ),
                    reference_answers=self._answers(
                        answers[query_index], query_index=query_index
                    ),
                    question_type=(
                        _nonempty_string(question_type, field="question_type")
                        if question_type is not None
                        else None
                    ),
                    question_date=(
                        _nonempty_string(question_date, field="question_date")
                        if question_date is not None
                        else None
                    ),
                    haystack_sessions=self._optional_query_value(
                        metadata,
                        "haystack_sessions",
                        query_count=query_count,
                        query_index=query_index,
                    ),
                    previous_event=(
                        _nonempty_string(previous_event, field="previous_event")
                        if previous_event is not None
                        else None
                    ),
                )
            )
        return ARContextRecord(
            spec=spec,
            context_index=context_index,
            context=context,
            context_sha256=context_sha256,
            queries=tuple(queries),
            source_declared_metadata=(
                parse_longmem_source_declared_metadata(context)
                if spec.source == "longmemeval_s*"
                else SourceDeclaredMetadata()
            ),
        )

    def contexts(self) -> tuple[ARContextRecord, ...]:
        if self._contexts is not None:
            return self._contexts
        rows = parquet.read_table(self.data_path).to_pylist()
        rows_by_source: dict[str, list[Mapping[str, object]]] = {
            spec.source: [] for spec in SOURCE_SPECS
        }
        for row in rows:
            if not isinstance(row, Mapping):
                raise ValueError("MemoryAgentBench parquet yielded a non-mapping row")
            source = self._source(row)
            if source in rows_by_source:
                rows_by_source[source].append(row)

        contexts: list[ARContextRecord] = []
        for spec in SOURCE_SPECS:
            source_rows = rows_by_source[spec.source]
            if len(source_rows) != spec.context_count:
                raise ValueError(f"{spec.task} context census mismatch")
            built = tuple(
                self._build_context(row, spec=spec, context_index=context_index)
                for context_index, row in enumerate(source_rows)
            )
            if sum(len(context.queries) for context in built) != spec.query_count:
                raise ValueError(f"{spec.task} query census mismatch")
            contexts.extend(built)

        identities = [
            query.identity.identity_sha256
            for context in contexts
            for query in context.queries
        ]
        if (
            len(contexts) != 12
            or len(identities) != 1000
            or len(set(identities)) != len(identities)
        ):
            raise ValueError("AR-P001 full identity census mismatch")
        self._contexts = tuple(contexts)
        return self._contexts

    def queries(self) -> tuple[ARQueryRecord, ...]:
        return tuple(
            query for context in self.contexts() for query in context.queries
        )
