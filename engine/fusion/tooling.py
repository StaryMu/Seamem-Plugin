"""Dynamic tool registry used by the common obligation loop."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

from .contracts import ToolResult


@dataclass(frozen=True)
class ToolSpec:
    name: str
    purpose: str
    args_schema: Mapping[str, object]
    operators: tuple[str, ...] = ()
    prerequisite_operators: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (not isinstance(self.name, str) or not self.name.strip()
                or not isinstance(self.purpose, str) or not self.purpose.strip()
                or not isinstance(self.args_schema, Mapping)
                or not isinstance(self.operators, tuple)
                or any(not isinstance(value, str) or not value.strip()
                       for value in self.operators)
                or len(set(self.operators)) != len(self.operators)):
            raise ValueError("tool specification requires name, purpose and argument schema")
        if (not isinstance(self.prerequisite_operators, tuple)
                or any(not isinstance(x, str) or not x.strip() for x in self.prerequisite_operators)):
            raise ValueError('tool prerequisites must be operator names')


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, Callable[[Mapping[str, object]], ToolResult]] = {}

    def register(self, spec: ToolSpec,
                 handler: Callable[[Mapping[str, object]], ToolResult]) -> None:
        if spec.name in self._specs or not callable(handler):
            raise ValueError("duplicate tool or invalid handler")
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    @property
    def specs(self) -> Mapping[str, ToolSpec]:
        return MappingProxyType(dict(self._specs))

    def names_for_operators(
        self, required_operators: Sequence[str] | None = None,
    ) -> tuple[str, ...]:
        """Return general tools plus tools that can fill a required operator.

        ``None`` preserves the unfiltered registry for the legacy controller and
        for the first progressive round before a question contract is locked.
        An empty sequence deliberately hides operator-bound tools: a direct
        evidence obligation should not spend rounds on unrelated transformations.
        """
        if required_operators is None:
            return self.names
        if (isinstance(required_operators, (str, bytes))
                or any(not isinstance(value, str) or not value.strip()
                       for value in required_operators)):
            raise ValueError("required operators must be a sequence of names")
        required = set(required_operators)
        # Preparatory operations remain callable even if the answer contract
        # does not name them. Permission is not a new completion requirement.
        while True:
            expanded = required | {operator for spec in self._specs.values()
                                   if required.intersection(spec.operators)
                                   for operator in spec.prerequisite_operators}
            if expanded == required:
                break
            required = expanded
        return tuple(
            name for name, spec in self._specs.items()
            if not spec.operators or required.intersection(spec.operators)
        )

    def describe(
        self, names: Sequence[str] | None = None,
    ) -> tuple[Mapping[str, object], ...]:
        selected = self.names if names is None else tuple(names)
        if any(name not in self._specs for name in selected):
            raise ValueError("tool description requested an unknown tool")
        return tuple(asdict(self._specs[name]) for name in selected)

    def invoke(self, name: object, args: Mapping[str, object]) -> ToolResult:
        if not isinstance(name, str) or name not in self._handlers:
            return ToolResult(unresolved=(str(name),), reason="tool_unavailable")
        if not isinstance(args, Mapping):
            return ToolResult(unresolved=("tool args must be an object",),
                              reason="invalid_tool_request")
        return self._handlers[name](args)
