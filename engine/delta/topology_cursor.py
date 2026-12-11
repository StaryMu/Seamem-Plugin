"""Topology-scoped Planner views on top of retrieval-window-008.

The host still retains every evidence body.  The first and final views remain
global.  Between them, an obligation works inside a small set of Owner nodes.
Only an admitted Family edge may add another Owner to that set.  If a new or
required witness has no such path, the adapter sends the original full request
and records a bypass instead of hiding evidence.

This adapter controls repeated model delivery only.  It does not change ingest,
Owner routing, evidence ranking, settlement, or the model-call count by itself.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import replace

from .backend import canonical
from .controller import BODY_FIELDS, evidence_key
from .periodic_planner import PeriodicPlannerBackend, _required_refs


TOPOLOGY_INSTRUCTION = (
    "\nThis calibration view is bounded by the host's persisted Owner topology. "
    "It includes the active Owner working set and exact current witnesses. The "
    "host retains every omitted body. Cross-Owner additions require an admitted "
    "Family edge; otherwise the host restores the global evidence view."
)


def _owner_id(row):
    if not isinstance(row, Mapping):
        return None
    value = row.get("owner_id")
    return value if isinstance(value, str) and value else None


def _family_links(edges: Iterable[object]):
    """Return Owner adjacency and the Family ids that authorize each hop."""
    links = defaultdict(lambda: defaultdict(set))
    for edge in edges:
        if isinstance(edge, Mapping):
            owners = edge.get("owner_ids", ())
            family_id = edge.get("family_id")
        else:
            owners = getattr(edge, "owner_ids", ())
            family_id = getattr(edge, "family_id", None)
        owners = tuple(dict.fromkeys(
            owner for owner in owners
            if isinstance(owner, str) and owner
        ))
        if len(owners) < 2:
            continue
        for left in owners:
            for right in owners:
                if left != right:
                    links[left][right].add(str(family_id or "family:unlabelled"))
    return {
        left: {right: tuple(sorted(ids)) for right, ids in rights.items()}
        for left, rights in links.items()
    }


class TopologyCursorPlannerBackend(PeriodicPlannerBackend):
    """Use Owner/Family topology to bound repeated ordinary Planner views."""

    def __init__(self, backend, *, family_edges=(), max_seed_owners=4,
                 global_review_every=3, **kwargs):
        if type(max_seed_owners) is not int or max_seed_owners < 1:
            raise ValueError("max_seed_owners must be a positive integer")
        if type(global_review_every) is not int or global_review_every < 2:
            raise ValueError("global_review_every must be at least two")
        super().__init__(backend, **kwargs)
        self.max_seed_owners = max_seed_owners
        self.global_review_every = global_review_every
        self.family_links = _family_links(family_edges)
        self.active_owners = set()
        self.cursor_rows = {}
        self.scope_opportunities = 0
        self.family_expansions = []

    def _receipt(self, event, **fields):
        self.receipt({
            "event": event,
            "ordinary_count": self.ordinary_count,
            "active_owner_count": len(self.active_owners),
            **fields,
        })

    def _seed(self, rows):
        ordered = []
        for row in rows:
            owner = _owner_id(row)
            if owner and owner not in ordered:
                ordered.append(owner)
            if len(ordered) >= self.max_seed_owners:
                break
        self.active_owners.update(ordered)
        self._receipt(
            "topology_cursor_seeded",
            seed_owner_ids=ordered,
            available_owner_count=len({
                owner for owner in map(_owner_id, rows) if owner
            }),
        )

    def _expand(self, owner):
        if owner in self.active_owners:
            return True
        paths = []
        for source in sorted(self.active_owners):
            family_ids = self.family_links.get(source, {}).get(owner)
            if family_ids:
                paths.append((source, family_ids))
        if not paths:
            return False
        source, family_ids = paths[0]
        self.active_owners.add(owner)
        expansion = {
            "from_owner_id": source,
            "to_owner_id": owner,
            "family_ids": list(family_ids),
        }
        self.family_expansions.append(expansion)
        self._receipt("topology_cursor_family_expanded", **expansion)
        return True

    def _full_bypass(self, request, reason, **fields):
        self._receipt("topology_cursor_bypass", reason=reason, **fields)
        return request, "full", "topology_bypass:" + reason

    def prepare(self, request):
        payload = request.payload
        ordinary = (
            request.stage == "plan" and
            payload.get("control_phase") != "settle"
        )
        rows = payload.get("candidate_evidence") if ordinary else None
        schema_ok = (
            isinstance(rows, (list, tuple)) and
            all(isinstance(row, Mapping) for row in rows)
        )
        current = ({evidence_key(row): canonical(row) for row in rows}
                   if schema_ok else {})
        changed_keys = ({key for key, value in current.items()
                         if self.cursor_rows.get(key) != value}
                        if schema_ok else set())

        outgoing, mode, reason = super().prepare(request)
        if not ordinary or not schema_ok:
            return outgoing, mode, reason

        if not self.active_owners:
            self._seed(rows)
        self.cursor_rows = current

        # The 008 delta views already avoid cumulative delivery.  This cursor
        # only changes requests that 008 would otherwise send in full.
        if mode != "full" or reason not in {"periodic", "awaiting_prior_support"}:
            return outgoing, mode, reason

        self.scope_opportunities += 1
        if self.scope_opportunities % self.global_review_every == 0:
            return self._full_bypass(
                request,
                "scheduled_global_review",
                scope_opportunity=self.scope_opportunities,
            )

        by_key = {evidence_key(row): row for row in rows}
        changed_rows = [by_key[key] for key in changed_keys if key in by_key]
        changed_owners = {_owner_id(row) for row in changed_rows}
        if None in changed_owners:
            return self._full_bypass(
                request, "changed_evidence_without_owner",
                changed_evidence=len(changed_rows),
            )

        unlicensed = sorted(
            owner for owner in changed_owners
            if owner not in self.active_owners and not self._expand(owner)
        )
        if unlicensed:
            return self._full_bypass(
                request,
                "new_owner_without_family_edge",
                unlicensed_owner_ids=unlicensed,
            )

        required_keys = {evidence_key(ref) for ref in _required_refs(payload)}
        missing_required = sorted(key for key in required_keys if key not in by_key)
        if missing_required:
            return self._full_bypass(
                request,
                "required_witness_not_addressable",
                missing_required_count=len(missing_required),
            )
        required_owners = {_owner_id(by_key[key]) for key in required_keys}
        if None in required_owners:
            return self._full_bypass(
                request,
                "required_witness_without_owner",
                required_evidence=len(required_keys),
            )
        unlicensed_required = sorted(
            owner for owner in required_owners
            if owner not in self.active_owners and not self._expand(owner)
        )
        if unlicensed_required:
            return self._full_bypass(
                request,
                "required_owner_without_family_edge",
                unlicensed_owner_ids=unlicensed_required,
            )

        selected = {
            evidence_key(row) for row in rows
            if _owner_id(row) in self.active_owners
        } | required_keys | changed_keys
        scoped_payload = deepcopy(payload)
        for field in BODY_FIELDS:
            field_rows = scoped_payload.get(field)
            if not isinstance(field_rows, (list, tuple)):
                continue
            filtered = [row for row in field_rows
                        if evidence_key(row) in selected]
            scoped_payload[field] = (
                tuple(filtered) if isinstance(field_rows, tuple) else filtered
            )
        scoped = replace(
            request,
            payload=scoped_payload,
            instruction=request.instruction + TOPOLOGY_INSTRUCTION,
        )
        full_tokens = self.tokens(request)
        scoped_tokens = self.tokens(scoped)
        if scoped_tokens >= full_tokens:
            return self._full_bypass(
                request,
                "wire_not_smaller",
                full_tokens=full_tokens,
                scoped_tokens=scoped_tokens,
            )
        self._receipt(
            "topology_cursor_scoped",
            prior_reason=reason,
            scope_opportunity=self.scope_opportunities,
            available_evidence=len(rows),
            delivered_evidence=len(scoped_payload.get("candidate_evidence", ())),
            changed_evidence=len(changed_keys),
            required_evidence=len(required_keys),
            full_tokens=full_tokens,
            scoped_tokens=scoped_tokens,
        )
        return scoped, "topology", "topology_owner_scope:" + reason

