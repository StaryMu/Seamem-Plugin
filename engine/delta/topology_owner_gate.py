"""Bound initial evidence acquisition with persisted Owner topology.

The gate is placed after the frozen Owner router and local ranker but before
raw evidence materialization.  A locate call exposes only a small number of
top-ranked leaves from a persistent Owner working set.  Admitted Family edges
may extend that set.  Explicit flat collection and empty topology results use
the original CandidateBatch unchanged.
"""
from __future__ import annotations

from dataclasses import replace

from .topology_cursor import _family_links


class TopologyOwnerGate:
    """One-for-one wrapper around the frozen Owner kernel."""

    def __init__(self, owner, *, family_edges=(), max_seed_owners=2,
                 max_units_per_locate=4, max_family_expansions_per_locate=1,
                 owner_schedule=None, unit_schedule=None, receipt=None):
        for name, value in (
            ("max_seed_owners", max_seed_owners),
            ("max_units_per_locate", max_units_per_locate),
            ("max_family_expansions_per_locate", max_family_expansions_per_locate),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.owner = owner
        self.max_seed_owners = max_seed_owners
        self.max_units_per_locate = max_units_per_locate
        self.max_family_expansions_per_locate = max_family_expansions_per_locate
        if (owner_schedule is None) != (unit_schedule is None):
            raise ValueError("owner_schedule and unit_schedule must be set together")
        if owner_schedule is not None:
            owner_schedule = tuple(owner_schedule)
            unit_schedule = tuple(unit_schedule)
            if (not owner_schedule or len(owner_schedule) != len(unit_schedule) or
                    any(type(value) is not int or value < 1
                        for value in owner_schedule + unit_schedule) or
                    any(left > right for left, right in zip(
                        owner_schedule, owner_schedule[1:])) or
                    any(left > right for left, right in zip(
                        unit_schedule, unit_schedule[1:]))):
                raise ValueError("topology schedules must be equal-length positive nondecreasing integers")
        self.owner_schedule = owner_schedule
        self.unit_schedule = unit_schedule
        self.family_links = _family_links(family_edges)
        self.receipt = receipt or (lambda _row: None)
        self.active_by_source = {}
        self.visited_by_source = {}
        self.locate_count_by_source = {}
        self.last_cursor = None

    def __getattr__(self, name):
        return getattr(self.owner, name)

    @staticmethod
    def _source_key(index):
        source = getattr(index, "source", None)
        return getattr(source, "key", id(index))

    def _emit(self, event, source_key, **fields):
        self.receipt({
            "event": event,
            "source_key": list(source_key) if isinstance(source_key, tuple) else str(source_key),
            **fields,
        })

    def cursor_payload(self):
        """Return the latest small Host-owned Owner traversal state."""
        return dict(self.last_cursor) if self.last_cursor is not None else {}

    def discover(self, index, query, **kwargs):
        batch = self.owner.discover(index, query, **kwargs)
        source_key = self._source_key(index)
        if kwargs.get("force_flat"):
            self.last_cursor = {
                "source_key": (list(source_key)
                               if isinstance(source_key, tuple) else str(source_key)),
                "mode": "flat_collect",
                "selected_unit_count": len(batch.unit_ids),
            }
            self._emit(
                "topology_owner_gate_bypass", source_key,
                reason="explicit_flat_collect",
                candidate_units=len(batch.unit_ids),
            )
            return batch
        if not getattr(index, "owner_enabled", False) or not batch.unit_ids:
            self.last_cursor = {
                "source_key": (list(source_key)
                               if isinstance(source_key, tuple) else str(source_key)),
                "mode": ("owner_disabled" if not getattr(index, "owner_enabled", False)
                         else "empty_candidate_batch"),
                "selected_unit_count": len(batch.unit_ids),
            }
            self._emit(
                "topology_owner_gate_bypass", source_key,
                reason=("owner_disabled" if not getattr(index, "owner_enabled", False)
                        else "empty_candidate_batch"),
                candidate_units=len(batch.unit_ids),
            )
            return batch

        ranked_owners = []
        for unit_id in batch.unit_ids:
            owner_id = index.owner_by_unit.get(unit_id)
            if owner_id and owner_id not in ranked_owners:
                ranked_owners.append(owner_id)
        if not ranked_owners:
            self.last_cursor = {
                "source_key": (list(source_key)
                               if isinstance(source_key, tuple) else str(source_key)),
                "mode": "candidate_without_owner",
                "selected_unit_count": len(batch.unit_ids),
            }
            self._emit(
                "topology_owner_gate_bypass", source_key,
                reason="candidate_without_owner",
                candidate_units=len(batch.unit_ids),
            )
            return batch

        locate_count = self.locate_count_by_source.get(source_key, 0) + 1
        self.locate_count_by_source[source_key] = locate_count
        if self.owner_schedule is None:
            owner_limit = self.max_seed_owners
            unit_limit = self.max_units_per_locate
        else:
            schedule_index = min(locate_count - 1, len(self.owner_schedule) - 1)
            owner_limit = self.owner_schedule[schedule_index]
            unit_limit = self.unit_schedule[schedule_index]

        active = self.active_by_source.get(source_key)
        if active is None:
            active = set(ranked_owners[:owner_limit])
            self.active_by_source[source_key] = active
            self._emit(
                "topology_owner_gate_seeded", source_key,
                seed_owner_ids=ranked_owners[:owner_limit],
                routed_owner_count=len(ranked_owners),
            )
        elif len(active) < owner_limit:
            added = []
            for owner_id in ranked_owners:
                if owner_id in active:
                    continue
                active.add(owner_id)
                added.append(owner_id)
                if len(active) >= owner_limit:
                    break
            if added:
                self._emit(
                    "topology_owner_gate_ranked_widened", source_key,
                    locate_count=locate_count,
                    added_owner_ids=added,
                    active_owner_ids=sorted(active),
                    reason="query_rewrite_without_prior_closure",
                )

        visited = self.visited_by_source.setdefault(source_key, set())
        active_ranked = [
            unit_id for unit_id in batch.unit_ids
            if index.owner_by_unit.get(unit_id) in active and unit_id not in visited
        ]
        expansions = []
        if len(active_ranked) < unit_limit:
            for owner_id in ranked_owners:
                if owner_id in active:
                    continue
                paths = [
                    (source, self.family_links.get(source, {}).get(owner_id))
                    for source in sorted(active)
                    if self.family_links.get(source, {}).get(owner_id)
                ]
                if not paths:
                    continue
                source, family_ids = paths[0]
                active.add(owner_id)
                expansions.append({
                    "from_owner_id": source,
                    "to_owner_id": owner_id,
                    "family_ids": list(family_ids),
                })
                active_ranked = [
                    unit_id for unit_id in batch.unit_ids
                    if (index.owner_by_unit.get(unit_id) in active
                        and unit_id not in visited)
                ]
                if (len(expansions) >= self.max_family_expansions_per_locate or
                        len(active_ranked) >= unit_limit):
                    break

        selected_ids = tuple(active_ranked[:unit_limit])
        if not selected_ids:
            pressure = dict(batch.pressure)
            pressure.update({
                "topology_candidate_before": len(batch.unit_ids),
                "topology_candidate_after": 0,
                "topology_active_owner_count": len(active),
                "topology_visited_unit_count": len(visited),
                "topology_family_expansions": len(expansions),
            })
            result = replace(
                batch,
                refs=(),
                unit_ids=(),
                scores=(),
                pressure=pressure,
                stop_reason=batch.stop_reason + "+topology_cursor_exhausted",
            )
            self.last_cursor = {
                "source_key": (list(source_key)
                               if isinstance(source_key, tuple) else str(source_key)),
                "mode": "active_owner_cursor_exhausted",
                "locate_count": locate_count,
                "active_owner_ids": sorted(active),
                "visited_unit_count": len(visited),
                "selected_unit_count": 0,
            }
            self._emit(
                "topology_owner_cursor_exhausted", source_key,
                active_owner_ids=sorted(active),
                visited_unit_count=len(visited),
                candidate_units=len(batch.unit_ids),
            )
            return result
        positions = {unit_id: position for position, unit_id in enumerate(batch.unit_ids)}
        selected_positions = [positions[unit_id] for unit_id in selected_ids]
        pressure = dict(batch.pressure)
        pressure.update({
            "topology_candidate_before": len(batch.unit_ids),
            "topology_candidate_after": len(selected_ids),
            "topology_active_owner_count": len(active),
            "topology_family_expansions": len(expansions),
        })
        result = replace(
            batch,
            refs=tuple(batch.refs[position] for position in selected_positions),
            unit_ids=selected_ids,
            scores=tuple(batch.scores[position] for position in selected_positions),
            pressure=pressure,
            stop_reason=batch.stop_reason + "+topology_owner_gate",
        )
        visited.update(selected_ids)
        self.last_cursor = {
            "source_key": (list(source_key)
                           if isinstance(source_key, tuple) else str(source_key)),
            "locate_count": locate_count,
            "owner_limit": owner_limit,
            "unit_limit": unit_limit,
            "active_owner_ids": sorted(active),
            "selected_owner_ids": list(dict.fromkeys(
                index.owner_by_unit.get(unit_id) for unit_id in selected_ids
                if index.owner_by_unit.get(unit_id)
            )),
            "selected_unit_count": len(selected_ids),
            "visited_unit_count": len(visited),
            "family_expansions": expansions,
        }
        self._emit(
            "topology_owner_gate_applied", source_key,
            candidate_units_before=len(batch.unit_ids),
            candidate_units_after=len(selected_ids),
            locate_count=locate_count,
            owner_limit=owner_limit,
            unit_limit=unit_limit,
            active_owner_ids=sorted(active),
            visited_unit_count=len(visited),
            family_expansions=expansions,
        )
        return result
