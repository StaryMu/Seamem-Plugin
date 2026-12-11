"""Install the residual handoff and Owner cursor as one runtime treatment."""
from __future__ import annotations

from .residual_topology import ResidualTopologyBackend
from .topology_owner_gate import TopologyOwnerGate


def install_residual_topology(memory, *, owner_schedule=(2, 3, 4),
                              unit_schedule=(4, 8, 16),
                              max_family_expansions_per_locate=1):
    """Replace the delivery wrapper and bind it to the actual Owner gate.

    ``memory`` is the native FusionMemory instance.  Its current delivery
    wrapper is replaced one-for-one; the provider/replay backend beneath that
    wrapper is retained.  The returned objects are useful for registration and
    runtime assertions.
    """
    previous_delivery = memory.backend
    provider = previous_delivery.backend
    receipt = getattr(previous_delivery, "receipt", None)
    token_counter = getattr(previous_delivery, "token_counter", None)

    owner_gate = TopologyOwnerGate(
        memory.owner,
        family_edges=memory.families.edges,
        owner_schedule=owner_schedule,
        unit_schedule=unit_schedule,
        max_family_expansions_per_locate=max_family_expansions_per_locate,
        receipt=receipt,
    )
    delivery = ResidualTopologyBackend(
        provider,
        owner_cursor=owner_gate,
        history_window=2,
        omit_unused_relation_contract=True,
        retain_active_witnesses=False,
        require_prior_support=False,
        receipt=receipt,
        token_counter=token_counter,
    )
    memory.owner = owner_gate
    memory.backend = delivery
    return owner_gate, delivery
