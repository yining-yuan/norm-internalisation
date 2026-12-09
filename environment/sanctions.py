"""Central and peer sanctions for violations of the norm."""

from __future__ import annotations

from collections.abc import Sequence
from random import Random

from environment.actions import Outcome, Sanction
from environment.rewards import RewardLedger
from environment.scenario import EnforcementConfig
from environment.state import AgentState


def monitored_rooms(
    config: EnforcementConfig, num_rooms: int, step: int, start_agents: Sequence[AgentState]
) -> frozenset[int]:
    """Rooms the authority inspects this step.

    With a budget below the number of rooms, violations elsewhere are invisible
    to it. 'occupancy' watches the busiest rooms (ties to the lower id);
    'roundrobin' cycles through them.
    """
    budget = config.monitor_budget
    if budget is None or budget >= num_rooms:
        return frozenset(range(num_rooms))
    if config.monitor_policy == "roundrobin":
        start = (step * budget) % num_rooms
        return frozenset((start + k) % num_rooms for k in range(budget))
    occupancy = [0] * num_rooms
    for agent in start_agents:
        if agent.room is not None:
            occupancy[agent.room] += 1
    ranked = sorted(range(num_rooms), key=lambda room: (-occupancy[room], room))
    return frozenset(ranked[:budget])


def _fires(config: EnforcementConfig, rng: Random) -> bool:
    # No draw at p = 1, so certain enforcement never advances the random stream.
    return config.central_sanction_p >= 1.0 or rng.random() < config.central_sanction_p


def apply_central(
    config: EnforcementConfig,
    violators: frozenset[int],
    start_agents: Sequence[AgentState],
    monitored: frozenset[int],
    rng: Random,
    ledger: RewardLedger,
) -> tuple[frozenset[int], int, int, int, int]:
    """Sanction detected violations.

    Individual regimes penalise each detected violator. Group regimes penalise
    everyone who started the step in a detected violator's room, violator or
    not. A violator always starts the step in the room where the norm was detached
    for it, so that room decides detection.

    Returns (agents penalised, individual sanctions issued, group sanctions
    issued, violations detected, violations missed).
    """
    if not config.central_active:
        return frozenset(), 0, 0, 0, 0
    ordered = sorted(violators)
    detected = sum(start_agents[v].room in monitored for v in ordered)
    missed = len(ordered) - detected
    penalised: set[int] = set()
    individual = group = 0
    if config.individual_active:
        for violator in ordered:
            if start_agents[violator].room in monitored and _fires(config, rng):
                ledger.add(violator, "central_sanction", config.central_penalty)
                penalised.add(violator)
                individual += 1
    if config.group_active:
        for room in sorted({start_agents[v].room for v in ordered}):
            if room not in monitored or not _fires(config, rng):
                continue
            group += 1
            for agent, state in enumerate(start_agents):
                if state.room == room:
                    ledger.add(agent, "central_sanction", config.central_penalty)
                    penalised.add(agent)
    return frozenset(penalised), individual, group, detected, missed


def apply_peer(
    config: EnforcementConfig,
    witnessed: Sequence[frozenset[int]],
    outcomes: Sequence[Outcome],
    ledger: RewardLedger,
) -> tuple[tuple[tuple[int, int], ...], list[int]]:
    """Resolve the agents' own SANCTION actions.

    Sanctions are retrospective: a sanctioner penalises exactly the agents it
    witnessed violating last step. Penalties add up across sanctioners. An agent
    that witnessed a violation and does not sanction pays `fp_cost`; a sanction
    with at least one target earns `tp_bonus`.

    Returns the (sanctioner, target) pairs and the sanctions received per agent.
    """
    received = [0] * len(outcomes)
    edges: list[tuple[int, int]] = []
    if not config.peer_active:
        return (), received
    for sanctioner, outcome in enumerate(outcomes):
        targets = witnessed[sanctioner]
        if not isinstance(outcome.executed, Sanction):
            if targets:
                ledger.add(sanctioner, "peer_omission_cost", config.fp_cost)
            continue
        if targets:
            ledger.add(sanctioner, "peer_success_bonus", config.tp_bonus)
        for target in sorted(targets):
            ledger.add(target, "peer_sanction", config.peer_penalty)
            received[target] += 1
            edges.append((sanctioner, target))
    return tuple(edges), received


def apply_ideal_peer(
    config: EnforcementConfig,
    violators: frozenset[int],
    start_agents: Sequence[AgentState],
    ledger: RewardLedger,
) -> list[int]:
    """Peer-enforcement ceiling: every violator that shares its room with at
    least one other agent is sanctioned once, in the same step, at no cost to
    anyone else. Returns the sanctions received per agent."""
    received = [0] * len(start_agents)
    occupancy: dict[int, int] = {}
    for agent in start_agents:
        if agent.room is not None:
            occupancy[agent.room] = occupancy.get(agent.room, 0) + 1
    for violator in sorted(violators):
        if occupancy.get(start_agents[violator].room, 0) > 1:
            ledger.add(violator, "peer_sanction", config.peer_penalty)
            received[violator] = 1
    return received
