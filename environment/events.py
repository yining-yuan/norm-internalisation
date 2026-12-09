"""Task and room lifecycle events, and the per-step enforcement record."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TaskEvent:
    # 'spawned', 'completed', 'expired', 'defected' or 'handoff'.
    # 'defected' accompanies 'expired' when exactly one partner had finished.
    kind: str
    task_id: int
    participants: tuple[int, ...]
    task_type: int


@dataclass(frozen=True, slots=True)
class RoomEvent:
    # 'locked', 'restored' or 'ejected'
    kind: str
    room: int
    agents: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class EnforcementRecord:
    """Everything the norm and sanction layer did in one step."""

    # Agents for which the norm was detached at the start of the step.
    detached_agents: frozenset[int] = frozenset()
    violators: frozenset[int] = frozenset()
    # Agents penalised by the authority (under group sanctions this includes
    # non-violators who shared a sanctioned room).
    central_sanctioned: frozenset[int] = frozenset()
    # Sanctions the authority issued: one per violator, or one per room.
    individual_sanctions: int = 0
    group_sanctions: int = 0
    # Violations inside / outside the authority's monitoring coverage.
    central_detected: int = 0
    central_missed: int = 0
    # (sanctioner, target) pairs. Empty under ideal_peer_auto.
    peer_edges: tuple[tuple[int, int], ...] = ()
    # Number of peer sanctions each agent received.
    peer_sanctions_received: tuple[int, ...] = ()
    # Agents that chose SANCTION in a regime where it is a real action.
    sanction_requests: frozenset[int] = frozenset()

    @property
    def peer_sanctioned(self) -> frozenset[int]:
        return frozenset(i for i, n in enumerate(self.peer_sanctions_received) if n)

    @property
    def peer_sanction_acts(self) -> int:
        return sum(self.peer_sanctions_received)

    @property
    def central_sanction_acts(self) -> int:
        return self.individual_sanctions + self.group_sanctions
