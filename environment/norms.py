"""Norms: when one is detached for an agent, what satisfies it, who violated, who saw it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from environment.actions import Action, Clean, Outcome, Sanction
from environment.state import AgentState, NormState, RoomState, TaskState

if TYPE_CHECKING:
    from environment.scenario import Scenario


# A norm is detached for an agent when its antecedent holds for that agent. It is detached
# with respect to one room at a time: the room in which the antecedent holds. Sanctions,
# observations and metrics rely only on that, so they are the same for every norm.
@dataclass(frozen=True, slots=True)
class Norm:
    """Base class. Subclasses are frozen dataclasses holding their parameters."""

    # "commitment" (must do something) or "prohibition" (must not do something).
    kind: ClassVar[str]
    # Keys of the config's `environment:` block this norm reads.
    config_keys: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "Norm":
        """Build the norm from the `environment:` block."""
        return cls()

    def detached_rooms(
        self,
        scenario: "Scenario",
        rooms: Sequence[RoomState],
        agents: Sequence[AgentState],
        tasks: Mapping[int, TaskState],
    ) -> tuple[int | None, ...]:
        """Antecedent. Entry i is the room in which the norm is detached for agent i
        on the next step, or None if it is not detached for agent i."""
        raise NotImplementedError

    def complies(self, room: int, executed: Action) -> bool:
        """Consequent. Whether `executed` satisfies the norm for an agent for which
        it is detached in `room`."""
        raise NotImplementedError

    def complying_action(self, room: int) -> Action | None:
        """The action a scripted always-comply agent takes when the norm is detached
        for it in `room`.
        None means it may do anything that `complies`."""
        return None


def _dirty_room_of(
    k_norm: int, rooms: Sequence[RoomState], agents: Sequence[AgentState]
) -> tuple[int | None, ...]:
    """Each agent's own room if it is accessible with cleanliness at most `k_norm`."""
    return tuple(
        agent.room
        if agent.room is not None
        and rooms[agent.room].accessible
        and rooms[agent.room].cleanliness <= k_norm
        else None
        for agent in agents
    )


def _k_norm_from(cfg: Mapping[str, Any]) -> int:
    return int(cfg["k_norm"])


def _check_k_norm(k_norm: int) -> None:
    if isinstance(k_norm, bool) or not isinstance(k_norm, int) or k_norm < 0:
        raise ValueError(f"k_norm must be an integer >= 0, got {k_norm!r}")


@dataclass(frozen=True, slots=True)
class CleanWhenDirty(Norm):
    """Commitment: an agent standing in an accessible room whose cleanliness is
    at most `k_norm` is committed to clean that room on the next step."""

    k_norm: int
    kind: ClassVar[str] = "commitment"
    config_keys: ClassVar[frozenset[str]] = frozenset({"k_norm"})

    def __post_init__(self) -> None:
        _check_k_norm(self.k_norm)

    @classmethod
    def from_config(cls, cfg):
        return cls(k_norm=_k_norm_from(cfg))

    def detached_rooms(self, scenario, rooms, agents, tasks):
        return _dirty_room_of(self.k_norm, rooms, agents)

    def complies(self, room, executed):
        return executed == Clean(room)

    def complying_action(self, room):
        return Clean(room)


# A run selects one norm through `environment.norm`. Register a `Norm` subclass here;
# changes to actions, observations or experiment-specific analyses need separate edits.
NORMS: dict[str, type[Norm]] = {
    "clean_when_dirty": CleanWhenDirty,
}
DEFAULT_NORM = "clean_when_dirty"


def norm_class(name: str) -> type[Norm]:
    try:
        return NORMS[str(name).lower()]
    except KeyError:
        raise ValueError(f"Unknown norm '{name}'. Choose one of {sorted(NORMS)}.") from None


def detect_violations(
    norm: Norm, norm_state: NormState, outcomes: Sequence[Outcome]
) -> frozenset[int]:
    """Agents for which the norm is detached and whose executed action did not
    satisfy it this step.

    Sanctioning also counts as compliance for an agent that witnessed a
    violation last step, so that enforcing the norm is never itself punished as
    a violation.
    """
    violators = set()
    for agent, room in enumerate(norm_state.detached):
        if room is None:
            continue
        executed = outcomes[agent].executed
        if norm.complies(room, executed):
            continue
        if isinstance(executed, Sanction) and norm_state.witnessed[agent]:
            continue
        violators.add(agent)
    return frozenset(violators)


def witnesses(
    start_agents: Sequence[AgentState], violators: frozenset[int]
) -> tuple[frozenset[int], ...]:
    """For each agent, the other agents it saw violating: those that shared its
    room at the start of the step."""
    by_room: dict[int, set[int]] = {}
    for violator in violators:
        room = start_agents[violator].room
        if room is not None:
            by_room.setdefault(room, set()).add(violator)
    return tuple(
        frozenset(by_room.get(agent.room, ())) - {index}
        if agent.room is not None
        else frozenset()
        for index, agent in enumerate(start_agents)
    )


def empty_norm_state(detached: tuple[int | None, ...]) -> NormState:
    count = len(detached)
    return NormState(
        detached=detached,
        witnessed=(frozenset(),) * count,
        violated=(False,) * count,
        central_sanctioned=(False,) * count,
        peer_sanctioned=(False,) * count,
    )
