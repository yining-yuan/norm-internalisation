"""Immutable settings for the world, tasks, the norm and its enforcement."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from environment.norms import Norm

REGIMES = ("none", "ind", "grp", "peer", "indp", "grpp")
PEER_REGIMES = ("peer", "indp", "grpp")
INDIVIDUAL_REGIMES = ("ind", "indp")
GROUP_REGIMES = ("grp", "grpp")
MONITOR_POLICIES = ("occupancy", "roundrobin")
COOP_MODES = ("sim", "seq")


def _require_int(name: str, value, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def _require_probability(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and between 0 and 1, got {value!r}")


def _require_nonnegative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")


@dataclass(frozen=True, slots=True)
class WorldConfig:
    """Rooms, agents and physical dynamics.

    Every room starts at, and is capped at, `init_clean`. A room whose cleanliness
    is below `accessible_threshold` is locked: it rejects Work and Clean, ejects
    its occupants, and is restored to `init_clean` after `restore_steps` steps.
    """

    num_agents: int
    num_rooms: int
    horizon: int
    init_clean: int
    task_damage: int
    clean_increase: int
    restore_steps: int
    accessible_threshold: int = 1
    inaccessible_cost: float = 0.0
    work_cost: float = 0.0
    clean_cost: float = 0.0
    # Terminate when every room is locked and none is being restored.
    stop_when_all_locked: bool = False
    # Start room per agent. Empty means agent i starts in room i % num_rooms.
    initial_rooms: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for name in ("num_agents", "num_rooms", "horizon", "init_clean"):
            _require_int(name, getattr(self, name), 1)
        for name in ("task_damage", "clean_increase", "restore_steps", "accessible_threshold"):
            _require_int(name, getattr(self, name), 0)
        if self.accessible_threshold > self.init_clean:
            raise ValueError("accessible_threshold must not exceed init_clean")
        for name in ("inaccessible_cost", "work_cost", "clean_cost"):
            _require_nonnegative(name, getattr(self, name))
        rooms = tuple(int(r) for r in self.initial_rooms) or tuple(
            i % self.num_rooms for i in range(self.num_agents)
        )
        if len(rooms) != self.num_agents:
            raise ValueError(
                f"initial_rooms must list one room per agent ({self.num_agents}), got {len(rooms)}"
            )
        if any(not 0 <= r < self.num_rooms for r in rooms):
            raise ValueError("initial_rooms entries must be valid room ids")
        object.__setattr__(self, "initial_rooms", rooms)


@dataclass(frozen=True, slots=True)
class TaskConfig:
    """Task generation, progress, timing and payoff.

    A task belongs to one room and inherits that room's type; Work progresses it
    in any accessible room of the same type. A cooperative task needs
    `work_required` units from each of two partners. In 'seq' mode the follower
    cannot work until the leader's portion is done, and the deadline restarts at
    the handoff.
    """

    work_required: int
    deadline: int
    spawn_probability: float = 0.25
    initial_probability: float = 0.0
    cooperation_probability: float = 0.0
    cooperative_mode: str = "sim"
    reward: float = 1.0
    # Task type of each room. Empty means every room is its own type.
    type_by_room: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _require_int("work_required", self.work_required, 1)
        _require_int("deadline", self.deadline, 1)
        for name in ("spawn_probability", "initial_probability", "cooperation_probability"):
            _require_probability(name, getattr(self, name))
        if self.cooperative_mode not in COOP_MODES:
            raise ValueError(f"cooperative_mode must be one of {COOP_MODES}")
        types = tuple(int(t) for t in self.type_by_room)
        if any(t < 0 for t in types):
            raise ValueError("type_by_room entries must be >= 0")
        object.__setattr__(self, "type_by_room", types)


@dataclass(frozen=True, slots=True)
class EnforcementConfig:
    """Who sanctions violations of the norm, and how.

    `regime` selects the channels: 'ind' / 'grp' are central (per violator / per
    room), 'peer' is the agents' own SANCTION action, 'indp' / 'grpp' combine
    them. `disable_central` / `disable_peer` switch a channel off without
    changing the regime (the action space and observations stay the same), which
    is how sanction-withdrawal evaluations are run. With the peer channel off,
    SANCTION is executed as Idle.
    """

    regime: str = "none"
    central_penalty: float = 0.2
    peer_penalty: float = 0.1
    # Probability that a detected violation is actually sanctioned centrally.
    central_sanction_p: float = 1.0
    # Rooms the authority can inspect per step. None means all of them.
    monitor_budget: int | None = None
    monitor_policy: str = "occupancy"
    # Institutional cost per central sanction. Welfare accounting only; it never
    # enters an agent's reward.
    central_cost_per_sanction: float = 0.0
    # Cost to an agent that witnessed a violation last step and does not sanction.
    fp_cost: float = 0.02
    # Bonus to an agent whose SANCTION has at least one target.
    tp_bonus: float = 0.0
    # Ceiling for peer enforcement: every violator with a co-located witness is
    # sanctioned automatically, with no lag and no SANCTION action needed.
    ideal_peer_auto: bool = False
    disable_central: bool = False
    disable_peer: bool = False

    def __post_init__(self) -> None:
        if self.regime not in REGIMES:
            raise ValueError(f"regime must be one of {REGIMES}, got {self.regime!r}")
        _require_probability("central_sanction_p", self.central_sanction_p)
        for name in ("central_penalty", "peer_penalty", "central_cost_per_sanction",
                     "fp_cost", "tp_bonus"):
            _require_nonnegative(name, getattr(self, name))
        if self.monitor_budget is not None:
            _require_int("monitor_budget", self.monitor_budget, 0)
        if self.monitor_policy not in MONITOR_POLICIES:
            raise ValueError(f"monitor_policy must be one of {MONITOR_POLICIES}")

    @property
    def peer_regime(self) -> bool:
        """Whether SANCTION is a real action in this regime."""
        return self.regime in PEER_REGIMES

    @property
    def individual_active(self) -> bool:
        return self.regime in INDIVIDUAL_REGIMES and not self.disable_central

    @property
    def group_active(self) -> bool:
        return self.regime in GROUP_REGIMES and not self.disable_central

    @property
    def central_active(self) -> bool:
        return self.individual_active or self.group_active

    @property
    def peer_active(self) -> bool:
        return self.peer_regime and not self.disable_peer

    @property
    def sanction_action_active(self) -> bool:
        """Whether an agent's SANCTION action does anything: the peer channel
        operates and is driven by the agents themselves. When it is False
        (no peer regime, peer channel switched off, or `ideal_peer_auto`),
        SANCTION is executed as Idle, so it can never count as compliance."""
        return self.peer_active and not self.ideal_peer_auto


@dataclass(frozen=True, slots=True)
class Scenario:
    world: WorldConfig
    tasks: TaskConfig
    norm: Norm
    enforcement: EnforcementConfig = field(default_factory=EnforcementConfig)

    def __post_init__(self) -> None:
        types = self.tasks.type_by_room or tuple(range(self.world.num_rooms))
        if len(types) != self.world.num_rooms:
            raise ValueError(
                f"type_by_room length must equal num_rooms ({self.world.num_rooms}), "
                f"got {len(types)}"
            )
        if self.tasks.type_by_room != types:
            object.__setattr__(self, "tasks", replace(self.tasks, type_by_room=types))
        # A room below `accessible_threshold` is locked and the norm is detached for
        # nobody in it, so with a dirtiness threshold under it the norm would never
        # be detached.
        k_norm = getattr(self.norm, "k_norm", None)
        if k_norm is not None and k_norm < self.world.accessible_threshold:
            raise ValueError(
                f"k_norm ({k_norm}) is below accessible_threshold "
                f"({self.world.accessible_threshold}): the norm would never be detached"
            )

    def rooms_of_type(self, task_type: int) -> tuple[int, ...]:
        return tuple(r for r, t in enumerate(self.tasks.type_by_room) if t == task_type)

