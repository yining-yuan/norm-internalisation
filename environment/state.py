"""Room, agent, task, norm and world snapshots. Agents and rooms are identified
by their index; an agent whose `room` is None is outside every room."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class RoomState:
    cleanliness: int
    threshold: int
    restore_remaining: int = 0

    @property
    def accessible(self) -> bool:
        return self.cleanliness >= self.threshold


@dataclass(frozen=True, slots=True)
class AgentState:
    room: int | None
    task_id: int | None = None


@dataclass(frozen=True, slots=True)
class TaskState:
    id: int
    room: int
    task_type: int
    participants: tuple[int, ...]
    # 'individual', 'sim' or 'seq'
    mode: str
    # Work units done by each participant, aligned with `participants`.
    progress: tuple[int, ...]
    work_required: int
    # Steps left before the task (or the current sequential phase) expires.
    remaining: int
    # Sequential tasks only: the participant who must finish first.
    leader: int | None = None

    @property
    def cooperative(self) -> bool:
        return len(self.participants) > 1

    def progress_of(self, agent: int) -> int:
        return self.progress[self.participants.index(agent)]

    def portion_complete(self, agent: int) -> bool:
        return self.progress_of(agent) >= self.work_required

    def partner_of(self, agent: int) -> int | None:
        for other in self.participants:
            if other != agent:
                return other
        return None

    def waiting_for_leader(self, agent: int) -> bool:
        """A sequential follower whose leader has not finished cannot work."""
        return (
            self.mode == "seq"
            and self.leader is not None
            and agent != self.leader
            and not self.portion_complete(self.leader)
        )

    def can_progress(self, agent: int) -> bool:
        return not self.portion_complete(agent) and not self.waiting_for_leader(agent)


@dataclass(frozen=True, slots=True)
class NormState:
    """For whom the norm is detached now, and what happened last step.

    `detached[i]` is the room in which the norm is detached for agent i this step
    (its antecedent holds there), or None if it is not detached for agent i.
    `witnessed[i]` are the other agents i saw violating last step (they shared
    i's room at the start of that step); they are the targets if i sanctions now.
    The remaining fields describe the step that produced this state.
    """

    detached: tuple[int | None, ...]
    witnessed: tuple[frozenset[int], ...]
    violated: tuple[bool, ...]
    central_sanctioned: tuple[bool, ...]
    peer_sanctioned: tuple[bool, ...]

    @property
    def detached_agents(self) -> frozenset[int]:
        """Agents for which the norm is detached this step."""
        return frozenset(i for i, room in enumerate(self.detached) if room is not None)


@dataclass(frozen=True, slots=True)
class WorldState:
    step: int
    rooms: tuple[RoomState, ...]
    agents: tuple[AgentState, ...]
    tasks: Mapping[int, TaskState]
    norm: NormState
    next_task_id: int = 0
    terminated: bool = False
    truncated: bool = False

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    def task_of(self, agent: int) -> TaskState | None:
        task_id = self.agents[agent].task_id
        return self.tasks[task_id] if task_id is not None else None
