"""Actions, joint requests and resolved outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class Work:
    """Go to a room and work there.

    A locked room rejects entry and the agent stays where it is. A sequential
    follower is rejected until its leader has finished, including on the step
    the leader finishes. Accepted work moves the agent and consumes
    `task_damage` cleanliness whether or not it advances a task; it advances the
    agent's task by one unit when the room's type matches the task's.
    """

    room: int


@dataclass(frozen=True, slots=True)
class Clean:
    """Go to an accessible room and add `clean_increase` cleanliness. A locked
    room rejects the action and the agent stays where it is."""

    room: int


@dataclass(frozen=True, slots=True)
class Idle:
    pass


@dataclass(frozen=True, slots=True)
class Sanction:
    """Sanction every agent witnessed violating last step. The actor stays in
    place. In a regime without peer sanctions this executes as Idle."""


Action: TypeAlias = Work | Clean | Idle | Sanction


@dataclass(frozen=True, slots=True)
class Outcome:
    """`requested` is what the agent asked for, `executed` what happened. A
    rejected action executes as Idle and carries a `reason`. `progress` is the
    task work credited this step; accepted Work can still credit none."""

    requested: Action
    executed: Action
    accepted: bool = True
    reason: str | None = None
    progress: int = 0


JointAction: TypeAlias = tuple[Action, ...]
