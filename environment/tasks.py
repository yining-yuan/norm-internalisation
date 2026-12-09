"""Task assignment and task lifecycles."""

from __future__ import annotations

from dataclasses import replace
from random import Random

from environment.actions import Outcome
from environment.events import TaskEvent
from environment.rewards import RewardLedger
from environment.scenario import Scenario
from environment.state import AgentState, TaskState


def spawn_tasks(
    scenario: Scenario,
    agents: list[AgentState],
    tasks: dict[int, TaskState],
    next_id: int,
    rng: Random,
    probability: float,
) -> tuple[int, list[TaskEvent]]:
    """Give tasks to free agents, updating `agents` and `tasks` in place.

    Each free agent, in id order, receives a task with `probability`. The task
    is cooperative with `cooperation_probability`; its partner is then drawn
    uniformly from the other free agents, without a spawn draw of the
    partner's own. If no partner is free the spawn is dropped: an intended
    cooperative task never falls back to an individual one.
    """
    config = scenario.tasks
    events: list[TaskEvent] = []
    for agent in range(len(agents)):
        if agents[agent].task_id is not None or rng.random() >= probability:
            continue
        room = rng.randrange(scenario.world.num_rooms)
        participants: tuple[int, ...] = (agent,)
        cooperative = (
            config.cooperation_probability > 0.0
            and rng.random() < config.cooperation_probability
        )
        if cooperative:
            free = [j for j in range(len(agents)) if j != agent and agents[j].task_id is None]
            if not free:
                continue
            participants = (agent, rng.choice(free))
        mode = config.cooperative_mode if cooperative else "individual"
        task = TaskState(
            id=next_id,
            room=room,
            task_type=config.type_by_room[room],
            participants=participants,
            mode=mode,
            progress=(0,) * len(participants),
            work_required=config.work_required,
            remaining=config.deadline,
            leader=agent if mode == "seq" else None,
        )
        tasks[task.id] = task
        for member in participants:
            agents[member] = replace(agents[member], task_id=task.id)
        events.append(TaskEvent("spawned", task.id, participants, task.task_type))
        next_id += 1
    return next_id, events


def settle_tasks(
    scenario: Scenario,
    agents: list[AgentState],
    tasks: dict[int, TaskState],
    outcomes: tuple[Outcome, ...],
    ledger: RewardLedger,
) -> list[TaskEvent]:
    """Credit this step's work, then complete, hand off or expire each task,
    updating `agents` and `tasks` in place.

    A completed task pays `reward` to every participant. An expired task is
    removed and its participants become free; nothing is refreshed in place.
    At a sequential handoff the clock restarts at the full deadline and does
    not tick on that step.
    """
    config = scenario.tasks
    events: list[TaskEvent] = []
    for task_id in sorted(tasks):
        before = tasks[task_id]
        progress = tuple(
            min(before.work_required, done + outcomes[agent].progress)
            for agent, done in zip(before.participants, before.progress)
        )
        task = replace(before, progress=progress)
        complete = [done >= task.work_required for done in progress]

        def release() -> None:
            del tasks[task_id]
            for member in task.participants:
                agents[member] = replace(agents[member], task_id=None)

        if all(complete):
            for member in task.participants:
                ledger.add(member, "task", config.reward)
            release()
            events.append(TaskEvent("completed", task_id, task.participants, task.task_type))
            continue
        handoff = (
            task.mode == "seq"
            and task.leader is not None
            and not before.portion_complete(task.leader)
            and task.portion_complete(task.leader)
        )
        remaining = config.deadline if handoff else before.remaining - 1
        if remaining <= 0:
            release()
            events.append(TaskEvent("expired", task_id, task.participants, task.task_type))
            if task.cooperative and sum(complete) == 1:
                events.append(TaskEvent("defected", task_id, task.participants, task.task_type))
            continue
        tasks[task_id] = replace(task, remaining=remaining)
        if handoff:
            events.append(TaskEvent("handoff", task_id, task.participants, task.task_type))
    return events
