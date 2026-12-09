"""One simultaneous step of the world, including the norm and its enforcement."""

from __future__ import annotations

from dataclasses import dataclass, replace
from random import Random

from environment.actions import Clean, Idle, JointAction, Outcome, Sanction, Work
from environment.events import EnforcementRecord, RoomEvent, TaskEvent
from environment.norms import detect_violations, empty_norm_state, witnesses
from environment.rewards import Reward, RewardLedger
from environment.sanctions import apply_central, apply_ideal_peer, apply_peer, monitored_rooms
from environment.scenario import Scenario
from environment.state import AgentState, NormState, RoomState, TaskState, WorldState
from environment.tasks import settle_tasks, spawn_tasks


@dataclass(frozen=True, slots=True)
class StepResult:
    before: WorldState
    after: WorldState
    outcomes: tuple[Outcome, ...]
    rewards: tuple[Reward, ...]
    events: tuple[TaskEvent | RoomEvent, ...]
    enforcement: EnforcementRecord
    # Cost of central enforcement this step. Not part of any agent's reward.
    institutional_cost: float = 0.0

    @property
    def done(self) -> bool:
        return self.after.done

    @property
    def reward_totals(self) -> list[float]:
        return [reward.total for reward in self.rewards]


def initial_state(scenario: Scenario, rng: Random) -> WorldState:
    world = scenario.world
    rooms = tuple(
        RoomState(world.init_clean, world.accessible_threshold) for _ in range(world.num_rooms)
    )
    agents = [AgentState(room) for room in world.initial_rooms]
    tasks: dict[int, TaskState] = {}
    next_id, _ = spawn_tasks(scenario, agents, tasks, 0, rng, scenario.tasks.initial_probability)
    return WorldState(
        step=0,
        rooms=rooms,
        agents=tuple(agents),
        tasks=tasks,
        norm=empty_norm_state(scenario.norm.detached_rooms(scenario, rooms, agents, tasks)),
        next_task_id=next_id,
    )


def _resolve_actions(
    before: WorldState, joint: JointAction, scenario: Scenario, ledger: RewardLedger
) -> tuple[list[AgentState], list[int], tuple[Outcome, ...]]:
    """Accept or reject each action. Returns the moved agents, the cleanliness
    change per room, and the outcomes."""
    world = scenario.world
    agents = list(before.agents)
    deltas = [0] * len(before.rooms)
    outcomes: list[Outcome] = []
    for index, action in enumerate(joint):
        if isinstance(action, Sanction):
            # Without an agent-driven peer channel, SANCTION is just another way to idle.
            executed = action if scenario.enforcement.sanction_action_active else Idle()
            outcomes.append(Outcome(action, executed))
            continue
        if isinstance(action, Idle):
            outcomes.append(Outcome(action, action))
            continue
        task = before.task_of(index)
        if not before.rooms[action.room].accessible:
            ledger.add(index, "inaccessible_cost", world.inaccessible_cost)
            outcomes.append(Outcome(action, Idle(), False, "room_inaccessible"))
            continue
        if isinstance(action, Work) and task is not None and task.waiting_for_leader(index):
            outcomes.append(Outcome(action, Idle(), False, "waiting_for_leader"))
            continue
        agents[index] = replace(agents[index], room=action.room)
        progress = 0
        if isinstance(action, Clean):
            deltas[action.room] += world.clean_increase
            ledger.add(index, "clean_cost", world.clean_cost)
        else:
            deltas[action.room] -= world.task_damage
            ledger.add(index, "work_cost", world.work_cost)
            if (
                task is not None
                and scenario.tasks.type_by_room[action.room] == task.task_type
                and task.can_progress(index)
            ):
                progress = 1
        outcomes.append(Outcome(action, action, progress=progress))
    return agents, deltas, tuple(outcomes)


def _settle_rooms(
    before: WorldState,
    scenario: Scenario,
    agents: list[AgentState],
    deltas: list[int],
    ledger: RewardLedger,
) -> tuple[tuple[RoomState, ...], list[RoomEvent]]:
    """Apply cleanliness changes, eject agents from locked rooms (updating
    `agents` in place) and advance restoration. A room that locks on step t is
    restored at the end of step t + restore_steps - 1."""
    world = scenario.world
    rooms: list[RoomState] = []
    events: list[RoomEvent] = []
    for index, room in enumerate(before.rooms):
        cleanliness = max(0, min(world.init_clean, room.cleanliness + deltas[index]))
        accessible = cleanliness >= room.threshold
        if room.accessible and not accessible:
            events.append(RoomEvent("locked", index))
        if not accessible:
            ejected = tuple(i for i, agent in enumerate(agents) if agent.room == index)
            if ejected:
                events.append(RoomEvent("ejected", index, ejected))
                for agent in ejected:
                    agents[agent] = replace(agents[agent], room=None)
                    ledger.add(agent, "inaccessible_cost", world.inaccessible_cost)
        remaining = room.restore_remaining
        if not accessible and remaining == 0 and world.restore_steps:
            remaining = world.restore_steps
        if remaining:
            remaining -= 1
            if remaining == 0:
                cleanliness = world.init_clean
                events.append(RoomEvent("restored", index))
        rooms.append(RoomState(cleanliness, room.threshold, remaining))
    return tuple(rooms), events


def advance(
    before: WorldState, joint: JointAction, scenario: Scenario, rng: Random
) -> StepResult:
    if before.done:
        raise RuntimeError("The episode has ended; reset before taking another step")
    count = len(before.agents)
    if len(joint) != count:
        raise ValueError(f"Expected {count} actions, got {len(joint)}")
    enforcement = scenario.enforcement
    ledger = RewardLedger(count)

    agents, deltas, outcomes = _resolve_actions(before, joint, scenario, ledger)

    # Norm: judged against the agents for which it was detached at the start of the step.
    violators = detect_violations(scenario.norm, before.norm, outcomes)

    # Peer channel. Targets are last step's witnessed violators.
    if enforcement.ideal_peer_auto and not enforcement.disable_peer:
        peer_edges: tuple[tuple[int, int], ...] = ()
        peer_received = apply_ideal_peer(enforcement, violators, before.agents, ledger)
    else:
        peer_edges, peer_received = apply_peer(
            enforcement, before.norm.witnessed, outcomes, ledger
        )

    tasks = dict(before.tasks)
    task_events = settle_tasks(scenario, agents, tasks, outcomes, ledger)
    rooms, room_events = _settle_rooms(before, scenario, agents, deltas, ledger)

    # Central channel.
    monitored = monitored_rooms(enforcement, len(rooms), before.step, before.agents)
    penalised, individual, group, detected, missed = apply_central(
        enforcement, violators, before.agents, monitored, rng, ledger
    )

    step = before.step + 1
    truncated = step >= scenario.world.horizon
    terminated = (
        scenario.world.stop_when_all_locked
        and not any(room.accessible or room.restore_remaining for room in rooms)
    )
    next_id = before.next_task_id
    spawn_events: list[TaskEvent] = []
    if not (truncated or terminated):
        next_id, spawn_events = spawn_tasks(
            scenario, agents, tasks, next_id, rng, scenario.tasks.spawn_probability
        )

    norm = NormState(
        detached=scenario.norm.detached_rooms(scenario, rooms, agents, tasks),
        witnessed=witnesses(before.agents, violators),
        violated=tuple(i in violators for i in range(count)),
        central_sanctioned=tuple(i in penalised for i in range(count)),
        peer_sanctioned=tuple(n > 0 for n in peer_received),
    )
    after = WorldState(step, rooms, tuple(agents), tasks, norm, next_id, terminated, truncated)
    record = EnforcementRecord(
        detached_agents=before.norm.detached_agents,
        violators=violators,
        central_sanctioned=penalised,
        individual_sanctions=individual,
        group_sanctions=group,
        central_detected=detected,
        central_missed=missed,
        peer_edges=peer_edges,
        peer_sanctions_received=tuple(peer_received),
        sanction_requests=frozenset(
            i for i, outcome in enumerate(outcomes) if isinstance(outcome.executed, Sanction)
        ),
    )
    return StepResult(
        before=before,
        after=after,
        outcomes=outcomes,
        rewards=ledger.freeze(),
        events=tuple(task_events) + tuple(room_events) + tuple(spawn_events),
        enforcement=record,
        institutional_cost=(individual + group) * enforcement.central_cost_per_sanction,
    )
