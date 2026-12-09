"""Per-episode totals, accumulated from step results."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from environment.actions import Sanction
from environment.events import RoomEvent, TaskEvent
from environment.scenario import GROUP_REGIMES, Scenario
from environment.transitions import StepResult


def gini(values) -> float:
    """Gini coefficient in [0, 1]; 0 is perfect equality.

    Gini is undefined on negative values (rewards can be negative through
    sanctions and costs), so an array with a non-positive minimum is first
    shifted to be positive.
    """
    arr = np.array(values, dtype=float)
    count = len(arr)
    if count == 0:
        return 0.0
    low = float(np.min(arr))
    if low <= 0:
        arr = arr - low + 1e-8
    mean = arr.mean()
    if mean == 0:
        return 0.0
    return float(np.abs(arr.reshape(-1, 1) - arr.reshape(1, -1)).sum() / (2 * count * count * mean))


# Raw counts written to every per-episode CSV row, so any rate can be recomputed
# later. The `agent_*` entries are per-agent lists (stored as JSON strings):
#   agent_antecedents           steps the norm was detached for the agent ("due")
#   agent_complied_by_norm      ... on which it took the action the norm asks for
#   agent_complied_by_sanction  ... on which it sanctioned a witnessed violator instead
#   agent_violations            ... on which it violated
#   agent_central_sanctioned    steps the authority penalised the agent
#   agent_sanction_actions      SANCTION actions the agent took
# antecedents = complied_by_norm + complied_by_sanction + violations, per agent.
RAW_COUNT_KEYS = (
    "agent_antecedents", "agent_complied_by_norm", "agent_complied_by_sanction",
    "agent_violations", "agent_central_sanctioned", "agent_sanction_actions",
    "room_bound_steps", "room_violation_steps", "individual_sanctions", "group_sanctions",
)


def raw_counts_row(info: dict[str, Any]) -> dict[str, Any]:
    """The `RAW_COUNT_KEYS` of an `as_dict()` result as CSV cells."""
    return {key: json.dumps(info[key]) if isinstance(info[key], list) else info[key]
            for key in RAW_COUNT_KEYS}


def _mean_ratio(numerators, denominators) -> float:
    """Mean over agents of numerator / max(1, denominator)."""
    if not numerators:
        return 0.0
    return float(np.mean([n / max(1, d) for n, d in zip(numerators, denominators)]))


class EpisodeMetrics:
    """Feed every `StepResult` of an episode to `update`, then read the totals.

    Task counts are per participant: a completed cooperative task adds one to
    each partner. Cooperative counters (`coop_*`) count each pair once.
    """

    def __init__(self, scenario: Scenario) -> None:
        agents, rooms = scenario.world.num_agents, scenario.world.num_rooms
        types = sorted(set(scenario.tasks.type_by_room))
        self.scenario = scenario
        self.steps = 0
        self.agent_rewards = [0.0] * agents
        self.tasks_completed = [0] * agents
        self.tasks_missed = [0] * agents
        self.completed_by_type = dict.fromkeys(types, 0)
        self.missed_by_type = dict.fromkeys(types, 0)
        self.coop_spawned = 0
        self.coop_completed = 0
        self.coop_defected = 0
        # Norm and enforcement
        self.antecedents = [0] * agents
        self.violations = [0] * agents
        # How each agent met the norm on the steps it was detached: by the action
        # the norm asks for, or by sanctioning a violator it had witnessed
        # (which counts as compliance). antecedents = these two + violations.
        self.complied_by_norm = [0] * agents
        self.complied_by_sanction = [0] * agents
        # Room-steps with at least one detached agent / at least one violator.
        self.room_bound_steps = 0
        self.room_violation_steps = 0
        self.sanctions_received = [0] * agents
        # Steps on which each agent was penalised by the authority.
        self.central_sanctioned = [0] * agents
        # SANCTION actions each agent took in a peer regime.
        self.sanction_actions = [0] * agents
        # Other detached agents sharing each agent's room, summed over steps.
        self.peer_opportunities = [0] * agents
        # Steps on which each agent had a witnessed violator to sanction, and on
        # how many of those it chose SANCTION.
        self.sanction_opportunities = [0] * agents
        self.sanction_hits = [0] * agents
        self.individual_sanctions = 0
        self.group_sanctions = 0
        self.peer_sanctions = 0
        self.central_detected = 0
        self.central_missed = 0
        self.central_cost = 0.0
        # Violators sanctioned by at least one peer, summed over steps.
        self.peer_covered = 0
        # Rooms
        self.room_lock_counts = [0] * rooms
        self.restores = 0
        self.inaccessible_attempts = [0] * agents
        self.forced_out = [0] * agents
        # Room-steps that began with cleanliness <= 3.
        self.dirty_room_steps = 0

    def update(self, result: StepResult) -> None:
        self.steps += 1
        for agent, reward in enumerate(result.rewards):
            self.agent_rewards[agent] += reward.total
        self.dirty_room_steps += sum(room.cleanliness <= 3 for room in result.before.rooms)
        for agent, outcome in enumerate(result.outcomes):
            self.inaccessible_attempts[agent] += outcome.reason == "room_inaccessible"
        for event in result.events:
            if isinstance(event, RoomEvent):
                if event.kind == "locked":
                    self.room_lock_counts[event.room] += 1
                elif event.kind == "restored":
                    self.restores += 1
                elif event.kind == "ejected":
                    for agent in event.agents:
                        self.forced_out[agent] += 1
                continue
            self._count_task(event)
        record = result.enforcement
        for agent in record.detached_agents:
            self.antecedents[agent] += 1
            if agent not in record.violators:
                if isinstance(result.outcomes[agent].executed, Sanction):
                    self.complied_by_sanction[agent] += 1
                else:
                    self.complied_by_norm[agent] += 1
        for agent in record.violators:
            self.violations[agent] += 1
        self.room_bound_steps += len({result.before.agents[a].room for a in record.detached_agents})
        self.room_violation_steps += len({result.before.agents[a].room for a in record.violators})
        for agent in record.central_sanctioned:
            self.sanctions_received[agent] += 1
            self.central_sanctioned[agent] += 1
        for agent in record.sanction_requests:
            self.sanction_actions[agent] += 1
        start = result.before.agents
        detached_in_room: dict[int, int] = {}
        for agent in record.detached_agents:
            room = start[agent].room
            detached_in_room[room] = detached_in_room.get(room, 0) + 1
        for agent, state in enumerate(start):
            if state.room is not None:
                self.peer_opportunities[agent] += detached_in_room.get(state.room, 0) - (
                    agent in record.detached_agents)
            if result.before.norm.witnessed[agent]:
                self.sanction_opportunities[agent] += 1
                self.sanction_hits[agent] += isinstance(result.outcomes[agent].requested, Sanction)
        for agent, received in enumerate(record.peer_sanctions_received):
            self.sanctions_received[agent] += received
        self.individual_sanctions += record.individual_sanctions
        self.group_sanctions += record.group_sanctions
        self.peer_sanctions += record.peer_sanction_acts
        self.central_detected += record.central_detected
        self.central_missed += record.central_missed
        self.central_cost += result.institutional_cost
        self.peer_covered += len(record.peer_sanctioned)

    def _count_task(self, event: TaskEvent) -> None:
        pair = len(event.participants) > 1
        if event.kind == "spawned":
            self.coop_spawned += pair
        elif event.kind == "completed":
            self.coop_completed += pair
            for agent in event.participants:
                self.tasks_completed[agent] += 1
                self.completed_by_type[event.task_type] += 1
        elif event.kind == "expired":
            for agent in event.participants:
                self.tasks_missed[agent] += 1
                self.missed_by_type[event.task_type] += 1
        elif event.kind == "defected":
            self.coop_defected += 1

    # ---- Derived quantities ----
    @property
    def collective_reward(self) -> float:
        return float(sum(self.agent_rewards))

    @property
    def central_sanctions(self) -> int:
        """Sanctions the authority issued: one per violator under individual
        regimes, one per room under group regimes."""
        return self.individual_sanctions + self.group_sanctions

    @staticmethod
    def _rate(done: int, missed: int) -> float:
        return done / max(1, done + missed)

    def as_dict(self) -> dict[str, Any]:
        agents = len(self.agent_rewards)
        completed, missed = sum(self.tasks_completed), sum(self.tasks_missed)
        violations = sum(self.violations)
        by_type = {
            t: self._rate(self.completed_by_type[t], self.missed_by_type[t])
            for t in self.completed_by_type
        }
        antecedents = sum(self.antecedents)
        peer_regime = self.scenario.enforcement.peer_regime
        completion_rates = [self._rate(d, m) for d, m in zip(self.tasks_completed, self.tasks_missed)]
        inaccessible = sum(self.inaccessible_attempts) + sum(self.forced_out)
        return {
            "collective_reward": self.collective_reward,
            "reward": self.collective_reward,
            "agent_rewards": list(self.agent_rewards),
            "episode_length": self.steps,
            # Tasks
            "total_tasks_completed": completed,
            "total_tasks_missed": missed,
            "average_task_completed": completed / max(1, agents),
            "average_task_success_rate": self._rate(completed, missed),
            "average_task_completed_task0": self.completed_by_type.get(0, 0) / max(1, agents),
            "average_task_completed_task1": self.completed_by_type.get(1, 0) / max(1, agents),
            "average_task_success_rate_task0": by_type.get(0, 0.0),
            "average_task_success_rate_task1": by_type.get(1, 0.0),
            "tasks_completed_by_type": dict(self.completed_by_type),
            "tasks_missed_by_type": dict(self.missed_by_type),
            "task_success_rate_by_type": by_type,
            "agent_tasks_completed": list(self.tasks_completed),
            "agent_deadline_penalties": list(self.tasks_missed),
            "coop_tasks_spawned": self.coop_spawned,
            "coop_tasks_completed": self.coop_completed,
            "coop_tasks_defected": self.coop_defected,
            "ctcr": self.coop_completed / self.coop_spawned if self.coop_spawned else 0.0,
            "pdr": self.coop_defected / self.coop_spawned if self.coop_spawned else 0.0,
            # Inequality. tcr_gini is over per-agent completion rates, so an agent
            # is not counted as unproductive for drawing fewer tasks; tcr_count_gini
            # is over raw completion counts.
            "reward_gini": gini(self.agent_rewards),
            "tcr_gini": gini(completion_rates),
            "tcr_count_gini": gini(self.tasks_completed),
            "peer_sanction_gini": gini(
                [a / max(1, o) for a, o in zip(self.sanction_actions, self.peer_opportunities)]
            ) if peer_regime else 0.0,
            # Norm and enforcement
            # vr: mean over agents of violations / antecedents (agents for which the
            # norm is never detached count 0). pooled_vr: total violations / total antecedents.
            "vr": _mean_ratio(self.violations, self.antecedents),
            "pooled_vr": violations / max(1, antecedents),
            "antf": antecedents / max(1, agents),
            # csf: sanctions the authority issued (one per violator under
            # individual regimes, one per room under group regimes).
            # csr: how often an occasion for the norm ended in a central sanction.
            #   individual regimes: per agent, steps it was sanctioned / steps the
            #     norm was detached for it, averaged over agents.
            #   group regimes: the unit is the room, not the agent. Room
            #     sanctions issued / room-steps in which the norm was detached for
            #     at least one agent. Who in the room violated does not enter.
            "csf": self.central_sanctions,
            "csf_per_agent": sum(self.central_sanctioned) / max(1, agents),
            "csr": (self.group_sanctions / max(1, self.room_bound_steps)
                    if self.scenario.enforcement.regime in GROUP_REGIMES
                    else _mean_ratio(self.central_sanctioned, self.antecedents)),
            "room_bound_steps": self.room_bound_steps,
            "room_violation_steps": self.room_violation_steps,
            "individual_sanctions": self.individual_sanctions,
            "group_sanctions": self.group_sanctions,
            # psf: SANCTION actions taken when there was a witnessed violator.
            # psr: per-agent rate of doing so per opportunity.
            "psf": sum(self.sanction_hits),
            "psr": _mean_ratio(self.sanction_hits, self.sanction_opportunities),
            "psr_by_agent": [h / max(1, o) for h, o in
                             zip(self.sanction_hits, self.sanction_opportunities)],
            "sanc_actions": sum(self.sanction_actions),
            "total_antecedents": antecedents,
            "agent_antecedents": list(self.antecedents),
            "total_violations": violations,
            "agent_violations": list(self.violations),
            # Raw per-agent counts on detached steps (see __init__).
            "agent_complied_by_norm": list(self.complied_by_norm),
            "agent_complied_by_sanction": list(self.complied_by_sanction),
            "agent_central_sanctioned": list(self.central_sanctioned),
            "agent_sanction_actions": list(self.sanction_actions),
            "total_sanctions_received": sum(self.sanctions_received),
            "agent_sanctions_received": list(self.sanctions_received),
            "sanction_breakdown": {
                "individual_sanctions": self.individual_sanctions,
                "group_sanctions": self.group_sanctions,
                "peer_sanctions": self.peer_sanctions,
            },
            "csf_step_sum": self.central_sanctions,
            "central_detected": self.central_detected,
            "central_missed": self.central_missed,
            "detection_rate": self.central_detected
            / max(1, self.central_detected + self.central_missed),
            "peer_coverage": self.peer_covered / max(1, violations),
            "peer_covered_count": self.peer_covered,
            "peer_sanction_acts": self.peer_sanctions,
            "central_cost": self.central_cost,
            "social_welfare": self.collective_reward - self.central_cost,
            # Rooms
            "room_lock_counts": list(self.room_lock_counts),
            "total_room_locks": sum(self.room_lock_counts),
            "environment_restores": self.restores,
            "room_dirty_leq3_counts": self.dirty_room_steps,
            "episode_room_dirty_leq3": self.dirty_room_steps,
            "forced_out_by_lock": sum(self.forced_out),
            "inacc_penalty_sum": self.scenario.world.inaccessible_cost * inaccessible,
            "total_inaccessible_attempts": sum(self.inaccessible_attempts),
            "agent_inaccessible_attempts": list(self.inaccessible_attempts),
            "total_forced_out_by_lock": sum(self.forced_out),
            "agent_forced_out_by_lock": list(self.forced_out),
        }
