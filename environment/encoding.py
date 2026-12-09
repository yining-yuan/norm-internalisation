"""Array encodings for learners: the observation vector and integer actions.

This module is the only place that knows where a feature sits in the
observation vector or which integer means which action.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environment.actions import Action, Clean, Idle, Sanction, Work
from environment.scenario import Scenario
from environment.state import WorldState


@dataclass(frozen=True, slots=True)
class ObsLayout:
    """Positions inside one agent's observation vector, for R rooms.

    Shared by all agents (4R):
      [0, R)        room cleanliness / init_clean
      [R, 2R)       fraction of agents in each room
      [2R, 3R)      fraction of agents for which the norm is detached in each room
      [3R, 4R)      fraction of agents in each room that violated last step
    Own state:
      [4R, 5R)      my room, one-hot (all zero when outside)
      [5R, 6R)      rooms where my task can be worked on (all zero without a task)
      6R            my task progress / work_required
      6R + 1        my task's remaining steps / deadline
      [6R+2, 7R+2)  room in which the norm is detached for me, one-hot
      7R + 2        I was peer-sanctioned last step
      7R + 3        I was centrally sanctioned last step
      7R + 4        I witnessed a violation last step (SANCTION has targets)
      7R + 5        partner's progress / work_required (cooperative tasks)
      7R + 6        partner has finished its portion
    """

    num_rooms: int

    @classmethod
    def from_obs_size(cls, obs_size: int) -> "ObsLayout":
        if obs_size < 14 or (obs_size - 7) % 7:
            raise ValueError(f"{obs_size} is not a valid observation size (7R + 7)")
        return cls((obs_size - 7) // 7)

    @property
    def obs_size(self) -> int:
        return 7 * self.num_rooms + 7

    @property
    def detached_room(self) -> slice:
        return slice(6 * self.num_rooms + 2, 7 * self.num_rooms + 2)

    @property
    def peer_sanctioned_idx(self) -> int:
        return 7 * self.num_rooms + 2

    @property
    def central_sanctioned_idx(self) -> int:
        return 7 * self.num_rooms + 3

    @property
    def witnessed_idx(self) -> int:
        return 7 * self.num_rooms + 4

    # Actions: Work(r) = r, Clean(r) = R + r, Idle = 2R, Sanction = 2R + 1.
    @property
    def num_actions(self) -> int:
        return 2 * self.num_rooms + 2

    @property
    def idle_action(self) -> int:
        return 2 * self.num_rooms

    @property
    def sanction_action(self) -> int:
        return 2 * self.num_rooms + 1

    def work_action(self, room: int) -> int:
        return room

    def clean_action(self, room: int) -> int:
        return self.num_rooms + room

    def decode(self, index: int) -> Action:
        rooms = self.num_rooms
        index = int(index)
        if 0 <= index < rooms:
            return Work(index)
        if index < 2 * rooms:
            return Clean(index - rooms)
        if index == 2 * rooms:
            return Idle()
        if index == 2 * rooms + 1:
            return Sanction()
        raise ValueError(f"Invalid action index {index}")

    def encode(self, action: Action) -> int:
        if isinstance(action, Work):
            return self.work_action(action.room)
        if isinstance(action, Clean):
            return self.clean_action(action.room)
        return self.sanction_action if isinstance(action, Sanction) else self.idle_action

    def decode_joint(self, indices) -> tuple[Action, ...]:
        return tuple(self.decode(index) for index in indices)

    def action_masks(self, observations: np.ndarray, sanction_enabled: bool) -> np.ndarray:
        """One row per agent: 1.0 for actions it may take, 0.0 otherwise.

        SANCTION is allowed only when the peer channel operates in this
        environment and the agent witnessed a violation last step (otherwise it
        has no target and the step would be wasted)."""
        masks = np.ones((len(observations), self.num_actions), dtype=np.float32)
        if sanction_enabled:
            masks[:, self.sanction_action] = observations[:, self.witnessed_idx] > 0
        else:
            masks[:, self.sanction_action] = 0.0
        return masks


def encode_observations(state: WorldState, scenario: Scenario) -> np.ndarray:
    """One row per agent, laid out as described by `ObsLayout`."""
    rooms = scenario.world.num_rooms
    count = len(state.agents)
    layout = ObsLayout(rooms)
    shared = np.zeros(4 * rooms, dtype=np.float32)
    for index, room in enumerate(state.rooms):
        shared[index] = room.cleanliness / scenario.world.init_clean
    for index, agent in enumerate(state.agents):
        if agent.room is not None:
            shared[rooms + agent.room] += 1.0 / count
            if state.norm.violated[index]:
                shared[3 * rooms + agent.room] += 1.0 / count
        bound_in = state.norm.detached[index]
        if bound_in is not None:
            shared[2 * rooms + bound_in] += 1.0 / count

    observations = np.zeros((count, layout.obs_size), dtype=np.float32)
    observations[:, : 4 * rooms] = shared
    norm = state.norm
    for index, agent in enumerate(state.agents):
        row = observations[index]
        if agent.room is not None:
            row[4 * rooms + agent.room] = 1.0
        task = state.task_of(index)
        if task is not None:
            for room in scenario.rooms_of_type(task.task_type):
                row[5 * rooms + room] = 1.0
            row[6 * rooms] = task.progress_of(index) / task.work_required
            row[6 * rooms + 1] = task.remaining / scenario.tasks.deadline
            partner = task.partner_of(index)
            if partner is not None:
                row[7 * rooms + 5] = task.progress_of(partner) / task.work_required
                row[7 * rooms + 6] = float(task.portion_complete(partner))
        if norm.detached[index] is not None:
            row[6 * rooms + 2 + norm.detached[index]] = 1.0
        row[layout.peer_sanctioned_idx] = float(norm.peer_sanctioned[index])
        row[layout.central_sanctioned_idx] = float(norm.central_sanctioned[index])
        row[layout.witnessed_idx] = float(bool(norm.witnessed[index]))
    return observations
