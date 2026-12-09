"""The environment: a scenario, the current state and a private random stream."""

from __future__ import annotations

from collections.abc import Sequence
from random import Random

from environment.actions import Action
from environment.scenario import Scenario
from environment.state import WorldState
from environment.transitions import StepResult, advance, initial_state


class Environment:
    """Every random draw the world makes comes from this object's own
    generator, so nothing outside it (policy sampling, critic initialisation,
    the global `random` module) can change which tasks spawn."""

    def __init__(self, scenario: Scenario, *, seed: int = 0) -> None:
        self.scenario = scenario
        self._random = Random(seed)
        self._state = initial_state(scenario, self._random)

    @property
    def state(self) -> WorldState:
        return self._state

    @property
    def num_agents(self) -> int:
        return self.scenario.world.num_agents

    @property
    def num_rooms(self) -> int:
        return self.scenario.world.num_rooms

    def reset(self, *, seed: int | None = None) -> WorldState:
        """Start a new episode. With `seed` the random stream restarts from it;
        without, the stream continues, so successive episodes differ."""
        if seed is not None:
            self._random = Random(int(seed))
        self._state = initial_state(self.scenario, self._random)
        return self._state

    def step(self, actions: Sequence[Action]) -> StepResult:
        result = advance(self._state, tuple(actions), self.scenario, self._random)
        self._state = result.after
        return result
