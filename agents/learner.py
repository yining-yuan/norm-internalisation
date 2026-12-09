"""The interface every learning algorithm implements."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from environment.encoding import ObsLayout


def stream_seed(seed: int, agent_id: int) -> int:
    """Seed of one agent's random streams. Spaced so that no two (seed, agent)
    pairs coincide."""
    return int(seed) * 1000 + int(agent_id)


@dataclass(slots=True)
class Transition:
    """One agent's experience of one environment step.

    `terminated` is a true ending; `truncated` means the episode was only cut by
    the time limit, so the value of `next_obs` still counts. The masks are 1.0
    for allowed actions and 0.0 for disallowed ones. `act_info` is whatever the
    learner left in `Learner.act_info` when it chose `action`.
    """

    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    terminated: bool
    truncated: bool
    mask: np.ndarray
    next_mask: np.ndarray
    act_info: Any = None

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


# To add an algorithm, subclass `Learner`, register it in `agents.agent.LEARNERS` and give it a
# `training.<name>:` block in the config. Nothing in the training or evaluation code depends
# on which learner is running.
class Learner:
    """One agent's policy and the rule that improves it.

    `cfg` is the `training.<name>:` block. `seed` is the run seed; use
    `stream_seed(seed, agent_id)` for private random streams. The global torch,
    numpy and `random` streams are already seeded for this agent when the
    constructor runs.
    """

    name: ClassVar[str]

    def __init__(self, agent_id: int, layout: ObsLayout, cfg: Mapping[str, Any], seed: int) -> None:
        self.agent_id = int(agent_id)
        self.layout = layout
        self.obs_size = layout.obs_size
        self.action_size = layout.num_actions
        # Updates performed so far.
        self.n_updates = 0
        # Set by `act`; copied into the Transition for that action. A learner
        # that needs something from action time at learning time (PPO: the
        # log-probability and value) puts it here, because `observe` may be
        # called later than the next `act`.
        self.act_info: Any = None

    def act(self, obs: np.ndarray, mask: np.ndarray, *, explore: bool) -> int:
        """Choose an action. `explore=True` while training; `False` when
        evaluating, where the learner applies its own evaluation rule."""
        raise NotImplementedError

    def observe(self, transition: Transition) -> None:
        """Take in one transition. No learning happens here."""
        raise NotImplementedError

    def update(self) -> dict[str, Any] | None:
        """Learn if enough experience has been collected. Returns a log dict
        when an update was performed, otherwise None."""
        raise NotImplementedError

    def reset(self) -> None:
        """Drop experience collected so far (not the learned parameters)."""
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        """Learned parameters, as a flat name -> tensor mapping."""
        raise NotImplementedError

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        raise NotImplementedError

    def hyperparameters(self) -> dict[str, Any]:
        """The settings this learner actually runs with (for provenance)."""
        raise NotImplementedError

    def freeze(self) -> None:
        """Stop the policy from changing. Collection and `update` calls go on
        as before, so a frozen run follows the same schedule as a learning one."""
        raise NotImplementedError

    def seed_eval(self, seed: int) -> None:
        """Restart the random stream used when acting with `explore=False`."""

    def policy_logits(self, obs):
        """Differentiable action logits for a batch of observations. Only
        needed by callers that differentiate through the policy."""
        raise NotImplementedError(f"{type(self).__name__} has no policy logits")
