"""Control: plain PPO, no internal mechanism (the internalisation floor)."""
from __future__ import annotations

from typing import List


class Control:
    name = "control"
    # Is the internal signal kept once the external sanctions are removed? One that persists
    # can sustain compliance; one that is removed lets the behaviour revert.
    apply_after_withdrawal = False  # nothing to keep

    # Called at the start of every episode, after env.reset().
    def reset(self, env):  # noqa: D401
        pass

    # Returns the agents' rewards as the mechanism changes them; `result` is the step's StepResult.
    def adjust(self, rewards: List[float], result) -> List[float]:
        return rewards
