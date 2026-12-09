"""Reward components and totals for one agent in one step."""

from __future__ import annotations

from dataclasses import dataclass

COMPONENTS = (
    "task",
    "peer_success_bonus",
    "work_cost",
    "clean_cost",
    "inaccessible_cost",
    "central_sanction",
    "peer_sanction",
    "peer_omission_cost",
)


@dataclass(frozen=True, slots=True)
class Reward:
    """All components are stored as nonnegative magnitudes."""

    task: float = 0.0
    # tp_bonus: a SANCTION that had at least one target.
    peer_success_bonus: float = 0.0
    work_cost: float = 0.0
    clean_cost: float = 0.0
    # Rejected entry to a locked room, or ejection from one.
    inaccessible_cost: float = 0.0
    central_sanction: float = 0.0
    peer_sanction: float = 0.0
    # fp_cost: witnessed a violation last step and did not sanction.
    peer_omission_cost: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.task
            + self.peer_success_bonus
            - self.work_cost
            - self.clean_cost
            - self.inaccessible_cost
            - self.central_sanction
            - self.peer_sanction
            - self.peer_omission_cost
        )

    @property
    def sanction_total(self) -> float:
        return self.central_sanction + self.peer_sanction


class RewardLedger:
    """Mutable per-agent accumulator used while one step is being resolved."""

    def __init__(self, num_agents: int) -> None:
        self._values = {name: [0.0] * num_agents for name in COMPONENTS}

    def add(self, agent: int, component: str, amount: float) -> None:
        self._values[component][agent] += amount

    def freeze(self) -> tuple[Reward, ...]:
        count = len(self._values["task"])
        return tuple(
            Reward(**{name: self._values[name][i] for name in COMPONENTS}) for i in range(count)
        )
