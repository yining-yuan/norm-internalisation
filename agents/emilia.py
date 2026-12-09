"""EMIL-I-A: norm salience, and compliance by rule once the norm is internalised.

Villatoro, Andrighetto, Conte & Sabater-Mir, "Self-Policing Through Norm Internalization",
JASSS 18(2):2 (2015). Ported from the paper (Sections 4.8-4.22, Table 1, Algorithm 2); the
authors released no code for the internalisation module. The reward is never modified.
"""
from __future__ import annotations

import numpy as np


class EMILIA:
    name = "emilia"
    apply_after_withdrawal = True   # salience and the internalised norm outlive the sanctions

    # Weights of the social cues that move an agent's salience:
    #   C    own compliance (+1) or violation (-1) when the norm is detached for the agent
    #   O    share of the other agents that complied
    #   NPD  share of the other agents that violated and were not sanctioned (lowers the salience)
    #   P    punishments, a cost without a normative message
    #   S    sanctions observed or received, per violation
    #   E    norm invocations (educational messages)
    # The environment's penalties depend on the norm and are announced to the target, so they
    # count as sanctions (S). There are no bare punishments or messages: P = E = 0.
    W_C, W_O, W_NPD, W_P, W_S, W_E = 0.99, 0.33, 0.66, 0.33, 0.99, 0.99   # Table 1
    EVAL_TOL = 10            # calculation repetition tolerance (4.22)
    ACTIVATION = 0.5         # norm activation value = initial salience (footnote 2)
    EPS = 1e-9

    # phi keeps the salience in [0, 1]. The paper derives it from "the maximum and minimum value
    # of the weighted normative cues"; taken as that range, 3.63 - (-1.65) = 5.28.
    def __init__(self, phi: float = 5.28):
        self.phi = float(phi)
        self.sal = None          # persistent across episodes and across the withdrawal
        self.eval = None         # consecutive identical decisions
        self.last = None         # the last decision when detached: +1 comply, -1 violate, 0 none
        self.intern = None
        self._pending = None     # violators of the previous step awaiting peer sanctions

    def reset(self, env):
        n = int(env.num_agents)
        if self.sal is None:
            self.sal = np.full(n, self.ACTIVATION, dtype=np.float64)
            self.eval = np.zeros(n, dtype=np.int64)
            self.last = np.zeros(n, dtype=np.int64)
            self.intern = np.zeros(n, dtype=bool)
        self._peer = bool(getattr(env.scenario.enforcement, "peer_active", False))
        self._pending = None

    # --------- internalised norm: the complying action is executed, not chosen ---------
    def force(self, masks, state, layout):
        # "The decision to comply is no longer evaluated, but simply executed" (5.35): the complying
        # action is forced whenever the norm is detached for the agent, with or without sanctions.
        # Sanctioning others is not part of the rule and stays with the learned policy.
        for i, room in enumerate(state.norm.detached):
            if self.intern[i] and room is not None:
                masks[i, :] = 0.0
                masks[i, layout.clean_action(room)] = 1.0
        return masks

    # --------- salience, decision counter, gate ---------
    def _enforcement_cues(self, violators, sanctioned, n):
        """(NPD, S) for each agent, from one step's violators and who of them was
        sanctioned."""
        npd = np.zeros(n)
        s = np.zeros(n)
        if not violators:
            return npd, s
        # Every other agent is a neighbour: the observation reports violations in every room.
        # Under group sanctions only the sanctioned violators count towards S.
        unpunished = violators - sanctioned
        share = len(violators & sanctioned) / len(violators)
        for i in range(n):
            npd[i] = len(unpunished - {i}) / max(1, n - 1)
            s[i] = share
        return npd, s

    def adjust(self, rewards, result):
        record = result.enforcement
        n = len(rewards)
        detached, violators = set(record.detached_agents), set(record.violators)
        compliers = detached - violators
        central = set(record.central_sanctioned)

        if self._peer:
            # A peer sanction arrives one step after the violation it answers, so NPD and S of a
            # step are settled on the following step, once the peers have answered.
            npd, s = np.zeros(n), np.zeros(n)
            if self._pending is not None:
                prev_violators, prev_central = self._pending
                npd, s = self._enforcement_cues(
                    prev_violators, prev_central | set(record.peer_sanctioned), n)
            self._pending = (violators, central)
        else:
            npd, s = self._enforcement_cues(violators, central, n)

        for i in range(n):
            c = 1.0 if i in compliers else (-1.0 if i in violators else 0.0)
            o = len(compliers - {i}) / max(1, n - 1)
            # Sal <- clip(Sal + weighted cues / phi, 0, 1)
            cue = self.W_C * c + self.W_O * o - self.W_NPD * npd[i] + self.W_S * s[i]
            self.sal[i] = float(np.clip(self.sal[i] + cue / self.phi, 0.0, 1.0))

            # Until the norm is internalised the agent decides by cost-benefit calculation, which here
            # is the PPO policy learning from the sanctioned reward. Count how often in a row that
            # calculation returned the same decision.
            if i in detached and not self.intern[i]:
                decision = 1 if i in compliers else -1
                self.eval[i] = self.eval[i] + 1 if decision == self.last[i] else 1
                self.last[i] = decision

            # Internalised: the salience is 1 and the calculation returned the complying decision
            # EVAL_TOL times in a row.
            if (not self.intern[i] and self.sal[i] >= 1.0 - self.EPS
                    and self.eval[i] >= self.EVAL_TOL and self.last[i] == 1):
                self.intern[i] = True
            # De-internalised when the salience falls to 0 (4.22, 5.33). The paper's other condition,
            # a competing norm of higher salience, cannot arise with a single norm.
            elif self.intern[i] and self.sal[i] <= self.EPS:
                self.intern[i] = False
                self.eval[i] = 0
                self.last[i] = 0
        return rewards

    @property
    def internalised_share(self) -> float:
        return float(np.mean(self.intern)) if self.intern is not None else float("nan")
