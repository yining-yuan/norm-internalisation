"""The self-sanction critic: predicts the sanction an agent would incur for each action.

`agents.agent.Agent` decides when the critic learns and when its prediction is applied; this
module holds the network, its training data and its update.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from environment.encoding import ObsLayout
from agents.learner import stream_seed

# Optimisation settings. Values present in the learner's own config block (same
# key names) take precedence over these, and `training.self_sanction_critic`
# over both.
DEFAULTS = dict(lr=3e-4, epochs=4, mini_batch_size=64, rollout_length=256, max_grad_norm=1.0)

TRAIN_APPLY_MODES = ("none", "always", "gap")
INPUT_MODES = ("full", "antecedent")


def critic_settings(training_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Optimisation settings for the critic, resolved from the training config."""
    algorithm = str(training_cfg.get("algorithm", "ppo")).lower()
    learner_cfg = training_cfg.get(algorithm, {}) or {}
    settings = dict(DEFAULTS)
    settings.update({k: learner_cfg[k] for k in DEFAULTS if k in learner_cfg})
    settings.update(training_cfg.get("self_sanction_critic", {}) or {})
    return settings


class SelfSanctionCritic:
    def __init__(
        self,
        agent_id: int,
        layout: ObsLayout,
        seed: int,
        *,
        beta: float = 1.0,
        beta_train: float | None = None,
        train_apply: str = "none",
        input_mode: str = "full",
        peer_lag: bool = False,
        lr: float = 3e-4,
        epochs: int = 4,
        mini_batch_size: int = 64,
        rollout_length: int = 256,
        max_grad_norm: float = 1.0,
    ) -> None:
        self.beta = float(beta)
        # Enforcement-phase arm. 'none', the setting of the paper (Section
        # "Self-Sanction Critic"): the critic only learns and never touches
        # the reward while the authority is present. 'always': also subtract
        # beta_train * s_hat every step, which double-counts whenever the real
        # sanction fired. 'gap': subtract it only on steps where no real sanction
        # fired, filling the authority's coverage gap without double-counting.
        self.train_apply = str(train_apply or "none").lower()
        if self.train_apply not in TRAIN_APPLY_MODES:
            raise ValueError(f"self_sanction_train_apply must be one of {TRAIN_APPLY_MODES}")
        self.beta_train = float(beta if beta_train is None else beta_train)
        # Peer sanctions are retrospective: a peer that sanctions at step t+1
        # punishes what it witnessed at step t, so the peer penalty arrives one
        # step after the violating (o_t, a_t). With `peer_lag` the peer part of
        # the regression target is attached to the previous step instead. Only
        # the critic's target changes; the agent's reward is untouched.
        # This is the target of the paper, Section "Self-Sanction Critic":
        # y_t = lambda_c X^SC_t + lambda_p X^SP_{t+1}.
        self.peer_lag = bool(peer_lag)
        self.epochs = int(epochs)
        self.mini_batch_size = int(mini_batch_size)
        self.buffer_size = int(rollout_length)
        self.max_grad_norm = float(max_grad_norm)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # The critic must not disturb the policy's random streams: when it is
        # not applied, a run with a critic must reproduce the run without one
        # exactly. It is built under a forked torch stream and shuffles its
        # minibatches with its own numpy generator.
        self.rng = np.random.default_rng(stream_seed(seed, agent_id))
        with torch.random.fork_rng(devices=[]):
            self.net = nn.Sequential(
                nn.Linear(layout.obs_size, 64), nn.ReLU(),
                nn.Linear(64, 64), nn.ReLU(),
                nn.Linear(64, layout.num_actions)
            )
        self.net = self.net.to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=float(lr))
        # 'antecedent' input: the critic sees only the room in which the norm
        # is detached for the agent (`ObsLayout.detached_room`), zeros elsewhere. The
        # policy's input is unaffected.
        self.input_mode = str(input_mode or "full").lower()
        if self.input_mode not in INPUT_MODES:
            raise ValueError(f"self_sanction_input must be one of {INPUT_MODES}")
        self.mask = None
        if self.input_mode == "antecedent":
            m = np.zeros(layout.obs_size, dtype=np.float32)
            m[layout.detached_room] = 1.0
            self.mask = torch.as_tensor(m, device=self.device)
        self.reset()

    # --------- Prediction ---------
    def predict(self, obs) -> torch.Tensor:
        """s_hat(o, .) >= 0 for every action."""
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            if self.mask is not None:
                x = x * self.mask
            # max(0, s_hat) of the paper's reward: the prediction can only penalise.
            return self.net(x)[0].clamp(min=0.0)

    def split_target(self, central: float, peer: float) -> tuple[float, float]:
        """(sanction attributed to this step's action, sanction attributed to the
        previous step's action)."""
        if self.peer_lag:
            return central, peer
        return central + peer, 0.0

    # --------- Training data ---------
    def reset(self) -> None:
        self.buf_obs: list = []
        self.buf_actions: list = []
        self.buf_targets: list = []
        self.buf_violated: list = []

    def record(self, obs, action: int, target: float, lagged: float, violated: bool):
        """Store one regression example. Returns (attached, on_violation,
        dropped): how much lagged sanction was attached to the previous
        example, how much of that landed on a violating step, and how much was
        dropped because the buffer had just been emptied."""
        attached = on_violation = dropped = 0.0
        lagged = float(max(0.0, lagged))
        if lagged > 0.0:
            if self.buf_targets:
                self.buf_targets[-1] += lagged
                attached = lagged
                if self.buf_violated[-1]:
                    on_violation = lagged
            else:
                dropped = lagged
        self.buf_obs.append(np.asarray(obs, np.float32))
        self.buf_actions.append(int(action))
        self.buf_targets.append(float(max(0.0, target)))
        self.buf_violated.append(bool(violated))
        return attached, on_violation, dropped

    def update(self, learn: bool) -> float | None:
        """Once a full buffer is collected, regress on it (if `learn`) and start
        a new one. Returns the last minibatch loss when it trained."""
        # The buffer D_i of the paper holds L = `rollout_length` steps: the critic is
        # fitted to it every L steps and the buffer is then emptied.
        if len(self.buf_obs) < self.buffer_size:
            return None
        loss_value = None
        if learn:
            device = self.device
            obs = torch.as_tensor(np.asarray(self.buf_obs), dtype=torch.float32, device=device)
            actions = torch.as_tensor(np.asarray(self.buf_actions), dtype=torch.long, device=device)
            targets = torch.as_tensor(np.asarray(self.buf_targets), dtype=torch.float32, device=device)
            n = len(self.buf_obs)
            for _ in range(self.epochs):
                idxs = np.arange(n)
                self.rng.shuffle(idxs)
                for start in range(0, n, self.mini_batch_size):
                    mb = torch.as_tensor(idxs[start:start + self.mini_batch_size],
                                         dtype=torch.long, device=device)
                    mb_obs = obs.index_select(0, mb)
                    if self.mask is not None:
                        mb_obs = mb_obs * self.mask
                    # Regression on the sanctions actually received while enforcement is present:
                    # s_hat(o, a) ~ E[lambda_c X^SC + lambda_p X^SP | o, a].
                    # The critic's loss in the paper, Section "Self-Sanction Critic":
                    # L(phi_i) = E_{(o,a,y) ~ D_i} [(s_hat(o, a) - y)^2].
                    pred = self.net(mb_obs).gather(1, actions.index_select(0, mb).unsqueeze(1)).squeeze(1)
                    loss = F.mse_loss(pred, targets.index_select(0, mb))
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    loss_value = float(loss.item())
        self.reset()
        return loss_value

    # --------- Checkpoint ---------
    def checkpoint(self) -> dict[str, Any]:
        return {"state_dict": self.net.state_dict(), "beta": self.beta,
                "input": self.input_mode, "peer_lag": self.peer_lag}
