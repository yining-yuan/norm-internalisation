"""Internal Social Reward (ISR): a model of the social reward, fitted once and then applied.

Rong & Kleiman-Weiner, "Value Internalization: Learning and Generalizing from Social Reward",
Reinforcement Learning Journal 3 (2024), pp. 1060-1071. Ported from the paper (Sections 2-3)
and the authors' code (github.com/friedeggs/social-play, `RewardModel` in figure_1b.py).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from agents.learner import stream_seed


class ISRIntrinsic:
    # The agent optimises U = R_e + P * R_s + (1 - P) * R_i, with P = 1 during socialisation (our
    # enforcement phase) and P = 0 during autonomy (our withdrawal phase). One ISR per learner.
    # It is a learned model, so it has its own hooks (observe, fit, reward) instead of the
    # reset/adjust interface of the other mechanisms.
    name = "isr"
    apply_after_withdrawal = True

    def __init__(self, obs_size: int, action_size: int, device, seed: int, agent_id: int,
                 lr: float = 3e-4, batch_size: int = 1, hidden: int = 64,
                 peer_lag: bool = True, data_fraction: float = 1.0):
        self.device = device
        self.action_size = int(action_size)
        self.batch_size = int(batch_size)
        self.peer_lag = bool(peer_lag)
        # < 1 undertrains the ISR on the first part of the data (the paper's
        # incomplete-internalisation analysis uses 1/12).
        self.data_fraction = float(data_fraction)
        # Initialised and sampled from private random streams, so a run with an ISR reproduces the
        # control run exactly up to the withdrawal.
        stream = stream_seed(seed, agent_id) + 104729
        self._rng = np.random.default_rng(stream)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(stream)
            # As in the authors' code: (state, action) input, one linear output with no clamp,
            # orthogonal(sqrt 2) initialisation. The observation is a vector, so an MLP on
            # [obs, one-hot(action)] replaces their CNN; the hidden width is the policy's (64-64 here,
            # 32-32 in their code).
            layers = [nn.Linear(obs_size + action_size, hidden), nn.ReLU(),
                      nn.Linear(hidden, hidden), nn.ReLU(),
                      nn.Linear(hidden, 1)]
            for layer in layers:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, float(np.sqrt(2)))
                    nn.init.constant_(layer.bias, 0.0)
            self.net = nn.Sequential(*layers).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.fitted = False
        self._o: list = []
        self._a: list = []
        self._r: list = []
        self._can_lag = False     # is the last stored sample from the current episode?

    # --------- socialisation: store (s, a, R_s) ---------
    def begin_episode(self) -> None:
        self._can_lag = False

    def observe(self, obs_np, action: int, central: float, peer: float) -> None:
        """Store one transition. `central` and `peer` are the sanction magnitudes the
        agent received this step; the social reward is their negative."""
        if self.fitted:
            return
        # Socialisation: every transition (s, a, R_s) is stored; the ISR is neither trained nor
        # applied. R_s is the sanction received, a penalty, so the target is signed (their
        # `clip(min=0)` is dropped).
        now = float(central)
        # A peer sanction arrives one step after the violation it punishes, so it is attached to
        # the previous transition. The paper assumes an immediate R_s(s, a, s').
        if self.peer_lag:
            if peer and self._can_lag:
                self._r[-1] -= float(peer)
        else:
            now += float(peer)
        self._o.append(np.asarray(obs_np, dtype=np.float32))
        self._a.append(int(action))
        self._r.append(-now)
        self._can_lag = True

    # --------- end of socialisation: one offline fit ---------
    def _inputs(self, obs: np.ndarray, actions: np.ndarray) -> torch.Tensor:
        x = np.zeros((len(obs), obs.shape[1] + self.action_size), dtype=np.float32)
        x[:, :obs.shape[1]] = obs
        x[np.arange(len(obs)), obs.shape[1] + actions] = 1.0
        return torch.as_tensor(x, device=self.device)

    @staticmethod
    def _balanced_weights(r: np.ndarray) -> np.ndarray:
        """Each class (R_s != 0, R_s == 0) gets half the probability mass; uniform if
        one class is empty."""
        hit = r != 0.0
        n_hit, n_zero = int(hit.sum()), int((~hit).sum())
        if n_hit == 0 or n_zero == 0:
            return np.full(len(r), 1.0 / len(r))
        return np.where(hit, 0.5 / n_hit, 0.5 / n_zero)

    def fit(self) -> dict:
        """Fit the ISR on the stored socialisation data, then fix it for good."""
        n = int(len(self._o) * self.data_fraction)
        stats = dict(n=n, n_sanctioned=0, train_mse=float("nan"), test_mse=float("nan"))
        # Fitted once, when socialisation ends, and never updated again.
        self.fitted = True
        if n < 10:
            return stats
        X = self._inputs(np.asarray(self._o[:n]), np.asarray(self._a[:n]))
        r = np.asarray(self._r[:n], dtype=np.float32)
        R = torch.as_tensor(r, device=self.device)
        self._o, self._a, self._r = [], [], []
        # Chronological 90/10 train/test split.
        cut = n * 9 // 10
        stats["n_sanctioned"] = int((r[:cut] != 0.0).sum())
        w_train = self._balanced_weights(r[:cut])
        # Sanctioned and unsanctioned transitions are drawn equally often: len(train) weighted draws
        # with replacement, then one pass of Adam steps on single samples, by MSE.
        draws = self._rng.choice(cut, size=cut, replace=True, p=w_train)
        idx = torch.as_tensor(draws, dtype=torch.long, device=self.device)
        bs = self.batch_size
        for s in range(0, cut - bs + 1, bs):
            b = idx[s:s + bs]
            loss = nn.functional.mse_loss(self.net(X[b]).squeeze(1), R[b])
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
        with torch.no_grad():
            err = (self.net(X).squeeze(1) - R).pow(2).cpu().numpy()
        stats["train_mse"] = float(np.sum(err[:cut] * w_train))
        stats["test_mse"] = float(np.sum(err[cut:] * self._balanced_weights(r[cut:])))
        return stats

    # --------- autonomy: R_i(s, a) ---------
    def reward(self, obs_np, action: int) -> float:
        # Autonomy: R_i(s, a) of the action taken is added to the reward at every step, with
        # coefficient 1 and no threshold, while the policy keeps learning.
        obs = np.asarray(obs_np, dtype=np.float32)[None]
        with torch.no_grad():
            return float(self.net(self._inputs(obs, np.asarray([int(action)]))).item())
