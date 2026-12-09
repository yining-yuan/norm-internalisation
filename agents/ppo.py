"""Proximal Policy Optimisation for discrete actions (independent learners)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_

from agents.learner import Learner, Transition, stream_seed

DEFAULTS = dict(
    lr=3e-4, gamma=0.99, gae_lambda=0.95, rollout_length=256, epochs=4, mini_batch_size=64,
    clip_coef=0.2, entropy_coef=0.02, value_coef=0.5, max_grad_norm=1.0, vf_clip_coef=0.5,
    eval_action="sample",
)


class ActorCritic(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, output_dim)
        )
        self.critic = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor):
        return self.actor(x), self.critic(x)


class PPOLearner(Learner):
    """Collects `rollout_length` transitions, then runs clipped-objective updates
    on them and starts a new rollout."""

    name = "ppo"

    def __init__(self, agent_id, layout, cfg, seed):
        super().__init__(agent_id, layout, cfg, seed)
        unknown = sorted(set(cfg) - set(DEFAULTS) - {"log_every"})
        if unknown:
            raise ValueError(f"Unknown ppo config keys: {unknown}")
        c = {**DEFAULTS, **cfg}
        self.gamma = float(c["gamma"])
        self.lam = float(c["gae_lambda"])
        self.rollout_length = int(c["rollout_length"])
        self.epochs = int(c["epochs"])
        self.mini_batch_size = int(c["mini_batch_size"])
        self.clip_coef = float(c["clip_coef"])
        self.entropy_coef = float(c["entropy_coef"])
        self.value_coef = float(c["value_coef"])
        self.max_grad_norm = float(c["max_grad_norm"])
        self.vf_clip_coef = float(c["vf_clip_coef"])

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ac = ActorCritic(self.obs_size, self.action_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.ac.parameters(), lr=float(c["lr"]))

        # Evaluation acts by sampling from the policy ('sample', the policy PPO
        # optimises) or by its mode ('greedy'). Sampling draws from a dedicated
        # generator so evaluating never advances the training random stream.
        self.eval_action = str(c["eval_action"] or "sample").lower()
        if self.eval_action not in ("sample", "greedy"):
            raise ValueError(f"eval_action must be 'sample' or 'greedy', got {c['eval_action']!r}")
        self.eval_gen = torch.Generator()
        self.seed_eval(stream_seed(seed, agent_id))
        self.reset()

    # --------- Acting ---------
    def seed_eval(self, seed: int) -> None:
        self.eval_gen.manual_seed(stream_seed(seed, self.agent_id))

    def _dist_value(self, obs: torch.Tensor, mask: torch.Tensor | None = None):
        logits, value = self.ac(obs)
        if mask is not None:
            logits = logits.masked_fill(mask < 0.5, -1e9)
        return torch.distributions.Categorical(logits=logits), value.squeeze(-1)

    def act(self, obs, mask, *, explore: bool) -> int:
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            m = torch.as_tensor(mask, dtype=torch.float32, device=self.device).unsqueeze(0)
            dist, value = self._dist_value(x, m)
            if explore:
                action = dist.sample()
            elif self.eval_action == "sample":
                action = torch.multinomial(dist.probs.cpu(), 1, generator=self.eval_gen)[0].to(self.device)
            else:
                action = torch.argmax(dist.logits, dim=-1)
            logprob = dist.log_prob(action)
        # Needed again at update time; travels with the transition.
        self.act_info = (float(logprob.item()), float(value.item()))
        return int(action.item())

    def policy_logits(self, obs):
        return self.ac.actor(obs)

    # --------- Rollout storage ---------
    def reset(self) -> None:
        self.buf_obs: list = []
        self.buf_actions: list = []
        self.buf_logprobs: list = []
        self.buf_rewards: list = []
        self.buf_dones: list = []
        self.buf_values: list = []
        self.buf_next_values: list = []
        # Reapplied in the update so the update distribution matches the
        # distribution the action was drawn from.
        self.buf_masks: list = []

    def observe(self, t: Transition) -> None:
        with torch.no_grad():
            if t.act_info is None:
                x = torch.as_tensor(t.obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                m = torch.as_tensor(t.mask, dtype=torch.float32, device=self.device).unsqueeze(0)
                dist, value = self._dist_value(x, m)
                logprob = float(dist.log_prob(torch.as_tensor([int(t.action)], device=self.device)).item())
                value = float(value.item())
            else:
                logprob, value = t.act_info
            # A true ending is worth 0 afterwards. A time-limit cut still
            # bootstraps from V(next_obs): the observation has no clock, so
            # treating the cut as an ending would give one observation
            # different value targets.
            if t.terminated:
                next_value = 0.0
            else:
                nx = torch.as_tensor(t.next_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                next_value = float(self._dist_value(nx)[1].item())
        self.buf_obs.append(np.asarray(t.obs, np.float32))
        self.buf_actions.append(int(t.action))
        self.buf_rewards.append(float(t.reward))
        self.buf_dones.append(bool(t.done))
        self.buf_logprobs.append(float(logprob))
        self.buf_values.append(float(value))
        self.buf_next_values.append(float(next_value))
        self.buf_masks.append(np.asarray(t.mask, np.float32))

    # --------- Learning ---------
    def _compute_gae(self):
        rewards = np.asarray(self.buf_rewards, dtype=np.float32)
        dones = np.asarray(self.buf_dones, dtype=np.bool_)
        values = np.asarray(self.buf_values, dtype=np.float32)
        next_values = np.asarray(self.buf_next_values, dtype=np.float32)

        adv = np.zeros_like(rewards, dtype=np.float32)
        last_adv = 0.0
        for t in reversed(range(len(rewards))):
            # next_values[t] is already 0 after a true ending and V(next_obs)
            # after a time-limit cut; `dones` only stops the recursion at the
            # episode boundary.
            nonterm = 0.0 if dones[t] else 1.0
            delta = rewards[t] + self.gamma * next_values[t] - values[t]
            last_adv = delta + self.gamma * self.lam * nonterm * last_adv
            adv[t] = last_adv
        returns = values + adv
        return adv, returns

    def update(self) -> dict[str, Any] | None:
        if len(self.buf_obs) < self.rollout_length:
            return None

        device = self.device
        obs = torch.as_tensor(np.asarray(self.buf_obs), dtype=torch.float32, device=device)
        actions = torch.as_tensor(np.asarray(self.buf_actions), dtype=torch.long, device=device)
        old_logprobs = torch.as_tensor(np.asarray(self.buf_logprobs), dtype=torch.float32, device=device)
        values = torch.as_tensor(np.asarray(self.buf_values), dtype=torch.float32, device=device)
        action_masks = torch.as_tensor(np.asarray(self.buf_masks), dtype=torch.float32, device=device)

        advantages_np, returns_np = self._compute_gae()
        advantages = torch.as_tensor(advantages_np, dtype=torch.float32, device=device)
        returns = torch.as_tensor(returns_np, dtype=torch.float32, device=device)
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        total_policy_loss = total_value_loss = total_entropy = total_kl = total_clipfrac = 0.0
        total_steps = 0
        n = len(self.buf_obs)
        for _ in range(self.epochs):
            idxs = np.arange(n)
            np.random.shuffle(idxs)
            for start in range(0, n, self.mini_batch_size):
                mb_idx_t = torch.as_tensor(idxs[start:start + self.mini_batch_size],
                                           dtype=torch.long, device=device)
                mb_obs = obs.index_select(0, mb_idx_t)
                mb_actions = actions.index_select(0, mb_idx_t)
                mb_old_logprobs = old_logprobs.index_select(0, mb_idx_t)
                mb_adv = advantages.index_select(0, mb_idx_t)
                mb_returns = returns.index_select(0, mb_idx_t)
                mb_old_values = values.index_select(0, mb_idx_t)
                mb_action_masks = action_masks.index_select(0, mb_idx_t)

                dist, value_pred = self._dist_value(mb_obs, mb_action_masks)
                new_logprobs = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logprobs - mb_old_logprobs)
                clipped_ratio = torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                policy_loss = -(torch.min(ratio * mb_adv, clipped_ratio * mb_adv)).mean()

                value_pred_clipped = mb_old_values + (value_pred - mb_old_values).clamp(
                    -self.vf_clip_coef, self.vf_clip_coef)
                v_loss_unclipped = (value_pred - mb_returns).pow(2)
                v_loss_clipped = (value_pred_clipped - mb_returns).pow(2)
                value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip_grad_norm_(self.ac.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = (mb_old_logprobs - new_logprobs).mean().abs()
                    clipfrac = torch.mean((torch.abs(ratio - 1.0) > self.clip_coef).float())

                bs = mb_idx_t.numel()
                total_steps += int(bs)
                total_policy_loss += float(policy_loss.item()) * bs
                total_value_loss += float(value_loss.item()) * bs
                total_entropy += float(entropy.item()) * bs
                total_kl += float(approx_kl.item()) * bs
                total_clipfrac += float(clipfrac.item()) * bs

        self.reset()
        self.n_updates += 1
        b = max(1, total_steps)
        return {
            "loss/policy": total_policy_loss / b,
            "loss/value": total_value_loss / b,
            "loss/entropy": total_entropy / b,
            "opt/lr": float(self.optimizer.param_groups[0]["lr"]),
            "approx_kl": total_kl / b,
            "clipfrac": total_clipfrac / b,
            "train/updates": int(self.n_updates),
        }

    # --------- Parameters and provenance ---------
    def state_dict(self):
        return self.ac.state_dict()

    def load_state_dict(self, state) -> None:
        self.ac.load_state_dict(state)

    def hyperparameters(self) -> dict[str, Any]:
        return {"lr": float(self.optimizer.param_groups[0]["lr"]), "gamma": self.gamma,
                "gae_lambda": self.lam, "rollout_length": self.rollout_length,
                "epochs": self.epochs, "mini_batch_size": self.mini_batch_size,
                "clip_coef": self.clip_coef, "entropy_coef": self.entropy_coef,
                "value_coef": self.value_coef, "max_grad_norm": self.max_grad_norm,
                "vf_clip_coef": self.vf_clip_coef}

    def freeze(self) -> None:
        # With lr = 0 the Adam step is identically zero: the update loop still
        # runs on the same schedule, but the parameters never change.
        for group in self.optimizer.param_groups:
            group["lr"] = 0.0
