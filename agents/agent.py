"""Agents: a learner, optionally with a self-sanction critic.

This is the only module that constructs learners.
"""

from __future__ import annotations

import os
import random
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from environment.encoding import ObsLayout
from agents.learner import Learner, Transition, stream_seed
from agents.ppo import PPOLearner
from agents.self_sanction import SelfSanctionCritic, critic_settings

# To add an algorithm, write a `agents.learner.Learner` subclass and register it here. The config
# selects it with `training.algorithm` and configures it in `training.<name>:`.
LEARNERS: dict[str, type[Learner]] = {
    "ppo": PPOLearner,
}

# What each arm does with the critic and the reward.
#   learn       critic regresses on external sanctions, is not applied (enforcement training)
#   critic_on   critic frozen, beta * s_hat subtracted from the reward
#   critic_off  critic frozen, not applied
#   frozen      critic frozen, not applied, and the policy itself never changes
# Written into every checkpoint and required on load: a checkpoint without it, or
# with another value, is refused.
CHECKPOINT_FORMAT = 2

ARMS = ("learn", "critic_on", "critic_off", "frozen")


# An Agent sits between the environment and its learner. Each step it may subtract an
# intrinsic penalty from the reward before the learner sees it: the critic's prediction,
# when the arm applies it (`set_arm`).
class Agent:
    def __init__(self, learner: Learner, critic: SelfSanctionCritic | None = None,
                 *, use_wandb: bool = False) -> None:
        self.learner = learner
        self.critic = critic
        self.agent_id = learner.agent_id
        self.use_wandb = bool(use_wandb)
        self.learn = True       # the critic regresses on external sanctions
        self.apply = False      # the critic's prediction is subtracted from the reward
        self._act_info: Any = None
        self.reset_buffers()
        self.reset_episode_diagnostics()

    @property
    def self_sanction(self) -> bool:
        return self.critic is not None

    @property
    def n_updates(self) -> int:
        return self.learner.n_updates

    def reset_buffers(self) -> None:
        """Drop collected experience everywhere (learned parameters are kept)."""
        self.learner.reset()
        if self.critic is not None:
            self.critic.reset()
        # Penalty subtracted and violation flag of each transition handed to
        # the learner since its last update.
        self._applied: list[float] = []
        self._violated: list[bool] = []

    def reset_episode_diagnostics(self) -> None:
        """Per-episode critic / intrinsic-penalty diagnostics, read by train.run_episode.

        applied_sum    total intrinsic penalty this episode
        shat_taken_*   s_hat(o, a_taken) over all steps (critic present, any arm)
        ant_comply_* / ant_noncomply_*
                       s_hat(o, a_taken) on steps where the norm was detached for the agent,
                       split by whether the taken action satisfies the norm
        viol_* / noviol_*   the same, split by the environment's violation flag
        """
        self.diag = dict(applied_sum=0.0, n_steps=0,
                         shat_taken_sum=0.0, ant_steps=0,
                         ant_comply_sum=0.0, ant_comply_n=0,
                         ant_noncomply_sum=0.0, ant_noncomply_n=0,
                         viol_sum=0.0, viol_n=0, noviol_sum=0.0, noviol_n=0,
                         # intrinsic penalty subtracted on NON-violating steps
                         applied_noviol_sum=0.0,
                         # per learner update: corr(penalty subtracted, violation flag);
                         # number of updates
                         upd_corr_sum=0.0, upd_corr_n=0, upd_n=0,
                         # lagged peer target: magnitude attached to the previous step, how
                         # much of it landed on a violating step, and magnitude dropped
                         # because the critic's buffer had just been emptied
                         lag_attached_sum=0.0, lag_on_viol_sum=0.0, lag_dropped_sum=0.0)

    # --------- Acting ---------
    def act(self, obs, mask, *, explore: bool) -> int:
        action = self.learner.act(obs, mask, explore=explore)
        self._act_info = self.learner.act_info
        return action

    def seed_eval(self, seed: int) -> None:
        self.learner.seed_eval(seed)

    # --------- Experience ---------
    def observe(self, t: Transition, *, central_sanction: float = 0.0, peer_sanction: float = 0.0,
                violated: bool = False, complied: bool | None = None) -> None:
        """Take in one step. `central_sanction` / `peer_sanction` are the external
        sanction magnitudes received this step (the critic's regression target).
        `violated` is the agent's own violation flag. `complied` is None when the
        norm was not detached for the agent, else whether its action satisfied the norm."""
        if t.act_info is None:
            t.act_info = self._act_info
        d = self.diag
        d['n_steps'] += 1
        reward = t.reward
        applied = 0.0
        critic = self.critic
        target = lagged = 0.0
        if critic is not None:
            target, lagged = critic.split_target(central_sanction, peer_sanction)
            s_hat = float(critic.predict(t.obs)[int(t.action)].item())
            d['shat_taken_sum'] += s_hat
            if violated:
                d['viol_sum'] += s_hat; d['viol_n'] += 1
            else:
                d['noviol_sum'] += s_hat; d['noviol_n'] += 1
            if complied is not None:
                d['ant_steps'] += 1
                if complied:
                    d['ant_comply_sum'] += s_hat; d['ant_comply_n'] += 1
                else:
                    d['ant_noncomply_sum'] += s_hat; d['ant_noncomply_n'] += 1
            # Self-sanction: the frozen critic's prediction for the action taken is subtracted from
            # the reward, in place of the sanctions that are no longer there.
            # The reward of the paper, Section "Self-Sanction Critic":
            # R = R^Env - beta * max(0, s_hat(o, a)).
            if self.apply:
                beta, fire = critic.beta, True
            elif critic.train_apply == 'always':
                beta, fire = critic.beta_train, True
            elif critic.train_apply == 'gap':
                # only where no real sanction landed -> no double-counting
                beta, fire = critic.beta_train, (float(target) <= 0.0)
            else:
                beta, fire = 0.0, False
            pen = beta * s_hat if fire else 0.0
            if fire:
                reward = float(reward) - pen
                applied += pen
            d['applied_sum'] += pen
        if not violated:
            d['applied_noviol_sum'] += applied
        if critic is not None:
            attached, on_violation, dropped = critic.record(t.obs, t.action, target, lagged, violated)
            d['lag_attached_sum'] += attached
            d['lag_on_viol_sum'] += on_violation
            d['lag_dropped_sum'] += dropped
        t.reward = float(reward)
        self._deliver(t, applied, violated)

    def _deliver(self, t: Transition, applied: float, violated: bool) -> None:
        self.learner.observe(t)
        self._applied.append(float(applied))
        self._violated.append(bool(violated))


    # --------- Learning ---------
    def update(self) -> dict[str, Any] | None:
        log = self.learner.update()
        if log is not None:
            d = self.diag
            applied = np.asarray(self._applied, dtype=np.float64)
            violated = np.asarray(self._violated, dtype=np.float64)
            if len(applied) and applied.std() > 0 and violated.std() > 0:
                d['upd_corr_sum'] += float(np.corrcoef(applied, violated)[0, 1])
                d['upd_corr_n'] += 1
            d['upd_n'] += 1
            self._applied, self._violated = [], []
        if self.critic is not None:
            loss = self.critic.update(self.learn)
            if log is not None:
                log["loss/self_sanction"] = loss
        return log


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #

def learner_class(training_cfg: Mapping[str, Any]) -> type[Learner]:
    name = str(training_cfg.get("algorithm", "ppo")).lower()
    if name not in LEARNERS:
        raise ValueError(f"Unsupported algorithm: {name!r}. Choose one of {sorted(LEARNERS)}.")
    return LEARNERS[name]


def critic_options(training_cfg: Mapping[str, Any]) -> dict[str, Any] | None:
    """The critic's behavioural options from the `training:` block, or None when
    `self_sanction` is off."""
    if not training_cfg.get("self_sanction", False):
        return None
    return dict(
        beta=float(training_cfg.get("self_sanction_beta", 1.0)),
        beta_train=training_cfg.get("self_sanction_beta_train"),
        train_apply=str(training_cfg.get("self_sanction_train_apply", "none")),
        input_mode=str(training_cfg.get("self_sanction_input", "full")),
        peer_lag=bool(training_cfg.get("self_sanction_peer_lag", False)),
    )


_FROM_CONFIG = object()


def make_agent(agent_id: int, layout: ObsLayout, training_cfg: Mapping[str, Any], seed: int,
               *, use_wandb: bool = False, critic: Any = _FROM_CONFIG) -> Agent:
    """Build one agent. `critic` overrides the config: None for no critic, or a
    dict of `SelfSanctionCritic` options."""
    cls = learner_class(training_cfg)
    # Each agent starts its networks from its own point in the global streams.
    stream = stream_seed(seed, agent_id)
    random.seed(stream)
    np.random.seed(stream)
    torch.manual_seed(stream)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(stream)
    learner = cls(agent_id, layout, training_cfg.get(cls.name, {}) or {}, seed)
    options = critic_options(training_cfg) if critic is _FROM_CONFIG else critic
    critic_obj = None
    if options is not None:
        critic_obj = SelfSanctionCritic(agent_id, layout, seed, **options,
                                        **critic_settings(training_cfg))
    return Agent(learner, critic_obj, use_wandb=use_wandb)


def make_agents(env, training_cfg: Mapping[str, Any], seed: int, *, use_wandb: bool = False,
                critic: Any = _FROM_CONFIG) -> list[Agent]:
    layout = ObsLayout(env.num_rooms)
    return [make_agent(i, layout, training_cfg, seed, use_wandb=use_wandb, critic=critic)
            for i in range(env.num_agents)]


def set_arm(agents: Sequence[Agent], arm: str) -> None:
    """Put every agent in one of `ARMS`."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm '{arm}'. Choose one of {ARMS}.")
    for agent in agents:
        agent.learn = arm == "learn"
        agent.apply = arm == "critic_on"
        if arm != "learn" and agent.critic is not None:
            agent.critic.train_apply = "none"
        if arm == "frozen":
            agent.learner.freeze()


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #

def save_agent(agent: Agent, filepath) -> None:
    dirpath = os.path.dirname(str(filepath))
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    data = {
        "format": CHECKPOINT_FORMAT,
        "algorithm": agent.learner.name,
        "learner": agent.learner.state_dict(),
        "obs_size": agent.learner.obs_size,
        "action_size": agent.learner.action_size,
        "agent_id": agent.agent_id,
    }
    # The critic is saved so the sanction-free continuation can freeze and apply it.
    if agent.critic is not None:
        data["critic"] = agent.critic.checkpoint()
    torch.save(data, filepath)
    print(f"Saved agent ({data['algorithm']}) to {filepath}")


def load_agent(filepath, agent_id: int, layout: ObsLayout, training_cfg: Mapping[str, Any],
               seed: int) -> Agent:
    """Rebuild an agent from a checkpoint. The learner's settings come from
    `training_cfg`; whether there is a critic, and its options, come from the
    checkpoint."""
    ckpt = torch.load(filepath, map_location="cpu")
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{filepath} was not written by this version of the code "
                         f"(format {ckpt.get('format')!r}, expected {CHECKPOINT_FORMAT}). "
                         "Old checkpoints are not usable; retrain.")
    expected = learner_class(training_cfg).name
    if str(ckpt.get("algorithm")).lower() != expected:
        raise ValueError(f"{filepath} holds a '{ckpt.get('algorithm')}' learner, "
                         f"but the config asks for '{expected}'")
    saved = ckpt.get("critic")
    options = None
    if saved is not None:
        options = dict(beta=float(saved.get("beta", 1.0)), input_mode=saved.get("input", "full"),
                       peer_lag=bool(saved.get("peer_lag", False)))
    agent = make_agent(agent_id, layout, training_cfg, seed, critic=options)
    agent.learner.load_state_dict(ckpt["learner"])
    if saved is not None:
        agent.critic.net.load_state_dict(saved["state_dict"])
    return agent


# --------------------------------------------------------------------------- #
# One environment step for all agents
# --------------------------------------------------------------------------- #

def choose_actions(agents: Sequence[Agent], obs, masks, *, explore: bool) -> list[int]:
    return [agent.act(obs[i], masks[i], explore=explore) for i, agent in enumerate(agents)]


def observe_step(agents: Sequence[Agent], obs, masks, actions, rewards, result, next_obs,
                 next_masks, scenario) -> None:
    """Hand every agent its transition for the step that produced `result`.
    `rewards` are the rewards the learners should see (the environment's, or
    those after a baseline mechanism adjusted them)."""
    layout = ObsLayout(scenario.world.num_rooms)
    after = result.after
    terminated = bool(after.terminated)
    truncated = bool(after.truncated) and not terminated
    record = result.enforcement
    detached = result.before.norm.detached
    for i, agent in enumerate(agents):
        room = detached[i]
        complied = None if room is None else scenario.norm.complies(room, layout.decode(actions[i]))
        transition = Transition(obs[i], int(actions[i]), rewards[i], next_obs[i],
                                terminated, truncated, masks[i], next_masks[i])
        agent.observe(transition,
                      central_sanction=result.rewards[i].central_sanction,
                      peer_sanction=result.rewards[i].peer_sanction,
                      violated=i in record.violators, complied=complied)
