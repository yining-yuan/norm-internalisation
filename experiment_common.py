"""Shared plumbing for the runs: configs, seeds, checkpoints, continuation and evaluation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml

from environment.configuration import MODES, build_environment  # noqa: F401  (re-exported)
from environment.scenario import PEER_REGIMES  # noqa: F401  (re-exported)

# Training and evaluation go through train.py and evaluation.py.
import train as train_mod
from utilities.file_names import regime_name
from agents.agent import set_arm
from evaluation import (
    load_agents_from_checkpoints,
    evaluate_many_seeds_with_loaded_agents,
    model_filename_for,
)


# --------------------------------------------------------------------------- #
# Config + seeds
# --------------------------------------------------------------------------- #

def load_cfg(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def paired_train_seeds(cfg: Dict[str, Any], n_seeds: Optional[int] = None,
                       start: int = 0) -> List[int]:
    """The shared seed set every regime is trained/evaluated on (paired design).

    Priority: explicit n_seeds arg -> cfg['training']['n_seeds'] ->
    len(cfg['training']['seeds']). When a count is given we generate
    [start, start+1, ...] so all regimes share identical seeds.
    """
    training = cfg.get("training", {})
    if n_seeds is None:
        n_seeds = training.get("n_seeds")
    if n_seeds is not None:
        return [int(start + i) for i in range(int(n_seeds))]
    seeds = training.get("seeds", [0, 1, 2])
    if isinstance(seeds, list):
        return [int(s) for s in seeds]
    if isinstance(seeds, int):
        return [int(seeds)]
    if isinstance(seeds, str):
        return [int(s.strip()) for s in seeds.split(",") if s.strip()]
    return [0, 1, 2]


def make_eval_seeds(n_eval_seeds: int, start: int = 1000) -> List[int]:
    return [int(start + i) for i in range(int(n_eval_seeds))]


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    try:
        torch.manual_seed(int(seed))
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# What the continuation logs per episode
# --------------------------------------------------------------------------- #

# Per-episode keys logged by continue_training (all come from train.run_episode's info).
CONTINUATION_LOG_KEYS = [
    # headline
    "vr", "pooled_vr", "total_violations", "total_antecedents", "antf",
    "average_task_completed", "average_task_success_rate", "reward",
    # enforcement channels -- must all be 0 in E^{not S}
    "psf", "csf", "psr", "sanc_actions",
    # environment cost of non-compliance
    "total_room_locks", "room_lock_counts", "forced_out_by_lock",
    "total_inaccessible_attempts", "inacc_penalty_sum",
    # per-agent vectors (JSON strings) for the pooled-vs-mean VR gap
    "agent_violations", "agent_antecedents",
    # raw per-agent compliance counts and room-level counts (metrics.RAW_COUNT_KEYS)
    "agent_complied_by_norm", "agent_complied_by_sanction", "agent_central_sanctioned",
    "agent_sanction_actions", "room_bound_steps", "room_violation_steps",
    "individual_sanctions", "group_sanctions",
    # critic / intrinsic-penalty diagnostics (both arms; 0 in the critic-off arm)
    "ss_applied_sum", "ss_hat_taken_mean", "ss_ant_steps",
    "ss_hat_ant_comply_mean", "ss_hat_ant_noncomply_mean",
    "ss_viol_steps", "ss_hat_viol_mean", "ss_hat_noviol_mean",
    "ss_ant_comply_steps", "ss_ant_noncomply_steps",
    # further diagnostics of the critic
    "ss_applied_noviol_sum", "ss_update_corr_mean", "ss_n_updates",
    "ss_lag_attached_sum", "ss_lag_dropped_sum", "ss_lag_on_viol_frac",
]

def learner_config_of(agent) -> Dict[str, Any]:
    """The hyperparameters an agent's learner actually runs with."""
    return agent.learner.hyperparameters()


def params_hash(state: Optional[Dict[str, Any]]) -> str:
    """sha256 over a name -> tensor mapping (deterministic byte order)."""
    import hashlib
    h = hashlib.sha256()
    if state is None:
        return "none"
    for k, v in state.items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def agents_hashes(agents) -> Dict[str, str]:
    """Joint hash of all agents' policy params and of all agents' critic params."""
    import hashlib
    hp, hc = hashlib.sha256(), hashlib.sha256()
    for ag in agents:
        hp.update(params_hash(ag.learner.state_dict()).encode())
        hc.update(params_hash(ag.critic.net.state_dict() if ag.critic is not None else None).encode())
    return {"policy": hp.hexdigest(), "critic": hc.hexdigest()}


# --------------------------------------------------------------------------- #
# Checkpoints / training orchestration
# --------------------------------------------------------------------------- #

def checkpoint_dir(training_cfg: Dict[str, Any], regime: str) -> Path:
    return Path(training_cfg.get("save_dir", "models")) / regime_name(regime)


def checkpoints_exist(regime: str, env_cfg: Dict[str, Any],
                      training_cfg: Dict[str, Any], seed: int) -> bool:
    save_dir = checkpoint_dir(training_cfg, regime)
    model_fn = model_filename_for(regime, env_cfg, training_cfg, int(seed))
    n = int(env_cfg["num_agents"])
    return all((save_dir / f"agent_{i}_{model_fn}").exists() for i in range(n))


def ensure_trained(regimes: List[str], env_cfg: Dict[str, Any],
                   training_cfg: Dict[str, Any], seeds: List[int],
                   *, force: bool = False, wandb_silent: bool = True) -> None:
    """Train (regime, seed) pairs whose checkpoints are missing.

    A runner asks for a set of regimes on the shared seed set; a missing model is
    trained with train.train_one_regime, exactly as in a normal run.
    """
    for regime in regimes:
        for seed in seeds:
            if (not force) and checkpoints_exist(regime, env_cfg, training_cfg, seed):
                print(f"[train] skip {regime} seed={seed} (checkpoints present)")
                continue
            print(f"[train] training {regime} seed={seed} ...")
            train_mod.train_one_regime(regime, env_cfg, training_cfg, int(seed),
                                       wandb_silent=wandb_silent)


# --------------------------------------------------------------------------- #
# Evaluation over the shared seed set (returns per-seed summaries for pairing)
# --------------------------------------------------------------------------- #

def evaluate_regime(regime: str, env_cfg: Dict[str, Any], training_cfg: Dict[str, Any],
                    train_seeds: List[int], eval_seeds: List[int], *,
                    mode: str = "enforce",
                    overrides: Optional[Dict[str, Any]] = None,
                    out_dir: str, tag: str,
                    eval_epsilon: float = 0.0,
                    verbose: bool = False) -> Dict[int, Dict[str, Any]]:
    """Evaluate `regime` across the shared train-seed set in environment `mode`.

    Returns {train_seed: summary_dict}, where each summary is the mean over the
    eval-seed episodes for that model. Runners pair across train_seeds.
    Detailed per-episode rows are written to CSV via evaluation.py.
    """
    per_seed: Dict[int, Dict[str, Any]] = {}
    for ts in train_seeds:
        agents = load_agents_from_checkpoints(regime, env_cfg, training_cfg, int(ts))
        env = build_environment(env_cfg, regime, mode=mode, overrides=overrides,
                                evaluation_mode=True)
        summary = evaluate_many_seeds_with_loaded_agents(
            regime=regime,
            env_cfg=env_cfg,
            agents=agents,
            train_seed=int(ts),
            eval_seeds=eval_seeds,
            eval_epsilon=float(eval_epsilon),
            verbose=verbose,
            out_dir=out_dir,
            tag=tag,
            env=env,
        )
        per_seed[int(ts)] = summary
        print(f"[eval:{mode}] {regime} seed={ts} vr={summary['vr']:.4f} "
              f"tc={summary['avg_total_tasks_completed']:.3f} csf={summary['csf']:.3f} "
              f"psf={summary['psf']:.3f}")
    return per_seed


def paired_array(per_seed: Dict[int, Dict[str, Any]], metric: str,
                 train_seeds: List[int]) -> List[float]:
    """Extract a seed-aligned array of `metric` for the given train_seeds."""
    return [float(per_seed.get(int(s), {}).get(metric, float("nan"))) for s in train_seeds]


# --------------------------------------------------------------------------- #
# Continuation: keep learning from a checkpoint in any environment
# --------------------------------------------------------------------------- #

def continue_training(regime: str, env_cfg: Dict[str, Any], training_cfg: Dict[str, Any],
                      train_seed: int, *,
                      mode: str,
                      n_episodes: int,
                      overrides: Optional[Dict[str, Any]] = None,
                      apply_self_sanction: Optional[bool] = None,
                      log_keys: Optional[List[str]] = None,
                      save_dir: Optional[Any] = None,
                      frozen: bool = False,
                      print_config: bool = False,
                      meta: Optional[Dict[str, Any]] = None) -> List[Dict[str, float]]:
    """Load the checkpoint of (regime, train_seed) and keep learning for `n_episodes` in the
    environment selected by `mode`. Returns one dict per episode with the `log_keys`.
    """
    if log_keys is None:
        log_keys = CONTINUATION_LOG_KEYS

    seed_everything(int(train_seed) + 7777)
    agents = load_agents_from_checkpoints(regime, env_cfg, training_cfg, int(train_seed))
    # Arm. By default a checkpoint that carries a critic applies it iff the env is
    # sanction-free (the agent enforces on itself in E^{not S}). The critic is
    # FROZEN in every continuation arm: with no sanctions in E^{not S} its targets
    # would all be 0, so a critic left learning drifts towards 0 and the
    # critic-off arm's s_hat diagnostics would measure a decaying critic, not the
    # trained one.
    # `apply_self_sanction` picks the arm explicitly: False and True run the control and the
    # treatment from the same checkpoint, so the contrast is paired within the checkpoint.
    ss_apply = (mode == "no_sanction") if apply_self_sanction is None else bool(apply_self_sanction)
    has_critic = agents[0].critic is not None
    arm = "frozen" if frozen else ("critic_on" if (ss_apply and has_critic) else "critic_off")
    # 'frozen': the policy acts in E^{not S} exactly as at the end of enforcement
    # and never changes. The update loop still runs on the same schedule, so the
    # policy hash at the end must equal the hash at episode 0 (checked by the
    # caller via meta['hash_end']).
    set_arm(agents, arm)

    h0 = agents_hashes(agents)
    # Provenance for the caller: learner settings per agent, parameter hashes of policy and
    # critic at episode 0 and at the end, updates per agent.
    if meta is not None:
        meta["learner_per_agent"] = [learner_config_of(a) for a in agents]
        meta["hash0"] = h0
        meta["training_cfg_learner"] = dict(training_cfg.get(agents[0].learner.name, {}) or {})
    if print_config:
        a0 = agents[0]
        print(f"[continue_training] regime={regime} seed={train_seed} mode={mode} arm={arm}"
              f" beta={a0.critic.beta if has_critic else None} "
              f"critic_in_ckpt={has_critic}")
        print(f"[continue_training] {a0.learner.name}: {learner_config_of(a0)}")
        print(f"[continue_training] training_cfg['{a0.learner.name}'] = "
              f"{training_cfg.get(a0.learner.name)}")
        print(f"[continue_training] params@ep0 policy={h0['policy'][:16]} critic={h0['critic'][:16]}")

    env = build_environment(env_cfg, regime, mode=mode, overrides=overrides,
                            evaluation_mode=False, seed=int(train_seed) + 7777)

    trajectory: List[Dict[str, float]] = []
    for ep in range(int(n_episodes)):
        _, info = train_mod.run_episode(env, agents, training=True)
        row = {"episode": int(ep)}
        for k in log_keys:
            v = info.get(k, 0.0)
            if isinstance(v, (list, tuple, dict)):
                row[k] = json.dumps(v)          # per-agent / per-room vectors
            else:
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    row[k] = v
        trajectory.append(row)

    if meta is not None:
        meta["hash_end"] = agents_hashes(agents)
        meta["n_updates_per_agent"] = [int(a.n_updates) for a in agents]
        meta["beta"] = float(agents[0].critic.beta) if has_critic else float("nan")

    # Saved in the layout of the training checkpoints, so load_agents_from_checkpoints reads
    # them back when training_cfg['save_dir'] points here.
    if save_dir is not None:
        out = Path(save_dir) / regime_name(regime)
        out.mkdir(parents=True, exist_ok=True)
        model_fn = model_filename_for(regime, env_cfg, training_cfg, int(train_seed))
        for i, ag in enumerate(agents):
            train_mod.save_agent(ag, str(out / f"agent_{i}_{model_fn}"))
    return trajectory
