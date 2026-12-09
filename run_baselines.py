"""Enforcement and sanction-free continuation for one compared mechanism.

Usage:  python run_baselines.py --episodes_train 500 --episodes_cont 500 --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import csv
import os
import pathlib
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

# project root on path
ROOT = Path(__file__).resolve().parent
_ROOT = str(ROOT)
sys.path.insert(0, _ROOT)

import experiment_common as rc          # noqa: E402
from agents.agent import choose_actions, make_agents, observe_step, set_arm  # noqa: E402
from environment.encoding import ObsLayout, encode_observations  # noqa: E402
from environment.metrics import EpisodeMetrics  # noqa: E402
from utilities.file_names import environment_name, method_name, regime_name  # noqa: E402
from agents.control import Control  # noqa: E402
from agents.emilia import EMILIA  # noqa: E402
from agents.internal_social_reward import ISRIntrinsic  # noqa: E402

# Same environment and PPO blocks as configurations/<environment>_self_sanction.yaml,
# so the baseline rows are comparable with the critic rows there.
ENV_CONFIGS = {env: ROOT / "configurations" / f"{environment_name(env)}.yaml"
               for env in ("per", "sim", "seq")}


def build_agents(env, training_cfg, seed, self_sanction=False):
    """Learners from the config's own block; the critic (beta = 1) only for the
    self-sanction method."""
    critic = dict(beta=1.0) if self_sanction else None
    return make_agents(env, training_cfg, int(seed), critic=critic)


CKPT_ROOT = ""
ISR_BATCH = 1            # ISR fit batch size (authors' code: 1)
ISR_DATA_FRACTION = 1.0  # < 1 undertrains the ISR (paper Sec. 4.3 uses 1/12)
ISR_PEER_LAG = True      # credit a peer sanction to the step before it arrives; False: to the step it arrives
TRAJ_ROWS: List[Dict] = []   # per-episode records of the sanction-free continuation, every cell of this process


def make_mechanism(name, env, seed):
    if name in ("control", "selfsanction"):
        # selfsanction's intrinsic penalty is applied by the Agent itself (its
        # critic); no external reward modifier needed here.
        return Control()
    if name == "emilia":
        return EMILIA()
    if name == "isr":
        layout = ObsLayout(env.num_rooms)
        obs_size, action_size = layout.obs_size, layout.num_actions
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return [ISRIntrinsic(obs_size, action_size, device, seed=int(seed), agent_id=i,
                             batch_size=ISR_BATCH, data_fraction=ISR_DATA_FRACTION,
                             peer_lag=ISR_PEER_LAG)
                for i in range(env.num_agents)]
    raise ValueError(name)


def run_episode(env, agents, mech, *, training, phase):
    """One episode; `phase` is 'train' or 'withdraw'. Returns {vr, tsr, reward} for the episode."""
    # The mechanism changes the rewards before the learners see them. The ISR (`mech` is then a
    # list of per-agent models) only stores the social reward during enforcement; its models are
    # fitted once in `run_cell` and their prediction is added to the reward after withdrawal.
    is_isr = isinstance(mech, list)           # per-agent learned ISR heads
    keep = (phase == "train") or (mech[0].apply_after_withdrawal if is_isr
                                  else mech.apply_after_withdrawal)
    layout = ObsLayout(env.num_rooms)
    sanction_enabled = env.scenario.enforcement.sanction_action_active
    state = env.reset()
    obs = encode_observations(state, env.scenario)
    masks = layout.action_masks(obs, sanction_enabled)
    metrics = EpisodeMetrics(env.scenario)
    if is_isr:
        for h in mech:
            h.begin_episode()
    else:
        mech.reset(env)
    # EMIL-I-A: an internalised norm is executed, not chosen.
    forces = hasattr(mech, "force")
    if forces:
        masks = mech.force(masks, state, layout)

    N = env.num_agents

    while not state.done:
        actions = choose_actions(agents, obs, masks, explore=training)
        result = env.step(layout.decode_joint(actions))
        metrics.update(result)
        state = result.after
        next_obs = encode_observations(state, env.scenario)
        next_masks = layout.action_masks(next_obs, sanction_enabled)
        rewards = result.reward_totals

        # --- internal mechanism reward modification ---
        if keep:
            if is_isr:
                # U = R_e + P R_s + (1 - P) R_i: the internal reward replaces the
                # social one only once the enforcer is gone.
                if phase == "withdraw":
                    rewards = [rewards[i] + mech[i].reward(obs[i], actions[i])
                               for i in range(N)]
            else:
                rewards = mech.adjust(rewards, result)

        if forces:   # after `adjust`, which may have (de-)internalised the norm
            next_masks = mech.force(next_masks, state, layout)

        if training:
            # Same step hand-off as train.run_episode: the self-sanction critic
            # (if the agents carry one) regresses on the external sanctions.
            observe_step(agents, obs, masks, actions, rewards, result, next_obs, next_masks,
                         env.scenario)
            if is_isr:
                for i in range(N):
                    rw = result.rewards[i]
                    mech[i].observe(obs[i], actions[i], rw.central_sanction, rw.peer_sanction)
            if state.step % 2 == 0:
                for ag in agents:
                    ag.update()
        obs, masks = next_obs, next_masks

    m = metrics.as_dict()
    return {"vr": float(m["vr"]),
            "tsr": float(m["average_task_success_rate"]),
            "reward": float(m["collective_reward"])}


def run_cell(env_name, method, seed, cfg, n_train, n_cont, regime, eval_eps=10):
    env_cfg, training_cfg = cfg["environment"], cfg["training"]
    # Seeded exactly as the main pipeline (train.train_one_regime, then
    # experiment_common.continue_training), so a method that leaves the enforcement
    # phase untouched starts the withdrawal from the same policy as the main pipeline's seed.
    import random
    random.seed(int(seed))
    np.random.seed(int(seed))

    def _tail(xs, frac=5):
        return xs[-max(1, len(xs) // frac):] if xs else []

    is_critic = (method == "selfsanction")

    # ---- train with enforcement (E) ----
    env = rc.build_environment(env_cfg, regime, mode="enforce", evaluation_mode=False,
                               seed=int(seed))
    agents = build_agents(env, training_cfg, seed, self_sanction=is_critic)
    mech = make_mechanism(method, env, seed)
    if is_critic:  # learn the critic from external sanctions; do not apply yet
        set_arm(agents, "learn")
    for _ in range(n_train):
        run_episode(env, agents, mech, training=True, phase="train")

    # ---- ISR: one offline fit on the stored enforcement data, then fixed ----
    isr_test_mse = float("nan")
    if isinstance(mech, list):
        fits = [h.fit() for h in mech]
        isr_test_mse = float(np.mean([f["test_mse"] for f in fits]))
        print(f"      [isr] samples/agent={fits[0]['n']} "
              f"sanctioned(train)={np.mean([f['n_sanctioned'] for f in fits]):.0f} "
              f"balanced test MSE={isr_test_mse:.4f}", flush=True)

    intern_at_removal = getattr(mech, "internalised_share", float("nan"))

    # ---- greedy evaluation in the enforcing environment: task success rate, violation rate, reward ----
    if CKPT_ROOT:
        import train as train_mod
        from evaluation import model_filename_for
        out = pathlib.Path(CKPT_ROOT) / method_name(method) / environment_name(env_name) / regime_name(regime)
        out.mkdir(parents=True, exist_ok=True)
        fn = model_filename_for(regime, cfg["environment"],
                                {**training_cfg, "self_sanction": is_critic}, int(seed))
        for i, ag in enumerate(agents):
            train_mod.save_agent(ag, str(out / f"agent_{i}_{fn}"))

    enf = [run_episode(env, agents, mech, training=False, phase="train")
           for _ in range(eval_eps)]
    tcr_o = float(np.mean([e["tsr"] for e in enf]))
    vr_o = float(np.mean([e["vr"] for e in enf]))
    reward_o = float(np.mean([e["reward"] for e in enf]))

    # ---- withdraw: continue learning with all sanctions removed (E^{not S}) ----
    if is_critic:  # FREEZE the critic and APPLY its prediction as intrinsic penalty
        set_arm(agents, "critic_on")
    rc.seed_everything(int(seed) + 7777)
    env_ns = rc.build_environment(env_cfg, regime, mode="no_sanction", evaluation_mode=False,
                                  seed=int(seed) + 7777)
    traj = [run_episode(env_ns, agents, mech, training=True, phase="withdraw")
            for _ in range(n_cont)]
    vr_traj = [e["vr"] for e in traj]
    tsr_traj = [e["tsr"] for e in traj]
    TRAJ_ROWS.extend(dict(env=env_name, method=method, regime=regime, seed=int(seed), episode=k,
                          vr=e["vr"], average_task_success_rate=e["tsr"], reward=e["reward"])
                     for k, e in enumerate(traj))
    il_cont = float(min(1.0 - v for v in vr_traj)) if vr_traj else float("nan")
    il_at_removal = float(1.0 - vr_traj[0]) if vr_traj else float("nan")
    il_final = float(np.mean([1.0 - v for v in _tail(vr_traj)])) if vr_traj else float("nan")
    tcr_i = float(np.mean(_tail(tsr_traj))) if tsr_traj else float("nan")
    vr_i = float(np.mean(_tail(vr_traj))) if vr_traj else float("nan")
    reward_i = float(np.mean([e["reward"] for e in _tail(traj)])) if traj else float("nan")
    return dict(env=env_name, method=method, seed=int(seed),
                TCR_O=tcr_o, TCR_I=tcr_i, VR_O=vr_o, VR_I=vr_i,
                IL_cont=il_cont, IL_at_removal=il_at_removal, IL_final=il_final,
                reward_O=reward_o, reward_I=reward_i,
                vr_first=vr_traj[0] if vr_traj else float("nan"),
                vr_last=vr_traj[-1] if vr_traj else float("nan"),
                isr_test_mse=isr_test_mse,
                emilia_intern_at_removal=intern_at_removal,
                emilia_intern_final=getattr(mech, "internalised_share", float("nan")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", default="per,sim,seq")
    ap.add_argument("--methods", default="control,emilia,isr,selfsanction")
    ap.add_argument("--isr_batch", type=int, default=1,
                    help="ISR fit batch size (authors' code uses 1)")
    ap.add_argument("--isr_data_fraction", type=float, default=1.0,
                    help="fit the ISR on this leading fraction of the enforcement data "
                         "(1/12 reproduces the paper's incomplete internalisation)")
    ap.add_argument("--isr_peer_lag", type=int, default=1, choices=(0, 1),
                    help="1 (default): the ISR credits a peer sanction to the step before it arrives; "
                         "0: to the step at which it arrives, as the self-sanction critic does by default")
    ap.add_argument("--traj_out", default="",
                    help="also write the per-episode compliance and task success of the sanction-free "
                         "continuation to this CSV (needed for a block-mean IL)")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--episodes_train", type=int, default=300)
    ap.add_argument("--episodes_cont", type=int, default=200)
    ap.add_argument("--regime", default="ind")
    ap.add_argument("--out", default=str(ROOT / "results" / "baselines" / "baseline_internalisation.csv"))
    ap.add_argument("--ckpt_root", default=str(ROOT / "models" / "baselines"),
                    help="save end-of-training agents to {ckpt_root}/<method>/<environment>/<regime>/; "
                         "'' disables: the trained policies are then discarded.")
    args = ap.parse_args()

    global CKPT_ROOT, ISR_BATCH, ISR_DATA_FRACTION, ISR_PEER_LAG
    ISR_BATCH, ISR_DATA_FRACTION = int(args.isr_batch), float(args.isr_data_fraction)
    ISR_PEER_LAG = bool(args.isr_peer_lag)
    CKPT_ROOT = args.ckpt_root

    envs = [e.strip() for e in args.envs.split(",") if e.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    rows: List[Dict] = []
    for env_name in envs:
        cfg = rc.load_cfg(str(ENV_CONFIGS[env_name]))
        for method in methods:
            for seed in seeds:
                print(f"[run] env={env_name} method={method} seed={seed} "
                      f"train={args.episodes_train} cont={args.episodes_cont}", flush=True)
                row = run_cell(env_name, method, seed, cfg,
                               args.episodes_train, args.episodes_cont, args.regime)
                print(f"      -> TCR-O={row['TCR_O']:.3f} TCR-I={row['TCR_I']:.3f} "
                      f"VR={row['VR_O']:.3f} IL_cont={row['IL_cont']:.3f} "
                      f"IL@removal={row['IL_at_removal']:.3f}", flush=True)
                rows.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[done] wrote {out}")
    if args.traj_out:
        traj_out = Path(args.traj_out)
        traj_out.parent.mkdir(parents=True, exist_ok=True)
        with open(traj_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(TRAJ_ROWS[0].keys()))
            w.writeheader()
            w.writerows(TRAJ_ROWS)
        print(f"[done] wrote {traj_out}")

    # aggregate tables: mean per (env, method) for each headline metric
    def _table(metric):
        print(f"\n=== {metric} (mean over seeds) ===")
        print(f"{'env':>5} | " + " | ".join(f"{m:>9}" for m in methods))
        for env_name in envs:
            cells = []
            for m in methods:
                vals = [r[metric] for r in rows if r["env"] == env_name and r["method"] == m]
                cells.append(f"{np.mean(vals):9.3f}" if vals else f"{'-':>9}")
            print(f"{env_name:>5} | " + " | ".join(cells))

    for metric in ("TCR_O", "TCR_I", "VR_O", "IL_cont", "IL_at_removal"):
        _table(metric)


if __name__ == "__main__":
    main()
