"""Sanction-free continuation: every arm continues from the same enforcement checkpoint.

Writes <out>/<environment>_continuation<tag>.csv, one row per (arm, regime, seed, episode).

Usage:  python run_continuation.py --envs per,sim,seq --jobs 10
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
import experiment_common as rc  # noqa: E402
from utilities.file_names import environment_name  # noqa: E402

ROOT = Path(_ROOT)
REGIMES = ["ind", "indp", "grp", "grpp", "peer", "none"]
CONT_OFFSET = 500   # continuation episodes are numbered on from the 500 enforcement episodes
K0, BETA = 20, 1.0
DEFAULT_ARMS = "ppo_off,ss_on"


def arm_kwargs(arm: str) -> dict:
    # The critic is frozen in every arm. ppo_off: it is not applied (plain PPO continuation).
    if arm == "ppo_off":
        return dict(apply_self_sanction=False)
    # ss_on: it is applied, the reward is R - beta * s_hat.
    if arm == "ss_on":
        return dict(apply_self_sanction=True)
    # frozen: no critic and the policy itself is not updated (the frozen-policy control).
    if arm == "frozen":
        return dict(apply_self_sanction=False, frozen=True)
    raise ValueError(f"unknown arm {arm}")


def _config_diffs(meta, ref=None):
    """(agent, field, running value, yaml value, reference value) for every numeric
    hyperparameter set in the yaml that the running learner does not match."""
    cfg_yaml = meta["training_cfg_learner"]
    diffs = []
    for i, c in enumerate(meta["learner_per_agent"]):
        for f, v in c.items():
            if f not in cfg_yaml or isinstance(v, (str, bool)):
                continue
            ok = abs(float(v) - float(cfg_yaml[f])) < 1e-12
            if ref is not None:
                ok = ok and abs(float(v) - float(ref[f])) < 1e-12
            if not ok:
                diffs.append((i, f, v, cfg_yaml.get(f), None if ref is None else ref[f]))
    return diffs


def _worker(payload):
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    env, arm, regime, seed, env_cfg, training_cfg, n_ep, print_config = payload
    meta = {}
    try:
        traj = rc.continue_training(regime, env_cfg, training_cfg, int(seed), mode="no_sanction",
                                    n_episodes=int(n_ep), print_config=print_config, meta=meta,
                                    **arm_kwargs(arm))
    except Exception as e:  # one failure must not kill the pool
        return env, arm, regime, seed, None, f"{type(e).__name__}: {e}"
    # provenance columns, constant within a job: checkpoint identity (policy+critic at
    # episode 0) and the frozen-critic witness (critic hash at the end of continuation)
    prov = {"policy_hash0": meta["hash0"]["policy"][:16], "critic_hash0": meta["hash0"]["critic"][:16],
            "critic_hash_end": meta["hash_end"]["critic"][:16],
            "policy_hash_end": meta["hash_end"]["policy"][:16],
            "n_updates_per_agent": json.dumps(meta["n_updates_per_agent"]),
            "learner_cfg_ok": not _config_diffs(meta)}
    rows = []
    for r in traj:
        row = {"env": env, "arm": arm, "regime": regime, "seed": int(seed),
               "episode": int(r["episode"]) + CONT_OFFSET}
        row.update({k: v for k, v in r.items() if k != "episode"})
        row.update(prov)
        rows.append(row)
    return env, arm, regime, seed, rows, None


def run_env(env, arms, regimes, seeds, n_ep, jobs, out_dir, tag, variant="", config_name=None):
    if not arms or not regimes or not seeds or n_ep < 1 or jobs < 1:
        raise ValueError("arms, regimes and seeds must be nonempty; episodes and jobs must be positive")
    for arm in arms:
        arm_kwargs(arm)
    # Environments and regimes are keys on the command line; file names spell them out
    # (utilities/file_names.py).
    cfg_path = ROOT / "configurations" / (
        config_name.format(env=environment_name(env)) if config_name else f"{environment_name(env)}_self_sanction{variant}.yaml")
    cfg = rc.load_cfg(str(cfg_path))
    env_cfg, training_cfg = cfg["environment"], cfg["training"]
    grid = [(r, s) for r in regimes for s in seeds
            if rc.checkpoints_exist(r, env_cfg, training_cfg, int(s))]
    missing = [(r, s) for r in regimes for s in seeds if (r, s) not in grid]
    if missing:
        raise FileNotFoundError(f"{env}: missing checkpoints for {missing}")
    payloads = [(env, a, r, s, env_cfg, training_cfg, n_ep, False) for a in arms for (r, s) in grid]
    print(f"[regen:{env}] {len(payloads)} jobs = {len(arms)} arms x {len(grid)} (regime,seed) "
          f"on {jobs} workers; episodes={n_ep}",
          flush=True)
    t0 = time.time()
    rows, errs = [], []
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=int(jobs)) as pool:
        for e, a, r, s, rr, err in pool.imap_unordered(_worker, payloads):
            if err:
                errs.append((a, r, s, err)); print(f"[regen:{env}] ERROR {a} {r} seed={s}: {err}", flush=True)
                continue
            rows.extend(rr)
            il = min(1.0 - x["vr"] for x in rr[K0:]) if len(rr) > K0 else float("nan")
            print(f"[regen:{env}] done {a:10s} {r:5s} seed={s}  IL_cont={il:.3f}  "
                  f"applied={np.mean([x['ss_applied_sum'] for x in rr]):.2f}/ep  "
                  f"({(time.time()-t0)/60:.1f} min)", flush=True)
    if errs:
        raise RuntimeError(f"{env}: {len(errs)} of {len(payloads)} continuation jobs failed; output unchanged")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{environment_name(env)}_continuation{tag}.csv"
    if out_csv.exists():   # never overwrite a finished batch: rename the old one
        bak = out_csv.with_name(out_csv.stem + time.strftime("_old%Y%m%d%H%M%S") + ".csv")
        out_csv.rename(bak); print(f"[regen:{env}] existing output renamed to {bak.name}", flush=True)
    df = pd.DataFrame(rows).sort_values(["arm", "regime", "seed", "episode"])
    df.to_csv(out_csv, index=False)
    print(f"[regen:{env}] wrote {out_csv} ({len(df)} rows)", flush=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", default="per,sim,seq")
    ap.add_argument("--arms", default=DEFAULT_ARMS)
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--n_seeds", type=int, default=10)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default="results/continuation")
    ap.add_argument("--tag", default="", help="suffix for output files (e.g. _budget_2)")
    ap.add_argument("--variant", default="",
                    help="config variant: reads configurations/<environment>_self_sanction<variant>.yaml "
                         "(e.g. _budget_2 for the checkpoints trained with monitoring budget 2). Give a matching --tag.")
    ap.add_argument("--config_name", default=None,
                    help="config file name with {env} in place of the environment's name, for configs that do not "
                         "follow <environment>_self_sanction<variant>.yaml (e.g. '{env}_previous_step_self_sanction.yaml' "
                         "for the critic that credits a peer sanction to the previous step). Give a matching --tag.")
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    out_dir = ROOT / args.out
    envs = [e.strip() for e in args.envs.split(",") if e.strip()]
    if not envs:
        ap.error("--envs must be nonempty")
    try:
        for env in envs:
            run_env(env, arms, regimes, seeds, args.episodes, args.jobs, out_dir, args.tag,
                    args.variant, args.config_name)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        ap.exit(1, f"[continuation] ERROR: {exc}\n")


if __name__ == "__main__":
    main()
