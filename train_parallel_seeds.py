"""Enforcement training with one process per (regime, seed).

Usage:  python train_parallel_seeds.py --config <config> --regimes none,ind,indp,grp,grpp,peer --jobs 10
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
import experiment_common as rc  # noqa: E402
from utilities.file_names import regime_name  # noqa: E402

ROOT = Path(_ROOT)


def _worker(payload):
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    import train as train_mod
    regime, seed, env_cfg, training_cfg = payload
    t0 = time.time()
    try:
        train_mod.train_one_regime(regime, env_cfg, training_cfg, int(seed), True)
    except Exception as e:
        return regime, int(seed), f"{type(e).__name__}: {e}", 0.0
    return regime, int(seed), None, (time.time() - t0) / 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--regimes", default="peer")
    ap.add_argument("--seeds", default=None, help="comma list; default = training.seeds in the yaml")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--force", action="store_true", help="retrain even if checkpoints exist")
    args = ap.parse_args()

    cfg = rc.load_cfg(args.config)
    env_cfg, training_cfg = cfg["environment"], dict(cfg["training"])
    training_cfg.setdefault("wandb", {})["use"] = False
    save_dir = ROOT / training_cfg["save_dir"]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    seeds = ([int(s) for s in args.seeds.split(",")] if args.seeds
             else [int(s) for s in training_cfg.get("seeds", [0])])

    payloads = []
    for r in regimes:
        for s in seeds:
            if not args.force and rc.checkpoints_exist(r, env_cfg, training_cfg, s):
                print(f"[train] skip {r} seed={s} (checkpoints present)"); continue
            # Each worker runs the ordinary train.train_one_regime into a folder of its own, so that
            # concurrent workers never append to the same training log.
            tc = dict(training_cfg); tc["save_dir"] = str(save_dir / f"_seed{s}")
            payloads.append((r, s, env_cfg, tc))
    print(f"[train] {args.config}: {len(payloads)} (regime,seed) jobs on {min(args.jobs, max(1, len(payloads)))} workers; "
          f"peer_penalty={env_cfg.get('peer_penalty')} central_penalty={env_cfg.get('central_penalty')} "
          f"self_sanction={training_cfg.get('self_sanction')} episodes={training_cfg.get('num_episodes')}", flush=True)
    if payloads:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(args.jobs, len(payloads))) as pool:
            for r, s, err, mins in pool.imap_unordered(_worker, payloads):
                print(f"[train] {'ERROR ' + err if err else 'done'} {r} seed={s} ({mins:.1f} min)", flush=True)

    # Merge the per-seed folders into the layout train.py writes: checkpoints (their names
    # carry the seed) into <save_dir>/<regime>/, logs joined into <save_dir>/<regime>_training.csv.
    for r in regimes:
        folder = regime_name(r)
        (save_dir / folder).mkdir(parents=True, exist_ok=True)
        logs = []
        for d in sorted(save_dir.glob("_seed*")):
            for ck in sorted((d / folder).glob("*.pkl")) if (d / folder).exists() else []:
                shutil.move(str(ck), str(save_dir / folder / ck.name))
            lp = d / f"{folder}_training.csv"
            if lp.exists():
                logs.append(pd.read_csv(lp)); lp.unlink()
        if logs:
            out = save_dir / f"{folder}_training.csv"
            df = pd.concat(logs, ignore_index=True)
            if out.exists():
                old = pd.read_csv(out)
                df = pd.concat([old[~old["seed"].isin(df["seed"].unique())], df], ignore_index=True)
            df.sort_values(["seed", "episode"]).to_csv(out, index=False)
            print(f"[train] merged {out} ({df['seed'].nunique()} seeds, {len(df)} rows)", flush=True)
    for d in save_dir.glob("_seed*"):
        if not any(d.rglob("*")):
            shutil.rmtree(d)
        else:
            # leave anything unexpected in place for inspection
            leftover = [str(p.relative_to(ROOT)) for p in d.rglob("*") if p.is_file()]
            if leftover:
                print(f"[train] note: left in {d.name}: {leftover[:5]}", flush=True)
    missing = [(r, s) for r in regimes for s in seeds if not rc.checkpoints_exist(r, env_cfg, training_cfg, s)]
    print(f"[train] finished; missing checkpoints: {missing if missing else 'none'}", flush=True)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
