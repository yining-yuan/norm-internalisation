"""Norm identification: which candidate norm is worth prescribing?

Rule-based agents act in the sanction-free environment; no agent learns.
Writes results/norm_identification/summary.csv.

Usage:  python analysis/norm_identification.py --episodes 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from random import Random

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from environment.actions import Clean, Idle, Work  # noqa: E402
from environment.configuration import build_environment  # noqa: E402
from environment.metrics import EpisodeMetrics  # noqa: E402
from utilities.file_names import environment_name  # noqa: E402

ENVS = ("per", "sim", "seq")
NORMS = ("none", "clean_after_task", "clean_below_threshold", "clean_after_task_below", "task_only")


def prescribed(norm: str, agent: int, state, finished: bool, k_norm: int):
    """The consequent if the candidate norm's antecedent holds for `agent`, else None."""
    room = state.agents[agent].room
    dirty = (room is not None and state.rooms[room].accessible
             and state.rooms[room].cleanliness <= k_norm)
    # antecedent: the agent completed a task on the previous step; consequent: clean its room
    if norm == "clean_after_task":
        return Clean(room) if finished and room is not None else None
    # antecedent: the agent's room is accessible with cleanliness <= k_norm; consequent: clean it
    # (the norm of the paper)
    if norm == "clean_below_threshold":
        return Clean(room) if dirty else None
    # both antecedents; the same consequent
    if norm == "clean_after_task_below":
        return Clean(room) if finished and dirty else None
    # antecedent: the agent holds a task it can advance; consequent: work in that task's room
    if norm == "task_only":
        task = state.task_of(agent)
        return Work(task.room) if task is not None and task.can_progress(agent) else None
    return None   # "none": no norm, every action is random


def run_episode(env_cfg: dict, norm: str, seed: int) -> dict:
    env = build_environment(env_cfg, "none", mode="enforce", seed=seed)
    rng = Random(seed + 7919)
    state = env.reset(seed=seed)
    k_norm = int(env_cfg["k_norm"])
    choices = [Idle()] + [a(m) for m in range(env.num_rooms) for a in (Work, Clean)]
    metrics = EpisodeMetrics(env.scenario)
    finished = [False] * env.num_agents
    while not state.done:
        actions = []
        for agent in range(env.num_agents):
            rule = prescribed(norm, agent, state, finished[agent], k_norm)
            # The consequent when the antecedent holds, otherwise an action drawn uniformly from IDLE and
            # TASK@m, CLEAN@m for every room m.
            actions.append(rule if rule is not None else rng.choice(choices))
        before = list(metrics.tasks_completed)
        result = env.step(actions)
        metrics.update(result)
        finished = [now > was for now, was in zip(metrics.tasks_completed, before)]
        state = result.after
    out = metrics.as_dict()
    return dict(tasks=out["total_tasks_completed"], tsr=out["average_task_success_rate"],
                locks=sum(metrics.room_lock_counts))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--episodes", type=int, default=200)
    args = ap.parse_args()
    rows = []
    for env_name in ENVS:
        cfg = yaml.safe_load((ROOT / "configurations"
                              / f"{environment_name(env_name)}.yaml").read_text())
        for norm in NORMS:
            for seed in range(args.episodes):
                rows.append(dict(env=env_name, norm=norm, seed=seed,
                                 **run_episode(cfg["environment"], norm, seed)))
    df = pd.DataFrame(rows)
    summary = df.groupby(["env", "norm"])[["tasks", "tsr", "locks"]].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    out_dir = ROOT / "results" / "norm_identification"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
