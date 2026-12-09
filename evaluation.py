"""Evaluation of saved agents: many evaluation seeds, one episode per seed.

Usage:  python evaluation.py --config <config> --out_dir results/evaluation --n_eval_seeds 100
"""

import os
import random
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import yaml

from agents.agent import load_agent
from environment.configuration import build_environment
from utilities.csv_writer import safe_write_csv
from utilities.file_names import regime_name
from environment.encoding import ObsLayout
from environment.environment import Environment
from environment.metrics import RAW_COUNT_KEYS, raw_counts_row
from train import model_filename_for, play_episode


# ------------------------- Model loading -------------------------

def load_agents_from_checkpoints(
    regime: str,
    env_cfg: Dict[str, Any],
    training_cfg: Dict[str, Any],
    train_seed: int,
) -> List[Any]:
    """Load the agents saved by `agents.agent.save_agent` from
    {save_dir}/{regime name}/agent_{i}_{model_filename}.

    The learner is rebuilt from `training_cfg` (the same block it was trained
    with), so a continuation runs the same optimiser configuration as
    enforcement training.
    """
    save_dir = Path(training_cfg.get('save_dir', 'models')) / regime_name(regime)
    model_fn = model_filename_for(regime, env_cfg, training_cfg, int(train_seed))
    layout = ObsLayout(int(env_cfg['num_rooms']))
    agents: List[Any] = []
    for i in range(int(env_cfg['num_agents'])):
        ckpt_path = save_dir / f"agent_{i}_{model_fn}"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        agents.append(load_agent(ckpt_path, i, layout, training_cfg, int(train_seed)))
    return agents


# ------------------------- Evaluation: one episode per evaluation seed -------------------------

def evaluate_many_seeds_with_loaded_agents(
    regime: str,
    env_cfg: Dict[str, Any],
    agents: List[Any],
    train_seed: int,
    eval_seeds: List[int],
    eval_epsilon: float = 0.0,
    verbose: bool = False,
    out_dir: str = "results/evaluation",
    tag: str = "manyseeds",
    env: Optional[Environment] = None,
) -> Dict[str, Any]:
    """Run one episode per evaluation seed, write the two CSV files and return the summary
    (means over the evaluation seeds).
    """
    out_dir = str(out_dir)
    os.makedirs(out_dir, exist_ok=True)


    if env is None:
        env = build_environment(env_cfg, regime, evaluation_mode=True)

    detailed_rows: List[Dict[str, Any]] = []

    for ep_idx, eval_seed in enumerate(eval_seeds):
        # The eval seed fixes the environment's stream, the agents' evaluation
        # sampling streams (inside play_episode) and, through the global streams,
        # any epsilon-greedy exploration.
        random.seed(int(eval_seed))
        np.random.seed(int(eval_seed))
        label = (f"EVAL {regime} train_seed={train_seed} eval_seed={eval_seed}"
                 if verbose else None)
        m = play_episode(env, agents, seed=int(eval_seed), epsilon=float(eval_epsilon),
                         label=label).as_dict()

        detailed_rows.append({
            # identifiers
            'regime': str(regime),
            'train_seed': int(train_seed),
            'eval_seed': int(eval_seed),
            'episode': int(ep_idx),  # just an index over eval seeds

            # headline metrics (episode-level)
            'reward': float(m.get('collective_reward', 0.0)),
            'total_tasks_completed': int(m.get('total_tasks_completed', 0)),
            'total_tasks_missed': int(m.get('total_tasks_missed', 0)),
            # task completion *rate* = completed / (completed + missed); this is the
            # task success rate reported in the paper.
            'average_task_success_rate': float(m.get('average_task_success_rate', 0.0)),
            'average_task_success_rate_task0': float(m.get('average_task_success_rate_task0', 0.0)),
            'average_task_success_rate_task1': float(m.get('average_task_success_rate_task1', 0.0)),
            'ctcr': float(m.get('ctcr', 0.0)),
            'total_violations': int(m.get('total_violations', 0)),
            'total_sanctions_received': int(m.get('total_sanctions_received', 0)),
            'episode_length': int(m.get('episode_length', 0)),
            'environment_restores': int(m.get('environment_restores', 0)),
            'total_room_locks': int(m.get('total_room_locks', 0)),
            'episode_room_dirty_leq3': int(m.get('room_dirty_leq3_counts', 0)),
            'forced_out_by_lock': int(m.get('total_forced_out_by_lock', 0)),

            # centralised monitoring / failure metrics
            'detection_rate': float(m.get('detection_rate', 0.0)),
            'peer_coverage': float(m.get('peer_coverage', 0.0)),
            'peer_covered_count': int(m.get('peer_covered_count', 0)),
            'peer_sanction_acts': int(m.get('peer_sanction_acts', 0)),
            'central_detected': int(m.get('central_detected', 0)),
            'central_missed': int(m.get('central_missed', 0)),
            'central_cost': float(m.get('central_cost', 0.0)),
            'social_welfare': float(m.get('social_welfare', m.get('collective_reward', 0.0))),

            # derived rates (by-agent averages; see metrics.EpisodeMetrics)
            'vr': float(m['vr']),
            'antf': float(m['antf']),
            # csf: sanctions issued by the authority per episode, one per sanctioned
            # violator under ind/indp and one per sanctioned room under grp/grpp, as in
            # the paper and in the training logs.
            'csf': float(m.get('csf_step_sum', 0)),
            # alias of csf
            'csf_raw': float(m.get('csf_step_sum', 0)),
            # the per-agent average
            'csf_per_agent': float(m['csf_per_agent']),
            'csr': float(m['csr']),
            'psf': float(m['psf']),
            'psr': float(m['psr']),
            **raw_counts_row(m),

            # inequality
            'reward_gini': float(m['reward_gini']),
            'peer_sanction_gini': float(m['peer_sanction_gini']),
            'tcr_gini': float(m['tcr_gini']),
            'tcr_count_gini': float(m['tcr_count_gini']),
        })

    # Summary over eval_seeds (per model)
    def _mean(key: str) -> float:
        return float(np.mean([r.get(key, 0.0) for r in detailed_rows])) if detailed_rows else 0.0

    summary_row = {
        'regime': str(regime),
        'train_seed': int(train_seed),
        'n_eval_seeds': int(len(eval_seeds)),
        'avg_reward': _mean('reward'),
        'avg_total_tasks_completed': _mean('total_tasks_completed'),
        'avg_total_tasks_missed': _mean('total_tasks_missed'),
        # task completion rate
        'average_task_success_rate': _mean('average_task_success_rate'),
        'average_task_success_rate_task0': _mean('average_task_success_rate_task0'),
        'average_task_success_rate_task1': _mean('average_task_success_rate_task1'),
        'ctcr': _mean('ctcr'),
        'avg_total_violations': _mean('total_violations'),
        'avg_total_sanctions_received': _mean('total_sanctions_received'),
        'avg_episode_length': _mean('episode_length'),
        'avg_environment_restores': _mean('environment_restores'),
        'avg_total_room_locks': _mean('total_room_locks'),
        'avg_forced_out_by_lock': _mean('forced_out_by_lock'),
        # detection_rate aggregated from summed counts (NOT mean of per-episode
        # ratios) so zero-violation episodes don't dilute it to a meaningless 0.
        'detection_rate': (
            float(sum(r.get('central_detected', 0) for r in detailed_rows)) /
            float(max(1, sum(r.get('central_detected', 0) + r.get('central_missed', 0)
                             for r in detailed_rows)))
            if sum(r.get('central_detected', 0) + r.get('central_missed', 0)
                   for r in detailed_rows) > 0 else float('nan')
        ),
        'central_cost': _mean('central_cost'),
        'peer_coverage': _mean('peer_coverage'),
        # intensity = total peer-sanction acts / total covered violations (count-based,
        # NOT mean-of-ratios, so zero-coverage episodes don't dilute it). NaN if no coverage.
        'peer_intensity': (
            float(sum(r.get('peer_sanction_acts', 0) for r in detailed_rows)) /
            float(sum(r.get('peer_covered_count', 0) for r in detailed_rows))
            if sum(r.get('peer_covered_count', 0) for r in detailed_rows) > 0 else float('nan')
        ),
        'social_welfare': _mean('social_welfare'),
        'vr': _mean('vr'),
        'antf': _mean('antf'),
        'csf': _mean('csf'),
        'csf_raw': _mean('csf_raw'),
        'csf_per_agent': _mean('csf_per_agent'),
        'csr': _mean('csr'),
        'psf': _mean('psf'),
        'psr': _mean('psr'),
        'avg_reward_gini': _mean('reward_gini'),
        'avg_peer_sanction_gini': _mean('peer_sanction_gini'),
        'avg_tcr_gini': _mean('tcr_gini'),
        'avg_tcr_count_gini': _mean('tcr_count_gini'),
        'tag': str(tag),
    }

    # Persist
    # One row per evaluation episode, and one summary row per (regime, training seed).
    detailed_csv = Path(out_dir) / f"regime_evaluation_{tag}_detailed.csv"
    summary_csv = Path(out_dir) / f"regime_evaluation_{tag}_summary.csv"

    detailed_fields = list(detailed_rows[0].keys()) if detailed_rows else [
        'regime','train_seed','eval_seed','episode',
        'reward','total_tasks_completed','total_tasks_missed',
        'average_task_success_rate','average_task_success_rate_task0','average_task_success_rate_task1','ctcr',
        'total_violations',
        'total_sanctions_received','episode_length','environment_restores','total_room_locks',
        'episode_room_dirty_leq3','forced_out_by_lock','vr','antf','csf','csf_raw',
        'csf_per_agent','csr','psf','psr', *RAW_COUNT_KEYS,
        'reward_gini','peer_sanction_gini','tcr_gini','tcr_count_gini'
    ]
    # replace_key: re-evaluating a train_seed must REPLACE its rows, not append a
    # second copy (see safe_write_csv).
    safe_write_csv(detailed_csv, detailed_fields, detailed_rows, replace_key=('regime', 'train_seed'))

    summary_fields = list(summary_row.keys())
    safe_write_csv(summary_csv, summary_fields, [summary_row], replace_key=('regime', 'train_seed'))

    return {
        **summary_row,
        'detailed_csv': str(detailed_csv),
        'summary_csv': str(summary_csv),
    }


# ------------------------- Command line -------------------------

def _parse_regimes(cfg: Dict[str, Any]) -> List[str]:
    strategies = cfg.get('regime_eval', {}).get('strategies', ['none'])
    if isinstance(strategies, str):
        parts = [s.strip() for s in strategies.split(',') if s.strip()]
        strategies = parts if parts else ['none']
    regimes = list(dict.fromkeys(list(strategies)))
    return regimes


def _parse_train_seeds(training_cfg: Dict[str, Any]) -> List[int]:
    seeds_cfg = training_cfg.get('seeds', training_cfg.get('seed', 42))
    if isinstance(seeds_cfg, list):
        return [int(s) for s in seeds_cfg]
    if isinstance(seeds_cfg, int):
        return [int(seeds_cfg)]
    if isinstance(seeds_cfg, str):
        if ',' in seeds_cfg:
            return [int(s.strip()) for s in seeds_cfg.split(',') if s.strip()]
        return [int(seeds_cfg.strip())]
    return [42]


def make_eval_seeds(n_eval_seeds: int, start: int = 1000) -> List[int]:
    return [int(start + i) for i in range(int(n_eval_seeds))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--out_dir', type=str, default='results/evaluation')
    parser.add_argument('--n_eval_seeds', type=int, default=100)
    parser.add_argument('--eval_seed_start', type=int, default=1000)
    parser.add_argument('--eval_epsilon', type=float, default=None)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--tag', type=str, default='manyseeds')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    env_cfg = cfg['environment']
    training_cfg = cfg['training']

    regimes = _parse_regimes(cfg)
    train_seeds = _parse_train_seeds(training_cfg)

    eval_epsilon = float(args.eval_epsilon) if args.eval_epsilon is not None else float(training_cfg.get('eval_epsilon', 0.0))
    eval_seeds = make_eval_seeds(args.n_eval_seeds, start=args.eval_seed_start)

    print(f"[EVAL] regimes={regimes}")
    print(f"[EVAL] train_seeds={train_seeds}")
    print(f"[EVAL] eval_seeds: n={len(eval_seeds)} start={args.eval_seed_start}")
    print(f"[EVAL] eval_epsilon={eval_epsilon} out_dir={args.out_dir} tag={args.tag}")

    for regime in regimes:
        for train_seed in train_seeds:
            agents = load_agents_from_checkpoints(regime, env_cfg, training_cfg, train_seed)
            summary = evaluate_many_seeds_with_loaded_agents(
                regime=regime,
                env_cfg=env_cfg,
                agents=agents,
                train_seed=train_seed,
                eval_seeds=eval_seeds,
                eval_epsilon=eval_epsilon,
                verbose=bool(args.verbose),
                out_dir=args.out_dir,
                tag=args.tag,
            )
            print(f"[DONE] regime={regime} train_seed={train_seed} "
                  f"avg_reward={summary['avg_reward']:.4f} vr={summary['vr']:.4f} "
                  f"-> {summary['summary_csv']} / {summary['detailed_csv']}")


if __name__ == "__main__":
    main()
