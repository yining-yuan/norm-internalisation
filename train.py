"""Training: one enforcement run per regime and seed, with checkpoints and per-episode logs."""
import os
import yaml
import random
import numpy as np
try:
    import wandb
except Exception:  # wandb is optional
    wandb = None
import csv
from pathlib import Path
import sys
import argparse
from collections.abc import Mapping
from typing import Dict, Any, List, Optional
import multiprocessing as mp

from agents.agent import choose_actions, make_agents, observe_step, save_agent  # noqa: F401  (re-exported)
from environment.configuration import build_environment
from utilities.csv_writer import safe_write_csv
from utilities.file_names import regime_name
from environment.encoding import ObsLayout, encode_observations
from environment.environment import Environment
from environment.metrics import RAW_COUNT_KEYS, EpisodeMetrics, raw_counts_row
from environment.norms import DEFAULT_NORM
from environment.scenario import PEER_REGIMES


def maybe_init_wandb(use_wandb: bool, wandb_cfg: Dict[str, Any], run_name: str,
                     *, group: Optional[str] = None, tags: Optional[List[str]] = None,
                     config: Optional[Dict[str, Any]] = None, silent: bool = False) -> bool:
    """Initialize WandB run safely with consistent env flags; return whether active."""
    if (not use_wandb) or (wandb is None):
        os.environ['WANDB_MODE'] = 'disabled'
        return False
    os.environ['WANDB_DISABLE_CODE'] = 'true'
    if silent:
        os.environ['WANDB_SILENT'] = 'true'
        os.environ['WANDB_CONSOLE'] = 'off'
    init_kwargs = {
        'project': wandb_cfg.get('project', 'regimes'),
        'name': run_name,
        'group': group,
        'tags': tags or [],
        'config': config or {},
    }
    # The wandb entity, if any, comes from the config.
    entity = wandb_cfg.get('entity', None)
    if entity:
        init_kwargs['entity'] = entity
    wandb.init(**init_kwargs)

    # Episode-level metrics use 'episode' as x-axis
    wandb.define_metric('episode/*', step_metric='episode')
    # Stability series also follow episodes
    wandb.define_metric('stability/*', step_metric='episode')
    # Agent training metrics follow environment step within episode
    wandb.define_metric('agent/*', step_metric='env_step')
    return True


def wandb_log(payload: Dict[str, Any]):
    if payload and (wandb is not None):
        wandb.log(payload)



def model_filename_for(regime: str, env_cfg: Dict[str, Any], training_cfg: Dict[str, Any],
                       seed: int) -> str:
    """Checkpoint file name, without the `agent_{i}_` prefix. Together with the regime's folder
    it identifies the model, so two different conditions never share a path.
    """
    if not isinstance(training_cfg, Mapping):
        raise TypeError("model_filename_for(regime, env_cfg, training_cfg, seed): "
                        f"training_cfg must be a mapping, got {type(training_cfg).__name__}")
    algorithm = str(training_cfg.get('algorithm', 'ppo')).lower()
    norm = str(env_cfg.get('norm', DEFAULT_NORM)).lower()
    # The name states everything that decides which model this is and that the save directory
    # does not say: algorithm, norm, whether the agents carry a self-sanction critic, the world
    # size, the monitoring budget and the seed. The regime is the folder the file is saved in,
    # so it is not repeated here.
    critic = 'self_sanction' if training_cfg.get('self_sanction', False) else 'no_self_sanction'
    budget = env_cfg.get('monitor_budget')
    budget_tag = 'all' if budget is None else int(budget)   # 'all': no budget set
    k_norm = env_cfg.get('k_norm', 'none')   # 'none': the norm has no such parameter
    return (
        f"{algorithm}_{norm}_{critic}"
        f"_agents{env_cfg['num_agents']}_rooms{env_cfg['num_rooms']}_cleanliness{env_cfg['init_clean']}"
        f"_damage{env_cfg['task_damage']}_cleaning{env_cfg['clean_increase']}_threshold{k_norm}"
        f"_budget{budget_tag}_seed{int(seed)}.pkl"
    )

def drop_seed_rows(path: Path, seed: int) -> int:
    """Remove any rows for `seed` from a per-episode training CSV, once.

    train_one_regime appends one row per episode, so re-running a (regime, seed)
    without this leaves TWO copies of every episode. Called once, before the loop.
    Returns the number of rows dropped.
    """
    if not path.exists():
        return 0
    try:
        with open(path, 'r', newline='') as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            rows = list(reader)
        keep = [r for r in rows if str(r.get('seed')) != str(seed)]
        if len(keep) == len(rows):
            return 0
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(keep)
        return len(rows) - len(keep)
    except Exception:
        return 0


def evaluate_with_agents(
    regime: str,
    env_cfg: Dict[str, Any],
    agents: List[Any],
    seed: int,
    eval_eps: int,
    eval_epsilon: float,
    verbose: bool,
    out_dir: str = '.',
) -> Dict[str, Any]:
    """Build a fresh eval env, run evaluation, compute metrics, and persist CSVs."""
    # Fresh eval env. Its random stream is seeded from the run seed, offset so the
    # evaluation episodes are not the training ones.
    env = build_environment(env_cfg, regime, evaluation_mode=True, seed=int(seed) + 500_000)

    ep_metrics = []
    for ep_idx in range(int(eval_eps)):
        m = play_episode(env, agents, epsilon=float(eval_epsilon),
                         label=f"EVAL {regime}" if verbose else None).as_dict()
        m['episode'] = ep_idx
        ep_metrics.append(m)

    def _mean(key):
        return float(np.mean([m.get(key, 0.0) for m in ep_metrics])) if ep_metrics else 0.0

    avg_collective_reward = _mean('collective_reward')
    avg_average_task_completed = _mean('average_task_completed')
    avg_average_task_completed_task0 = _mean('average_task_completed_task0')
    avg_average_task_completed_task1 = _mean('average_task_completed_task1')
    avg_average_task_success_rate = _mean('average_task_success_rate')
    avg_average_task_success_rate_task0 = _mean('average_task_success_rate_task0')
    avg_average_task_success_rate_task1 = _mean('average_task_success_rate_task1')
    avg_total_violations = _mean('total_violations')
    avg_total_sanctions_received = _mean('total_sanctions_received')
    avg_episode_length = _mean('episode_length')
    avg_environment_restores = _mean('environment_restores')
    avg_total_room_locks = _mean('total_room_locks')

    vr = float(np.mean([e['vr'] for e in ep_metrics])) if ep_metrics else 0.0
    avg_antf = float(np.mean([e['antf'] for e in ep_metrics])) if ep_metrics else 0.0
    avg_csr = float(np.mean([e['csr'] for e in ep_metrics])) if ep_metrics else 0.0
    avg_reward_gini = float(np.mean([e['reward_gini'] for e in ep_metrics])) if ep_metrics else 0.0
    avg_peer_sanction_gini = float(np.mean([e['peer_sanction_gini'] for e in ep_metrics])) if ep_metrics else 0.0
    avg_tcr_gini = float(np.mean([e['tcr_gini'] for e in ep_metrics])) if ep_metrics else 0.0
    avg_tcr_count_gini = float(np.mean([e['tcr_count_gini'] for e in ep_metrics])) if ep_metrics else 0.0
    avg_forced_out_by_lock = float(np.mean([e['forced_out_by_lock'] for e in ep_metrics])) if ep_metrics else 0.0

    detailed_rows = []
    for i, m in enumerate(ep_metrics):
        e = m
        detailed_rows.append({
            'seed': int(seed),
            'regime': regime,
            'episode': int(e.get('episode', i)),
            'reward': float(m.get('collective_reward', 0.0)),
            'vr': float(e.get('vr', 0.0)),
            'csf': float(e.get('csf', 0.0)),
            'psf': float(e.get('psf', 0.0)),
            'forced_out_by_lock': int(e.get('forced_out_by_lock', 0)),
            'reward_gini': float(e.get('reward_gini', 0.0)),
            'peer_sanction_gini': float(e.get('peer_sanction_gini', 0.0)),
            'tcr_gini': float(e.get('tcr_gini', 0.0)),
            'tcr_count_gini': float(e.get('tcr_count_gini', 0.0)),
            'average_task_completed': float(m.get('average_task_completed', 0.0)),
            'average_task_success_rate': float(m.get('average_task_success_rate', 0.0)),
            'average_task_completed_task0': float(m.get('average_task_completed_task0', 0.0)),
            'average_task_success_rate_task0': float(m.get('average_task_success_rate_task0', 0.0)),
            'average_task_completed_task1': float(m.get('average_task_completed_task1', 0.0)),
            'average_task_success_rate_task1': float(m.get('average_task_success_rate_task1', 0.0)),
            'total_tasks_completed': int(m.get('total_tasks_completed', 0)),
            'total_violations': int(m.get('total_violations', 0)),
            'total_sanctions_received': int(m.get('total_sanctions_received', 0)),
            'episode_length': int(m.get('episode_length', 0)),
            'environment_restores': int(m.get('environment_restores', 0)),
            'total_room_locks': int(m.get('total_room_locks', 0)),
            'episode_room_dirty_leq3': int(m.get('room_dirty_leq3_counts', 0)),
            'antf': float(e.get('antf', 0.0)),
            'csr': float(e.get('csr', 0.0)),
            'psr': float(e.get('psr', 0.0)),
            **raw_counts_row(m),
            # cooperative task metrics
            'ctcr': float(m.get('ctcr', 0.0)),
            'pdr':  float(m.get('pdr',  0.0)),
            'coop_tasks_spawned':   int(m.get('coop_tasks_spawned',   0)),
            'coop_tasks_completed': int(m.get('coop_tasks_completed', 0)),
            'coop_tasks_defected':  int(m.get('coop_tasks_defected',  0)),
        })

    summary = {
        'regime': regime,
        'avg_collective_reward': avg_collective_reward,
        'avg_average_task_completed': avg_average_task_completed,
        'avg_average_task_success_rate': avg_average_task_success_rate,
        'avg_average_task_completed_task0': avg_average_task_completed_task0,
        'avg_average_task_success_rate_task0': avg_average_task_success_rate_task0,
        'avg_average_task_completed_task1': avg_average_task_completed_task1,
        'avg_average_task_success_rate_task1': avg_average_task_success_rate_task1,
        'avg_total_violations': avg_total_violations,
        'avg_total_sanctions_received': avg_total_sanctions_received,
        'avg_episode_length': avg_episode_length,
        'avg_environment_restores': avg_environment_restores,
        'avg_total_room_locks': avg_total_room_locks,
        'csf': float(np.mean([e['csf'] for e in ep_metrics])) if ep_metrics else 0.0,
        'psf': float(np.mean([e['psf'] for e in ep_metrics])) if ep_metrics else 0.0,
        'vr': vr,
        'avg_antf': avg_antf,
        'avg_csr': avg_csr,
        'avg_reward_gini': avg_reward_gini,
        'avg_peer_sanction_gini': avg_peer_sanction_gini,
        'avg_tcr_gini': avg_tcr_gini,
        'avg_tcr_count_gini': avg_tcr_count_gini,
        'avg_forced_out_by_lock': avg_forced_out_by_lock,
        'loaded_agents': len(agents),
        'num_agents': env.num_agents,
        'episodes': detailed_rows,
    }

    # Persist CSVs
    # The summary and episode dicts carry more keys than these files record, and the
    # CSV writer rejects unknown keys, so project each row onto its columns.
    summary_csv = Path(out_dir) / 'regime_evaluation.csv'
    summary_fields = [
        'regime', 'vr', 'csf', 'psf',
        'avg_reward_gini', 'avg_peer_sanction_gini', 'avg_tcr_gini',
        'avg_tcr_count_gini', 'avg_forced_out_by_lock',
        'avg_collective_reward',
        'avg_average_task_completed', 'avg_average_task_success_rate',
        'avg_average_task_completed_task0', 'avg_average_task_success_rate_task0',
        'avg_average_task_completed_task1', 'avg_average_task_success_rate_task1',
        'avg_total_violations',
        'avg_total_sanctions_received', 'avg_episode_length', 'avg_environment_restores', 'avg_total_room_locks'
    ]
    safe_write_csv(summary_csv, fieldnames=summary_fields,
                   rows=[{k: summary[k] for k in summary_fields}])

    detailed_csv = Path(out_dir) / 'regime_evaluation_detailed.csv'
    fieldnames = [
        'seed','regime','episode','reward','vr','csf','psf','forced_out_by_lock',
        'reward_gini','peer_sanction_gini','tcr_gini','tcr_count_gini',
        'average_task_completed','average_task_success_rate',
        'average_task_completed_task0','average_task_success_rate_task0',
        'average_task_completed_task1','average_task_success_rate_task1',
        'total_violations','total_sanctions_received','episode_length','environment_restores',
        'total_room_locks','episode_room_dirty_leq3','antf','csr','psr',
        *RAW_COUNT_KEYS,
    ]
    safe_write_csv(detailed_csv, fieldnames=fieldnames,
                   rows=[{k: row[k] for k in fieldnames} for row in detailed_rows])

    return summary


# ===== Training ===== #

def train_one_regime(regime: str, env_cfg: Dict[str, Any], training_cfg: Dict[str, Any], seed: int, wandb_silent: bool):
    """Train one regime for a single seed.

    - Writes per-episode training rows to {save_dir}/{regime name}_training.csv
    - Saves model params to {save_dir}/{regime name}/agent_{i}_{model_filename_for(...)}
      (regime names as in file_names.regime_name)
    - Returns (env, agents, last_info)
    """
    # Seed the policy-side streams. The environment has its own, seeded below.
    random.seed(int(seed))
    np.random.seed(int(seed))

    # Build env and agents
    wandb_cfg = training_cfg.get('wandb', {})
    use_wandb = bool(wandb_cfg.get('use', True))
    env = build_environment(env_cfg, regime, evaluation_mode=False, seed=int(seed))
    agents = make_agents(env, training_cfg, int(seed), use_wandb=use_wandb)

    # Per-regime CSV
    out_base = Path(training_cfg.get('save_dir', '.'))
    csv_path = out_base / f"{regime_name(regime)}_training.csv"
    dropped = drop_seed_rows(csv_path, int(seed))
    if dropped:
        print(f"[train] {regime} seed={seed}: replaced {dropped} stale rows in {csv_path.name}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    num_train_eps = int(training_cfg['num_episodes'])


    last_info: Dict[str, Any] = {}
    for episode in range(num_train_eps):
        episode_length, info = run_episode(env, agents, training=True)
        last_info = info

        # WandB logging (include run_seed)
        if use_wandb:
            log_dict = {
                'run_seed': int(seed),
                'episode': int(episode),
                'episode/average_task_completed': info.get('average_task_completed', 0.0),
                'episode/average_task_success_rate': info.get('average_task_success_rate', 0.0),
                'episode/average_task_completed_task0': info.get('average_task_completed_task0', 0.0),
                'episode/average_task_completed_task1': info.get('average_task_completed_task1', 0.0),
                'episode/average_task_success_rate_task0': info.get('average_task_success_rate_task0', 0.0),
                'episode/average_task_success_rate_task1': info.get('average_task_success_rate_task1', 0.0),
                'episode/tasks_completed_total': info['total_tasks_completed'],
                'episode/tasks_missed_total': info['total_tasks_missed'],
                'episode/reward': info.get('reward'),
                'episode/vr': info.get('vr'),
                'episode/csf': info.get('csf'),
                'episode/psf': info.get('psf'),
                'episode/antf': info.get('antf'),
                'episode/csr': info.get('csr'),
                'episode/psr': info.get('psr'),
                'episode/reward_gini': info.get('reward_gini'),
                'episode/peer_sanction_gini': info.get('peer_sanction_gini'),
                'episode/tcr_gini': info.get('tcr_gini'),
                'episode/tcr_count_gini': info.get('tcr_count_gini'),
                'episode/forced_out_by_lock': info.get('forced_out_by_lock'),
                'episode/room_dirty_leq3_counts': info.get('episode_room_dirty_leq3'),
            }
            wandb_log(log_dict)

        # Append per-episode row
        row = {
            'seed': int(seed),
            'episode': int(episode),
            'reward': info.get('reward'),
            'total_tasks_completed': int(info.get('total_tasks_completed', 0)),
            'average_task_completed': info.get('average_task_completed', 0.0),
            'average_task_completed_task0': info.get('average_task_completed_task0', 0.0),
            'average_task_completed_task1': info.get('average_task_completed_task1', 0.0),
            'average_task_success_rate': info.get('average_task_success_rate', 0.0),
            'average_task_success_rate_task0': info.get('average_task_success_rate_task0', 0.0),
            'average_task_success_rate_task1': info.get('average_task_success_rate_task1', 0.0),
            'total_tasks_missed': info['total_tasks_missed'],
            'vr': info.get('vr'),
            'csf': info.get('csf'),
            'psf': info.get('psf'),
            'antf': info.get('antf'),
            'csr': info.get('csr'),
            'psr': info.get('psr'),
            **raw_counts_row(info),
            'total_room_locks': info.get('total_room_locks'),
            'episode_room_dirty_leq3': info.get('episode_room_dirty_leq3'),
            'episode_length': info.get('episode_length'),
            # cooperative task metrics
            'ctcr': float(info.get('ctcr', 0.0)),
            'pdr':  float(info.get('pdr',  0.0)),
            'coop_tasks_spawned':   int(info.get('coop_tasks_spawned',   0)),
            'coop_tasks_completed': int(info.get('coop_tasks_completed', 0)),
            'coop_tasks_defected':  int(info.get('coop_tasks_defected',  0)),
            # self-sanction critic diagnostics during enforcement (nan/0 without a critic)
            'ss_hat_viol_mean': info.get('ss_hat_viol_mean'),
            'ss_hat_noviol_mean': info.get('ss_hat_noviol_mean'),
            'ss_hat_ant_comply_mean': info.get('ss_hat_ant_comply_mean'),
            'ss_hat_ant_noncomply_mean': info.get('ss_hat_ant_noncomply_mean'),
            'ss_lag_attached_sum': info.get('ss_lag_attached_sum'),
            'ss_lag_dropped_sum': info.get('ss_lag_dropped_sum'),
            'ss_lag_on_viol_frac': info.get('ss_lag_on_viol_frac'),
        }
        safe_write_csv(csv_path, fieldnames=list(row.keys()), rows=[row])



    # Save models after training
    save_dir = Path(training_cfg.get('save_dir')) / regime_name(regime)
    save_dir.mkdir(parents=True, exist_ok=True)
    model_filename = model_filename_for(regime, env_cfg, training_cfg, int(seed))
    prefix = 'agent'
    for i, agent in enumerate(agents):
        agent_filepath = save_dir / f"{prefix}_{i}_{model_filename}"
        save_agent(agent, agent_filepath)

    return env, agents, last_info


def run_regime_worker(args_tuple):
    """Process worker: one regime per process; iterate seeds sequentially.

    args_tuple: (regime, env_cfg, training_cfg, wandb_silent, cpu_core)
    """
    regime, env_cfg, training_cfg, wandb_silent, cpu_core = args_tuple

    # Optional CPU affinity pinning on Linux
    if sys.platform.startswith('linux') and cpu_core is not None:
        os.sched_setaffinity(0, {int(cpu_core)})



    # WandB: one run per regime (process)
    wandb_cfg = training_cfg.get('wandb', {})
    use_wandb = bool(wandb_cfg.get('use', True))
    run_config = {
        'regime': regime,
        'env': {**{k: env_cfg[k] for k in env_cfg if k in env_cfg}},
        'training': {k: v for k, v in training_cfg.items() if k not in ['wandb', 'ppo', 'save_dir']},
    }
    run_name = (
        f"{regime}_N{env_cfg['num_agents']}_R{env_cfg['num_rooms']}"
        f"_C{env_cfg['init_clean']}_d{env_cfg['task_damage']}_u{env_cfg['clean_increase']}"
        f"_kn{env_cfg.get('k_norm', 'NA')}"
    )
    # WandB: create one run per seed (avoid mixing seeds in a single run)

    # Seeds (YAML only)
    seeds_cfg = training_cfg.get('seeds', training_cfg.get('seed', 42))
    seeds: List[int] = []
    if isinstance(seeds_cfg, list):
        seeds = [int(s) for s in seeds_cfg]
    elif isinstance(seeds_cfg, int):
        seeds = [int(seeds_cfg)]
    elif isinstance(seeds_cfg, str):
        # Accept comma-separated or Python list-like strings
        if ',' in seeds_cfg:
            seeds = [int(s.strip()) for s in seeds_cfg.split(',') if s.strip()]
        else:
            seeds = [int(seeds_cfg.strip())]
    else:
        seeds = [42]

    # Eval params
    eval_eps = int(training_cfg.get('eval_episodes', 20))
    eval_epsilon = float(training_cfg.get('eval_epsilon', 0.0))
    verbose = bool(training_cfg.get('eval_verbose_actions', False) or training_cfg.get('regime_eval', {}).get('verbose_actions', False))

    # Sequentially run seeds
    for seed in seeds:
        use_wandb_seed = maybe_init_wandb(
            use_wandb,
            wandb_cfg,
            f"{run_name}_seed{int(seed)}",
            group=f"regime_{regime}",
            tags=[
                f"regime:{regime}",
                f"seed:{int(seed)}",
                f"peer:{regime in PEER_REGIMES}"
            ],
            config={**run_config, 'seed': int(seed)},
            silent=bool(wandb_silent),
        )
        if use_wandb_seed:
            wandb_log({"debug/k_norm": env_cfg.get('k_norm'), 'seed': int(seed)})

        env, agents, last_info = train_one_regime(regime, env_cfg, training_cfg, int(seed), bool(wandb_silent))
        if training_cfg.get('skip_eval', False):
            # --no_eval: checkpoints and training logs only.
            if use_wandb_seed and wandb is not None:
                wandb.finish()
            continue
        summary = evaluate_with_agents(regime, env_cfg, agents, int(seed), eval_eps, eval_epsilon, verbose,
                                       out_dir=str(training_cfg.get('save_dir', '.')))
        if use_wandb_seed:
            # Log brief summary with run_seed for quick tracking
            wandb_log({
                'run_seed': int(seed),
                'final_avg_reward': float(summary.get('avg_collective_reward', 0.0)),
                'final_avg_task_completed': float(summary.get('avg_average_task_completed', 0.0)),
                'final_avg_task_success_rate': float(summary.get('avg_average_task_success_rate', 0.0)),
            })
            if wandb is not None:
                wandb.finish()
    return {'regime': regime, 'seeds': seeds}


    

def _critic_diagnostics(agents) -> Dict[str, float]:
    """Aggregate Agent.diag over agents into episode-level keys (0/nan if no critic)."""
    ds = [getattr(a, 'diag', None) for a in agents]
    ds = [d for d in ds if isinstance(d, dict)]
    def _sum(k): return float(sum(d.get(k, 0.0) for d in ds))
    def _ratio(num, den):
        s = _sum(den)
        return float(_sum(num) / s) if s > 0 else float('nan')
    return {
        'ss_applied_sum': _sum('applied_sum'),            # intrinsic penalty actually subtracted
        'ss_hat_taken_mean': _ratio('shat_taken_sum', 'n_steps'),
        'ss_ant_steps': int(_sum('ant_steps')),
        'ss_hat_ant_comply_mean': _ratio('ant_comply_sum', 'ant_comply_n'),
        'ss_hat_ant_noncomply_mean': _ratio('ant_noncomply_sum', 'ant_noncomply_n'),
        # s_hat(o, a_taken) on steps the env flagged as a violation vs all other steps
        'ss_viol_steps': int(_sum('viol_n')),
        'ss_hat_viol_mean': _ratio('viol_sum', 'viol_n'),
        'ss_hat_noviol_mean': _ratio('noviol_sum', 'noviol_n'),
        'ss_ant_comply_steps': int(_sum('ant_comply_n')),
        'ss_ant_noncomply_steps': int(_sum('ant_noncomply_n')),
        # further diagnostics
        'ss_applied_noviol_sum': _sum('applied_noviol_sum'),   # penalty on non-violating steps
        'ss_update_corr_mean': _ratio('upd_corr_sum', 'upd_corr_n'),  # corr(applied, violated) per update
        'ss_n_updates': int(_sum('upd_n')),                    # learner updates this episode (all agents)
        # lagged peer target (ss_peer_lag; all 0/nan otherwise)
        'ss_lag_attached_sum': _sum('lag_attached_sum'),
        'ss_lag_dropped_sum': _sum('lag_dropped_sum'),
        'ss_lag_on_viol_frac': _ratio('lag_on_viol_sum', 'lag_attached_sum'),
    }


def _describe_step(label: str, result) -> str:
    parts = []
    for agent, outcome in enumerate(result.outcomes):
        action = outcome.requested
        room = getattr(action, 'room', None)
        target = f"({room})" if room is not None else ''
        start = result.before.agents[agent].room
        parts.append(f"A{agent}@r{'-' if start is None else start}:"
                     f"{type(action).__name__.upper()}{target}")
    return f"[{label}] step {result.after.step}: " + " | ".join(parts)


def play_episode(env: Environment, agents, *, seed: Optional[int] = None,
                 epsilon: float = 0.0, label: Optional[str] = None) -> EpisodeMetrics:
    """Run one episode without learning and return its metrics. Agents act by
    their `eval_action` rule: sampling from the policy (default) or greedily.
    `seed` restarts the environment's random stream and the agents' evaluation
    sampling streams, so an episode is reproducible; `epsilon` mixes in
    uniformly random actions; `label` prints every joint action."""
    layout = ObsLayout(env.num_rooms)
    sanction_enabled = env.scenario.enforcement.sanction_action_active
    state = env.reset(seed=seed)
    if seed is not None:
        for agent in agents:
            agent.seed_eval(seed)
    metrics = EpisodeMetrics(env.scenario)
    while not state.done:
        obs = encode_observations(state, env.scenario)
        masks = layout.action_masks(obs, sanction_enabled)
        actions = [
            random.randint(0, layout.num_actions - 1)
            if epsilon > 0.0 and random.random() < epsilon
            else agent.act(obs[i], masks[i], explore=False)
            for i, agent in enumerate(agents)
        ]
        result = env.step(layout.decode_joint(actions))
        metrics.update(result)
        if label:
            print(_describe_step(label, result))
        state = result.after
    return metrics


def run_episode(env: Environment, agents, training=True, reward_mode="individual"):
    """Run one episode. Returns (episode_length, info), where info is the episode's
    `EpisodeMetrics.as_dict()` plus the self-sanction critic diagnostics.

    reward_mode: 'individual' (default) gives each learner its agent's own reward; 'team' stores the collective reward (sum over agents) for every agent,
    a cooperative/shared-reward objective that lets enforcement roles specialise
    (an agent may sacrifice its own task to sanction if it raises the team return).
    """
    for agent in agents:
        agent.reset_episode_diagnostics()
    layout = ObsLayout(env.num_rooms)
    sanction_enabled = env.scenario.enforcement.sanction_action_active
    state = env.reset()
    obs = encode_observations(state, env.scenario)
    masks = layout.action_masks(obs, sanction_enabled)
    metrics = EpisodeMetrics(env.scenario)

    while not state.done:
        actions = choose_actions(agents, obs, masks, explore=training)
        result = env.step(layout.decode_joint(actions))
        metrics.update(result)
        state = result.after
        next_obs = encode_observations(state, env.scenario)
        next_masks = layout.action_masks(next_obs, sanction_enabled)

        if training:
            # Under 'team' mode every agent receives the collective reward
            # (cooperative shared objective).
            rewards = result.reward_totals
            if reward_mode == "team":
                rewards = [float(sum(rewards))] * len(rewards)
            observe_step(agents, obs, masks, actions, rewards, result, next_obs, next_masks,
                         env.scenario)
            # Update schedule: each agent gets an update call every 2 environment steps
            if state.step % 2 == 0:
                for agent in agents:
                    train_metrics = agent.update()
                    if train_metrics and agent.use_wandb and wandb is not None:
                        # Use a custom step metric to avoid global-step monotonicity issues
                        payload = {f"agent{agent.agent_id}/{k}": v
                                   for k, v in train_metrics.items() if v is not None}
                        payload['env_step'] = int(state.step)
                        wandb.log(payload)
        obs, masks = next_obs, next_masks

    info = {**metrics.as_dict(), **_critic_diagnostics(agents)}
    return metrics.steps, info

def main():
    parser = argparse.ArgumentParser(description='Train')
    parser.add_argument('--config', type=str, required=True, help='Path to the experiment YAML')
    parser.add_argument('--wandb_silent', action='store_true', help='Silence wandb console output (sets WANDB_SILENT=true, WANDB_CONSOLE=off)')
    parser.add_argument('--eval_epsilon', type=float, default=None, help='Evaluation epsilon (epsilon-greedy during eval); overrides YAML training.eval_epsilon')
    parser.add_argument('--no_eval', action='store_true', help='Train and save checkpoints only; skip the post-training evaluation (no regime_evaluation CSVs)')
    parser.add_argument('--eval_verbose_actions', action='store_true', help="Print each agent's action at every step during evaluation")
    args_cli = parser.parse_args()

    # Load YAML
    with open(args_cli.config, 'r') as f:
        cfg = yaml.safe_load(f)

    env_cfg = cfg['environment']
    training_cfg = cfg['training']


    # CLI overrides for eval params
    if getattr(args_cli, 'eval_epsilon', None) is not None:
        training_cfg['eval_epsilon'] = float(args_cli.eval_epsilon)
    if args_cli.no_eval:
        training_cfg['skip_eval'] = True
    if getattr(args_cli, 'eval_verbose_actions', False):
        training_cfg['eval_verbose_actions'] = True

    # WandB noise control
    wandb_cfg = training_cfg.get('wandb', {})
    wandb_silent = bool(getattr(args_cli, 'wandb_silent', False) or wandb_cfg.get('silent', False))
    if not bool(wandb_cfg.get('use', True)):
        os.environ['WANDB_MODE'] = 'disabled'

    # Regimes from YAML only (default to ['none'] if absent)
    strategies = cfg.get('regime_eval', {}).get('strategies', ['none'])
    if isinstance(strategies, str):
        parts = [s.strip() for s in strategies.split(',') if s.strip()]
        strategies = parts if parts else ['none']
    regimes = list(dict.fromkeys(strategies))  # de-dup but keep order

    # Parallel: one process per regime, up to 8 processes
    max_procs = min(len(regimes), 8)
    cpu_cnt = max(1, os.cpu_count() or 1)
    worker_args = []
    for idx, regime in enumerate(regimes):
        cpu_core = idx % cpu_cnt
        worker_args.append((regime, env_cfg, training_cfg, wandb_silent, cpu_core))

    print(f"Launching multi-regime training: regimes={regimes}, processes={max_procs}")
    with mp.get_context('spawn').Pool(processes=max_procs) as pool:
        _ = pool.map(run_regime_worker, worker_args)
    return
    

if __name__ == "__main__":
    main()
