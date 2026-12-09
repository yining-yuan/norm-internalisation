# Beyond Compliance: Norm Internalisation in Multi-Agent Systems

Code, results and trained parameters for the paper. 
Agents learn to complete tasks under a cleaning norm enforced by a central authority, by peers, or by both. 
The sanctions are then removed to test whether compliance persists.

![Method overview: enforcement, the self-sanction critic, and the sanction-removed environment](docs/method_overview.png)

During enforcement each agent learns with PPO and fits a self-sanction critic to the
sanctions it receives. After the sanctions are removed, the frozen critic's prediction is
subtracted from the agent's reward.

## Create your own experiment

A `Norm` says when it is detached for an agent (its antecedent holds) and which actions
comply. A `Learner` chooses actions and updates its parameters. The config selects both.

Copy a config in `configurations/`, for example `personal_self_sanction.yaml`
to `my_experiment.yaml`. In the copy, set `training.save_dir: ./models/my_experiment` and
change what you want to study. For a quick first run, also set `num_episodes: 20` and
`seeds: [0]`. Then train, and continue without sanctions:

```bash
python train_parallel_seeds.py --config configurations/my_experiment.yaml --regimes ind,grp
python run_continuation.py --envs my_experiment --config_name my_experiment.yaml \
    --regimes ind,grp --n_seeds 1 --episodes 20 --out results/my_experiment
```

Checkpoints and training logs go to `models/my_experiment/`, the continuation to
`results/my_experiment/my_experiment_continuation.csv`. `--n_seeds` is the number of seeds
trained. Training skips a regime and seed whose checkpoints exist: pass `--force` to retrain.

### Add a norm

Subclass `Norm` in `environment/norms.py` and add the class to `NORMS`. For example, a prohibition
on working that keeps the antecedent and the parameter `k_norm` of the cleaning norm:

```python
from environment.actions import Work

@dataclass(frozen=True, slots=True)
class NoWorkWhenDirty(CleanWhenDirty):
    kind: ClassVar[str] = "prohibition"

    def complies(self, room, executed):
        return not isinstance(executed, Work)

NORMS: dict[str, type[Norm]] = {
    "clean_when_dirty": CleanWhenDirty,
    "no_work_when_dirty": NoWorkWhenDirty,
}
```

Select it with `environment.norm: no_work_when_dirty`. For another antecedent, implement
`detached_rooms`. For other parameters, name them in `config_keys` and read them in
`from_config`. A run has one norm, and it is detached for an agent with respect to one room
at a time.

### Add a learner

Copy `agents/ppo.py` to `agents/custom_ppo.py`, rename the class to `CustomPPO` and set
`name = "custom_ppo"`. Add `"custom_ppo": CustomPPO` to `LEARNERS` in `agents/agent.py`. In the
config, set `training.algorithm: custom_ppo` and rename the block `training.ppo` to
`training.custom_ppo`. The three names must agree. Then change the algorithm:
`agents/learner.py` documents each method of the `Learner` interface.

- `Transition.reward` already includes the self-sanction. Do not subtract the critic's
  prediction again.
- `act` returns an action that the mask allows.
- `reset` clears the collected experience and keeps the parameters. `freeze` keeps the
  parameters fixed while `observe` and `update` are still called.

New actions or observation features also need changes in `environment/actions.py`,
`environment/transitions.py` and `environment/encoding.py`. The paper's statistics, the norm identification
and EMIL-I-A are specific to the paper's experiments.

## Layout

| path | what it holds |
| --- | --- |
| `agents/` | the agent, the PPO learner, the self-sanction critic, and the compared mechanisms ISR and EMIL-I-A |
| `environment/` | the gridworld: rooms, tasks, norms, sanctions, rewards, observations, metrics |
| `configurations/` | one YAML file per experiment |
| `train.py`, `run_continuation.py`, ... | the scripts that run experiments, listed below |
| `analysis/` | the statistics, the comparison and the figures of the paper |
| `utilities/` | names on disk and CSV writing |
| `models/` | trained parameters and per-episode training logs, one folder per config |
| `results/` | stored results: `continuation/`, `appendix/`, `baselines/` |

## Scripts

| script | what it does |
| --- | --- |
| `train_parallel_seeds.py` | enforcement training, one process per (regime, seed) |
| `train.py` | the training loop; run directly, it trains every regime of a config, one process per regime |
| `run_continuation.py` | 500 sanction-free episodes from each checkpoint: `ppo_off`, `ss_on`, `frozen` |
| `evaluation.py` | evaluates saved policies on many evaluation seeds |
| `run_baselines.py` | enforcement, then the sanction-free continuation, for one compared mechanism |
| `run_trajectories.sh` | the runs of the paper's comparison |
| `experiment_common.py` | shared by the scripts above: configs, seeds, checkpoints, the continuation loop |
| `analysis/internalisation_statistics.py` | the statistics of the paper, into `results/continuation/` |
| `analysis/appendix_statistics.py` | the appendix statistics |
| `analysis/compare_mechanisms.py` | the comparison and its tests |
| `analysis/plot_internalisation_figures.py` | the four figures |
| `analysis/norm_identification.py` | which candidate norm is worth prescribing |

## Configurations

`configurations/{personal,simultaneous,sequential}.yaml` hold the environment and
PPO settings of every run: 8 agents, 4 rooms, 500 episodes, 10 seeds. The other configs add:

| part of the name | meaning |
| --- | --- |
| `_self_sanction` | the agents carry the self-sanction critic |
| `_previous_step` | the critic credits a peer sanction to the step before it is received: the critic of the paper for I&P, G&P and Peer. Without it the critic is fitted to the sanction received at each step, the ablation for those regimes |
| `_budget_2` | the authority monitors 2 of the 4 rooms (coverage B = 0.5; otherwise every room, B = 1) |

## Compared mechanisms

Run under the same train-then-withdraw protocol as the self-sanction critic, on the three
environments. Their policies at the end of enforcement are in `models/baselines/`.

| module | class | source | after the sanctions are withdrawn |
| --- | --- | --- | --- |
| `agents/control.py` | `Control` | plain PPO ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)) | no internal signal |
| `agents/emilia.py` | `EMILIA` | EMIL-I-A ([Villatoro et al., 2015](https://doi.org/10.18564/jasss.2759)) | the complying action is forced once the norm is internalised |
| `agents/internal_social_reward.py` | `ISRIntrinsic` | ISR ([Rong and Kleiman-Weiner, 2024](https://rlj.org/papers/rong2024value)) | a fitted model of the sanction is added to the reward |

- Schulman, J., Wolski, F., Dhariwal, P., Radford, A. and Klimov, O. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). arXiv:1707.06347.
- Villatoro, D., Andrighetto, G., Conte, R. and Sabater-Mir, J. (2015). [Self-Policing Through Norm Internalization: A Cognitive Solution to the Tragedy of the Digital Commons in Social Networks](https://doi.org/10.18564/jasss.2759). *Journal of Artificial Societies and Social Simulation*, 18(2), 2.
- Rong, F. and Kleiman-Weiner, M. (2024). [Value Internalization: Learning and Generalizing from Social Reward](https://rlj.org/papers/rong2024value). *Reinforcement Learning Journal*, 3, 1060-1071.

## Install

Use Python 3.11. The release has been checked with Python 3.11 on macOS.
`requirements.txt` pins the direct dependencies to the versions used for those checks.

From the repository root, create and activate a virtual environment, then install the dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -3.11 -m venv .venv` and `.venv\Scripts\Activate.ps1`
for the first two steps. The baseline batch script requires `zsh`.

Run every command from the repository root. Checkpoint paths are up to 194 characters long:
on Windows, unpack close to the drive root or enable long paths.

## Reproduce the paper

From the stored results (no training, seconds each):

```bash
python analysis/internalisation_statistics.py     # compliance, internalisation, outcomes
python analysis/appendix_statistics.py            # appendix statistics
python analysis/compare_mechanisms.py             # comparison with ISR and EMIL-I-A
python analysis/norm_identification.py            # norm identification
python analysis/plot_internalisation_figures.py   # figures
```

From scratch (`<environment>` is `personal`, `simultaneous` or `sequential`; 10 seeds each):

```bash
# 1. Enforcement, 500 episodes  ->  models/<name of the config>/
T="python train_parallel_seeds.py --jobs 10"
C=configurations
$T --config $C/<environment>_self_sanction.yaml                        --regimes none,ind,indp,grp,grpp,peer
$T --config $C/<environment>_self_sanction_budget_2.yaml               --regimes none,ind,indp,grp,grpp,peer
$T --config $C/<environment>_previous_step_self_sanction.yaml          --regimes peer,indp,grpp
$T --config $C/<environment>_previous_step_self_sanction_budget_2.yaml --regimes indp,grpp

# 2. Sanction-free continuation, 500 episodes  ->  results/continuation/
R="python run_continuation.py --envs per,sim,seq --jobs 10"
$R
$R --variant _budget_2 --tag _budget_2
$R --arms ss_on --regimes peer,indp,grpp --tag _previous_step \
   --config_name '{env}_previous_step_self_sanction.yaml'
$R --arms ss_on --regimes indp,grpp --tag _previous_step_budget_2 \
   --config_name '{env}_previous_step_self_sanction_budget_2.yaml'
$R --arms frozen --regimes ind,indp,grp,grpp,peer --tag _controls

# 3. ISR and EMIL-I-A  ->  results/baselines/trajectories/
zsh run_trajectories.sh
```
