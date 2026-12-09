#!/bin/zsh
# The runs behind the comparison of mechanisms: ISR and EMIL-I-A, 500 enforcement and 500
# sanction-free episodes, one process per job.
# Usage: zsh run_trajectories.sh [n_parallel]   (default 9)
set -u
cd "$(dirname "$0")"
PY=${PY:-python}          # interpreter; override with PY=/path/to/python
OUT=results/baselines/trajectories
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
# Keys on the command line of run_baselines.py; names in the result files.
typeset -A ENVIRONMENT=(per personal sim simultaneous seq sequential)
typeset -A REGIME=(ind individual indp individual_and_peer grp group grpp group_and_peer peer peer none none)
typeset -A METHOD=(isr internal_social_reward isrsame internal_social_reward_same_step emilia emilia control control)

if [[ ${TRAJ_WORKER:-0} == 1 ]]; then        # ---- worker: one (regime env tag seed) job
  regime=$1; env=$2; tag=$3; s=$4
  method=$tag; lag=1
  # isrsame: the ISR with a peer sanction credited to the step it arrives at, not the one before
  if [[ $tag == isrsame ]]; then method=isr; lag=0; fi
  stem=${ENVIRONMENT[$env]}_${METHOD[$tag]}_seed${s}
  # a summary row, and one row per sanction-free episode: the trajectory IL is computed from
  csv=$OUT/${REGIME[$regime]}/${stem}.csv
  traj=$OUT/${REGIME[$regime]}/${stem}_trajectory.csv
  log=$OUT/logs/${REGIME[$regime]}_${stem}.log
  # a job whose trajectory exists is skipped; no checkpoints are saved (--ckpt_root '')
  if [[ -s $traj ]]; then echo "[skip] $traj exists" >> $OUT/logs/driver.log; exit 0; fi
  $PY run_baselines.py --envs $env --methods $method --seeds $s --regime $regime \
      --episodes_train 500 --episodes_cont 500 --isr_peer_lag $lag --ckpt_root '' \
      --out $csv --traj_out $traj > $log 2>&1
  echo "[done rc=$?] $regime $env $tag seed$s $(date +%H:%M:%S)" >> $OUT/logs/driver.log
  exit 0
fi

P=${1:-9}                                      # ---- driver
mkdir -p $OUT/individual $OUT/peer $OUT/logs
jobs_file=$OUT/jobs.txt; : > $jobs_file
# (regime, method), each on the three environments and seeds 0-9
for pair in "peer isr" "peer isrsame" "ind isr" "peer emilia"; do
  regime=${pair% *}; tag=${pair#* }
  for env in per sim seq; do
    for s in 0 1 2 3 4 5 6 7 8 9; do echo "$regime $env $tag $s" >> $jobs_file; done
  done
done
echo "[traj] $(wc -l < $jobs_file | tr -d ' ') jobs, $P parallel, started $(date)" | tee -a $OUT/logs/driver.log
xargs -P $P -L 1 env TRAJ_WORKER=1 zsh run_trajectories.sh < $jobs_file
echo "[traj] finished $(date)" | tee -a $OUT/logs/driver.log
