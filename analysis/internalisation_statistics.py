"""Internalisation statistics of the paper, from the enforcement and continuation logs.

Writes enforcement_statistics.csv, internalisation_statistics_<budget>.csv and
outcomes_statistics_<budget>.csv next to the continuation logs.

Usage:  python analysis/internalisation_statistics.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utilities.file_names import environment_name, regime_name  # noqa: E402

CONT_DIR = ROOT / "results" / "continuation"

ENVS = ("per", "sim", "seq")
# Ordered by how directly the sanction is attributed to the violator.
REGIMES = ("ind", "indp", "grpp", "grp", "peer", "none")
# tag -> (continuation suffix, model dir suffix, coverage fraction B of the paper)
BUDGETS = {"b4": ("", "_self_sanction", "1"), "b2": ("_budget_2", "_self_sanction_budget_2", "0.5")}
BUDGET_NAMES = {"b4": "budget_4", "b2": "budget_2"}   # tag -> name in the statistics files
# A peer sanction is received one step after the violation it answers. The critic of the
# paper credits it to that earlier step (training.self_sanction_peer_lag); the first batch
# of runs fitted the critic to the sanction received at each step. The critic does not act
# during enforcement, so both batches train the same policies and share the PPO arm and
# C^enf; `continuation` and `check_shared_enforcement` verify that.
# tag -> regime -> (continuation suffix, model dir suffix) of the runs with the paper's
# critic, for the regimes with a peer channel. Without an authority the monitoring budget
# does not apply, so Peer has a single batch.
PAPER_CRITIC = {
    "b4": {regime: ("_previous_step", "_previous_step_self_sanction") for regime in ("indp", "grpp", "peer")},
    "b2": {"indp": ("_previous_step_budget_2", "_previous_step_self_sanction_budget_2"),
           "grpp": ("_previous_step_budget_2", "_previous_step_self_sanction_budget_2"),
           "peer": ("_previous_step", "_previous_step_self_sanction")},
}
SAME_STEP_ARM = "ss_same"   # the critic fitted to the sanction received at each step

K0 = 20            # continuation warm-up episodes excluded from IL
IL_BLOCK = 20      # IL is the lowest mean compliance over blocks of this many episodes
TOLERANCE = 0.10   # epsilon of the internalisation definition: C^enf - IL <= epsilon
ENF_TAIL = 10      # enforcement episodes averaged for C^enf
ALPHA = 0.05
# Enforcement "did not establish the norm" if C^enf is not above this margin
# over the no-enforcement level of the same environment.
ESTABLISHED_MARGIN = 0.10
OUTCOME_TAIL = 50  # episodes averaged at the end of each stage for outcome metrics
# key -> (log column, panel title, decimals)
OUTCOMES = {
    "locks": ("total_room_locks", "Room locks per episode (lower is better)", 1),
    "tsr": ("average_task_success_rate", "Task success rate (higher is better)", 2),
}


def ci95(values: pd.Series) -> float:
    n = len(values)
    return float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n))


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    m, adjusted, running = len(pvalues), [0.0] * len(pvalues), 0.0
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def internalisation_level(vr, block: int = IL_BLOCK) -> float:
    """IL of one run: the lowest mean compliance over consecutive blocks of `block` episodes.
    `vr` is the per-episode violation rate in episode order, warm-up already removed.
    """
    # A single episode is a noisy estimate of the policy's compliance: the lowest of several
    # hundred episodes lies well below the compliance of a policy that does not change at all
    # (the frozen-policy control). Hence block means; block=1 gives the lowest single episode.
    compliance = 1.0 - np.asarray(vr, dtype=float)
    n_blocks = len(compliance) // block   # a shorter last block is dropped
    if n_blocks == 0:
        raise ValueError(f"{len(compliance)} episodes are fewer than one block of {block}")
    return float(compliance[:n_blocks * block].reshape(n_blocks, block).mean(axis=1).min())


def il_per_seed(after: pd.DataFrame, keys: list[str], block: int = IL_BLOCK) -> pd.Series:
    """IL for every group of `keys` (which must identify one run) in a continuation log
    whose warm-up episodes have been removed."""
    ordered = after.sort_values([*keys, "episode"])
    return ordered.groupby(keys)["vr"].apply(lambda vr: internalisation_level(vr.to_numpy(), block))


def training_log(env: str, regime: str, tag: str = "b4", same_step: bool = False, **kw) -> pd.DataFrame:
    """Enforcement log of the runs behind the paper's numbers, or with `same_step` of the
    first batch (the critic's columns differ between the two batches of a peer-channel
    regime, the policy's do not)."""
    model_suffix = BUDGETS[tag][1] if same_step else PAPER_CRITIC[tag].get(regime, BUDGETS[tag][:2])[1]
    return pd.read_csv(ROOT / "models" / f"{environment_name(env)}{model_suffix}"
                       / f"{regime_name(regime)}_training.csv", **kw)


def continuation(env: str, tag: str = "b4", usecols=("arm", "regime", "seed", "episode", "vr")) -> pd.DataFrame:
    """Continuation log of one environment after withdrawal. Arms: "ppo_off" (PPO),
    "ss_on" (the paper's critic) and, for the regimes with a peer channel, SAME_STEP_ARM.
    Raises if the paper's critic did not continue from the policies of the PPO arm."""
    columns = list(dict.fromkeys([*usecols, "arm", "regime", "seed", "policy_hash0"]))
    base = pd.read_csv(CONT_DIR / f"{environment_name(env)}_continuation{BUDGETS[tag][0]}.csv", usecols=columns)
    batches, frames = {}, []
    for regime, rows in base.groupby("regime"):
        source = PAPER_CRITIC[tag].get(regime)
        if source is None:
            frames.append(rows)
            continue
        if source[0] not in batches:
            batches[source[0]] = pd.read_csv(CONT_DIR / f"{environment_name(env)}_continuation{source[0]}.csv",
                                             usecols=columns)
        critic = batches[source[0]]
        critic = critic[(critic.regime == regime) & (critic.arm == "ss_on")]
        ppo, same_step = rows[rows.arm == "ppo_off"], rows[rows.arm == "ss_on"]
        if not ppo.groupby("seed").policy_hash0.first().equals(critic.groupby("seed").policy_hash0.first()):
            raise ValueError(f"{tag} {env} {regime}: the paper's critic and PPO continue from different policies")
        frames += [ppo, critic, same_step.assign(arm=SAME_STEP_ARM)]
    return pd.concat(frames, ignore_index=True)[list(usecols)]


def check_shared_enforcement(tag: str) -> None:
    """The two batches of a peer-channel regime must have identical enforcement runs in
    everything the policy determines."""
    columns = ["seed", "episode", "vr", "average_task_success_rate", "total_room_locks", "psf", "reward"]
    for env in ENVS:
        for regime, (_, model_suffix) in PAPER_CRITIC[tag].items():
            if model_suffix == BUDGETS[tag][1]:
                continue
            key = ["seed", "episode"]
            first = training_log(env, regime, tag, same_step=True,
                                 usecols=columns).sort_values(key).reset_index(drop=True)
            paper = training_log(env, regime, tag, usecols=columns).sort_values(key).reset_index(drop=True)
            if not first.equals(paper):
                raise ValueError(f"{tag} {env} {regime}: enforcement logs of the two critic batches differ")


def cell_stats(tag: str) -> pd.DataFrame:
    rows = []
    for env in ENVS:
        cont = continuation(env, tag)
        for regime in REGIMES:
            train = training_log(env, regime, tag, usecols=["seed", "episode", "vr"])
            # C^enf: mean compliance over the last ENF_TAIL enforcement episodes, per seed.
            tail = train[train.episode > train.episode.max() - ENF_TAIL]
            c_enf = 1.0 - tail.groupby("seed")["vr"].mean()

            # Continuation episodes are numbered on from the enforcement run
            # (500, 501, ...), so the warm-up is counted from the first one.
            sub = cont[cont.regime == regime]
            after = sub[sub.episode >= sub.episode.min() + K0]
            # IL per seed in both arms; il_min is the lowest single episode of the same window.
            il = il_per_seed(after, ["arm", "seed"]).unstack("arm")
            il_min = il_per_seed(after, ["arm", "seed"], block=1).unstack("arm")
            ppo, ss = il["ppo_off"], il["ss_on"]
            if not (ppo.index.equals(ss.index) and ppo.index.equals(c_enf.index)):
                raise ValueError(f"{tag} {env} {regime}: seeds differ between arms / training log")
            diff = ss - ppo
            rows.append(dict(
                budget=tag, env=env, regime=regime, n_seeds=len(diff),
                c_enf_mean=c_enf.mean(), c_enf_sd=c_enf.std(ddof=1), c_enf_ci=ci95(c_enf),
                ppo_mean=ppo.mean(), ppo_sd=ppo.std(ddof=1), ppo_ci=ci95(ppo),
                ss_mean=ss.mean(), ss_sd=ss.std(ddof=1), ss_ci=ci95(ss),
                diff_mean=diff.mean(), diff_ci_lo=diff.mean() - ci95(diff),
                diff_ci_hi=diff.mean() + ci95(diff),
                d_z=diff.mean() / diff.std(ddof=1),
                # one-sided paired t-test over seeds: SS > PPO
                p=float(stats.ttest_rel(ss, ppo, alternative="greater").pvalue),
                # drop from the end of enforcement, C^enf - IL, per seed
                ppo_drop_mean=(c_enf - ppo).mean(), ppo_drop_ci=ci95(c_enf - ppo),
                ss_drop_mean=(c_enf - ss).mean(), ss_drop_ci=ci95(c_enf - ss),
                # the lowest single episode, for the appendix
                ppo_min_mean=il_min["ppo_off"].mean(), ppo_min_sd=il_min["ppo_off"].std(ddof=1),
                ss_min_mean=il_min["ss_on"].mean(), ss_min_sd=il_min["ss_on"].std(ddof=1),
            ))
    df = pd.DataFrame(rows)
    # Holm over the cells of one budget. `none` has no sanctions, so there is nothing to
    # internalise and it is not tested.
    tested = df.regime != "none"
    df["p_holm"] = np.nan
    df.loc[tested, "p_holm"] = holm(df.loc[tested, "p"].tolist())
    df["significant"] = df["p_holm"] < ALPHA
    # Enforcement established the norm if C^enf exceeds the no-enforcement level of the same
    # environment by the margin.
    none_level = df[df.regime == "none"].set_index("env")["c_enf_mean"]
    df["established"] = (df.regime == "none") | (
        df.c_enf_mean > df.env.map(none_level) + ESTABLISHED_MARGIN)
    # Definition 6: an established norm whose mean drop is within the tolerance.
    sanctioned = df.regime != "none"
    df["ppo_internalised"] = sanctioned & df.established & (df.ppo_drop_mean <= TOLERANCE)
    df["ss_internalised"] = sanctioned & df.established & (df.ss_drop_mean <= TOLERANCE)
    return df


def outcome_stats(tag: str) -> pd.DataFrame:
    """Per cell and metric: end of enforcement, then both arms after withdrawal."""
    columns = [c for c, _, _ in OUTCOMES.values()]
    rows = []
    for env in ENVS:
        cont = continuation(env, tag, usecols=["arm", "regime", "seed", "episode", *columns])
        for regime in REGIMES:
            train = training_log(env, regime, tag, usecols=["seed", "episode", *columns])
            # Outcomes are means over the last OUTCOME_TAIL episodes of each stage.
            enf_all = train[train.episode > train.episode.max() - OUTCOME_TAIL].groupby("seed")[columns].mean()
            sub = cont[cont.regime == regime]
            after = sub[sub.episode > sub.episode.max() - OUTCOME_TAIL].groupby(["arm", "seed"])[columns].mean()
            for metric, (column, _, _) in OUTCOMES.items():
                enf, ppo, ss = enf_all[column], after.loc["ppo_off", column], after.loc["ss_on", column]
                if not (ppo.index.equals(ss.index) and ppo.index.equals(enf.index)):
                    raise ValueError(f"{tag} {env} {regime}: seeds differ between arms / training log")
                diff = ss - ppo
                sd = diff.std(ddof=1)
                rows.append(dict(
                    budget=tag, metric=metric, env=env, regime=regime, n_seeds=len(diff),
                    enf_mean=enf.mean(), enf_sd=enf.std(ddof=1), enf_ci=ci95(enf),
                    ppo_mean=ppo.mean(), ppo_sd=ppo.std(ddof=1), ppo_ci=ci95(ppo),
                    ss_mean=ss.mean(), ss_sd=ss.std(ddof=1), ss_ci=ci95(ss),
                    diff_mean=diff.mean(), diff_ci_lo=diff.mean() - ci95(diff),
                    diff_ci_hi=diff.mean() + ci95(diff),
                    d_z=diff.mean() / sd if sd > 0 else np.nan,
                    # two-sided paired t-test over seeds
                    p=float(stats.ttest_rel(ss, ppo).pvalue),
                ))
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    # Holm per metric.
    for metric in OUTCOMES:
        tested = (df.metric == metric) & (df.regime != "none")
        df.loc[tested, "p_holm"] = holm(df.loc[tested, "p"].tolist())
    df["significant"] = df["p_holm"] < ALPHA
    return df


# ---------------------------------------------------------------- enforcement: hybrid against centralised

HYBRID_OF = {"indp": "ind", "grpp": "grp"}     # hybrid -> the centralised regime it extends
NO_AUTHORITY = ("peer", "none")                # the monitoring budget does not apply


def enforcement_compliance(tag: str) -> pd.DataFrame:
    """Per (env, regime, seed): mean compliance over the last ENF_TAIL enforcement episodes."""
    frames = []
    for env in ENVS:
        for regime in REGIMES:
            log = training_log(env, regime, tag, usecols=["seed", "episode", "vr"])
            tail = log[log.episode > log.episode.max() - ENF_TAIL]
            c = (1.0 - tail.groupby("seed")["vr"].mean()).rename("c_enf").reset_index()
            frames.append(c.assign(budget=tag, env=env, regime=regime))
    return pd.concat(frames, ignore_index=True)


def enforcement_stats(tags=("b4", "b2")) -> pd.DataFrame:
    """Cell means with 95% CI, and hybrid vs its centralised regime (paired by seed,
    two-sided t, Holm over all hybrid cells)."""
    seeds = pd.concat([enforcement_compliance(tag) for tag in tags], ignore_index=True)
    rows = []
    for (tag, env, regime), d in seeds.groupby(["budget", "env", "regime"]):
        row = dict(budget=tag, env=env, regime=regime, n_seeds=d.seed.nunique(),
                   c_enf_mean=d.c_enf.mean(), c_enf_sd=d.c_enf.std(ddof=1), c_enf_ci=ci95(d.c_enf),
                   diff_mean=np.nan, diff_ci_lo=np.nan, diff_ci_hi=np.nan, d_z=np.nan, p=np.nan)
        if regime in HYBRID_OF:
            base = seeds[(seeds.budget == tag) & (seeds.env == env) & (seeds.regime == HYBRID_OF[regime])]
            pair = d.set_index("seed").c_enf.to_frame("hybrid").join(base.set_index("seed").c_enf.rename("base")).dropna()
            diff = pair.hybrid - pair.base
            row.update(diff_mean=diff.mean(), diff_ci_lo=diff.mean() - ci95(diff),
                       diff_ci_hi=diff.mean() + ci95(diff), d_z=diff.mean() / diff.std(ddof=1),
                       p=float(stats.ttest_rel(pair.hybrid, pair.base).pvalue))
        rows.append(row)
    df = pd.DataFrame(rows)
    tested = df.p.notna()
    df["p_holm"] = np.nan
    df.loc[tested, "p_holm"] = holm(df.loc[tested, "p"].tolist())
    df["significant"] = df.p_holm < ALPHA
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--budgets", default="b4,b2")
    args = ap.parse_args()
    for tag in args.budgets.split(","):
        # The two critic batches of a peer-channel regime are compared arm against arm, so they
        # must share their enforcement runs.
        check_shared_enforcement(tag)
    enf = enforcement_stats(tuple(args.budgets.split(",")))
    enf.to_csv(CONT_DIR / "enforcement_statistics.csv", index=False)
    for tag in args.budgets.split(","):
        df = cell_stats(tag)
        df.to_csv(CONT_DIR / f"internalisation_statistics_{BUDGET_NAMES[tag]}.csv", index=False)
        out = outcome_stats(tag)
        out.to_csv(CONT_DIR / f"outcomes_statistics_{BUDGET_NAMES[tag]}.csv", index=False)
        for metric in OUTCOMES:
            m = out[out.metric == metric]
            worse = m[m.significant & ((m.diff_mean > 0) == (metric == "locks"))]
            print(f"[{tag}] {metric}: {int(m.significant.sum())}/{int((m.regime != 'none').sum())} "
                  f"cells differ after Holm; SS worse in {[(r.env, r.regime) for r in worse.itertuples()]}")
        passed = int(df.significant.sum())
        print(f"[{tag}] {passed}/{int((df.regime != 'none').sum())} cells significant after Holm; "
              f"not established: {[(r.env, r.regime) for r in df[~df.established].itertuples()]}")
        print(f"[{tag}] Definition 6 (mean drop <= {TOLERANCE}) met with SS in "
              f"{[(r.env, r.regime) for r in df[df.ss_internalised].itertuples()]}; with PPO in "
              f"{[(r.env, r.regime) for r in df[df.ppo_internalised].itertuples()]}")


if __name__ == "__main__":
    main()
