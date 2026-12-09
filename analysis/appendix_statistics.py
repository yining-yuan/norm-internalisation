"""Appendix statistics of the paper, one CSV per analysis in results/appendix/.

Usage:  python analysis/appendix_statistics.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# Every log is read through internalisation_statistics, so SS is the critic of the paper everywhere.
import internalisation_statistics as B  # noqa: E402
from environment.metrics import gini  # noqa: E402
from utilities.file_names import environment_name  # noqa: E402

OUT_CSV = ROOT / "results" / "appendix"
ENVS = B.ENVS
ORDER = ("ind", "indp", "grp", "grpp", "peer", "none")
SANCTIONED = ORDER[:-1]
EPS = B.TOLERANCE    # tolerance of the internalisation definition
ENF_TAIL = B.ENF_TAIL
END_TAIL = 50        # episodes averaged at the end of a phase


def training(env: str, regime: str, tag: str = "b4", **kw) -> pd.DataFrame:
    return B.training_log(env, regime, tag, **kw)


def continuation(env: str, tag: str = "b4", **kw) -> pd.DataFrame:
    return B.continuation(env, tag, **kw)


# ---------------------------------------------------------------- definition 6

def per_seed(tag: str) -> pd.DataFrame:
    """Per (env, regime, seed): C^enf and IL of both arms."""
    c_enf = B.enforcement_compliance(tag).set_index(["env", "regime", "seed"]).c_enf
    frames = []
    for env in ENVS:
        cont = continuation(env, tag, usecols=["arm", "regime", "seed", "episode", "vr"])
        after = cont[cont.episode >= cont.episode.min() + B.K0]
        il = B.il_per_seed(after, ["regime", "seed", "arm"]).unstack("arm").reset_index()
        frames.append(il.assign(env=env))
    df = pd.concat(frames, ignore_index=True)
    df["c_enf"] = [c_enf[(r.env, r.regime, r.seed)] for r in df.itertuples()]
    df["drop_ppo"], df["drop_ss"] = df.c_enf - df.ppo_off, df.c_enf - df.ss_on
    return df.assign(budget=tag)


def definition6() -> None:
    """Drop C^enf - IL per cell, and the number of seeds whose own drop is within the tolerance."""
    seeds = pd.concat([per_seed(t) for t in B.BUDGETS], ignore_index=True)
    g = seeds.groupby(["budget", "env", "regime"])
    df = g.agg(n=("seed", "nunique"), drop_ppo=("drop_ppo", "mean"), drop_ss=("drop_ss", "mean"),
               within_ppo=("drop_ppo", lambda d: int((d <= EPS).sum())),
               within_ss=("drop_ss", lambda d: int((d <= EPS).sum()))).reset_index()
    # A cell where enforcement left compliance within 0.10 of `none` has no norm to retain.
    c_enf = seeds.groupby(["budget", "env", "regime"]).c_enf.mean()
    df["established"] = [c_enf[(r.budget, r.env, r.regime)] > c_enf[(r.budget, r.env, "none")] + B.ESTABLISHED_MARGIN
                         for r in df.itertuples()]
    df.to_csv(OUT_CSV / "definition6.csv", index=False)


# ---------------------------------------------------------------- frozen-policy control

def frozen_policy() -> None:
    """The end-of-enforcement policy acting in the sanction-free environment without being
    updated (run_continuation.py --arms frozen). Its compliance cannot decay, so the
    distance of a statistic from C^enf is the noise of that statistic."""
    c_enf = B.enforcement_compliance("b4").set_index(["env", "regime", "seed"]).c_enf
    rows = []
    for env in ENVS:
        log = pd.read_csv(B.CONT_DIR / f"{environment_name(env)}_continuation_controls.csv",
                          usecols=["arm", "regime", "seed", "episode", "vr", "ss_applied_sum",
                                   "csf", "psf", "policy_hash0", "policy_hash_end"])
        log = log[log.arm == "frozen"]
        if not ((log.policy_hash0 == log.policy_hash_end).all() and (log.ss_applied_sum == 0).all()
                and (log.csf == 0).all() and (log.psf == 0).all()):
            raise ValueError(f"{env}: a frozen job changed its policy, or a penalty or sanction was applied")
        after = log[log.episode >= log.episode.min() + B.K0]
        per_seed = pd.DataFrame({
            "mean": 1.0 - after.groupby(["regime", "seed"]).vr.mean(),
            "block": B.il_per_seed(after, ["regime", "seed"]),
            "episode": B.il_per_seed(after, ["regime", "seed"], block=1)}).reset_index()
        per_seed["c_enf"] = [c_enf[(env, r.regime, r.seed)] for r in per_seed.itertuples()]
        for regime, d in per_seed.groupby("regime"):
            rows.append(dict(env=env, regime=regime, n=d.seed.nunique(), c_enf=d.c_enf.mean(), mean=d["mean"].mean(),
                             block=d.block.mean(), episode=d.episode.mean(),
                             drop_mean=(d.c_enf - d["mean"]).mean(), drop_block=(d.c_enf - d.block).mean(),
                             drop_episode=(d.c_enf - d.episode).mean(),
                             within_block=int((d.c_enf - d.block <= EPS).sum()),
                             within_episode=int((d.c_enf - d.episode <= EPS).sum())))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV / "frozen.csv", index=False)


# ---------------------------------------------------------------- exposure

def _counts(series: pd.Series) -> np.ndarray:
    return np.array([sum(json.loads(v)) for v in series], dtype=float)


def exposure() -> None:
    """How often the norm is detached for an agent, and compliance per agent and pooled over agents."""
    rows = []
    for env in ENVS:
        cont = continuation(env, usecols=["arm", "regime", "seed", "episode", "vr", "antf",
                                          "total_violations", "total_antecedents"])
        cont = cont[cont.episode > cont.episode.max() - END_TAIL]
        for regime in ORDER:
            tr = training(env, regime, usecols=["seed", "episode", "vr", "antf", "agent_violations",
                                                "agent_antecedents"])
            tr = tr[tr.episode > tr.episode.max() - ENF_TAIL]
            tr = tr.assign(viol=_counts(tr.agent_violations), ant=_counts(tr.agent_antecedents))
            s = tr.groupby("seed").agg(steps=("antf", "mean"), cr=("vr", lambda v: 1 - v.mean()),
                                       viol=("viol", "sum"), ant=("ant", "sum"))
            # cr: the compliance rate of the main paper, in which an agent for which the norm is never
            # detached counts as compliant. pooled: 1 - violations / detached steps, summed over agents.
            row = dict(env=env, regime=regime, enf_steps=s.steps.mean(), enf_cr=s.cr.mean(),
                       enf_pooled=(1 - s.viol / s.ant.clip(lower=1)).mean())
            for arm, key in (("ppo_off", "ppo"), ("ss_on", "ss")):
                c = cont[(cont.regime == regime) & (cont.arm == arm)]
                s = c.groupby("seed").agg(steps=("antf", "mean"), cr=("vr", lambda v: 1 - v.mean()),
                                          viol=("total_violations", "sum"), ant=("total_antecedents", "sum"))
                row.update({f"{key}_steps": s.steps.mean(), f"{key}_cr": s.cr.mean(),
                            f"{key}_pooled": (1 - s.viol / s.ant.clip(lower=1)).mean()})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV / "exposure.csv", index=False)


# ---------------------------------------------------------------- hybrid vs centralised

def enforcement_stats() -> None:
    """A hybrid against the centralised regime it extends."""
    df = B.enforcement_stats()
    df.to_csv(OUT_CSV / "enforcement_statistics.csv", index=False)


# ---------------------------------------------------------------- ISR vs self-sanction

def isr_stats() -> None:
    """ISR against the self-sanction critic on IL: paired by seed, two-sided t, Holm over the six cells."""
    df = pd.read_csv(ROOT / "results" / "baselines" / "internalisation_comparison.csv")
    rows = []
    for regime in ("ind", "peer"):
        for env in ENVS:
            w = df[(df.env == env) & (df.regime == regime)].pivot(index="seed", columns="method", values="il")
            pair = w[["isr", "selfsanction"]].dropna()
            d = pair.isr - pair.selfsanction
            rows.append(dict(regime=regime, env=env, n=len(d), isr=pair.isr.mean(), isr_sd=pair.isr.std(ddof=1),
                             ss=pair.selfsanction.mean(), ss_sd=pair.selfsanction.std(ddof=1), diff=d.mean(),
                             lo=d.mean() - B.ci95(d), hi=d.mean() + B.ci95(d), d_z=d.mean() / d.std(ddof=1),
                             p=float(stats.ttest_rel(pair.isr, pair.selfsanction).pvalue)))
    t = pd.DataFrame(rows)
    t["p_holm"] = B.holm(t.p.tolist())
    t.to_csv(OUT_CSV / "internal_social_reward_statistics.csv", index=False)


# ---------------------------------------------------------------- plateau

def plateau(window: int = 20, band: float = 0.03) -> None:
    """Episode after which the `window`-episode moving mean of a training metric stays within
    `band` of its final value.
    """
    rows = []
    for env in ENVS:
        for regime in ORDER:
            tr = training(env, regime, usecols=["seed", "episode", "vr", "average_task_success_rate"])
            for metric, col in (("cr", "vr"), ("tsr", "average_task_success_rate")):
                mm = tr.groupby("episode")[col].mean().sort_index().rolling(window).mean()
                bad = mm[(mm - mm.iloc[-1]).abs() > band].dropna()
                rows.append(dict(env=env, regime=regime, metric=metric,
                                 settle=int(bad.index.max()) + 1 if len(bad) else window))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV / "plateau.csv", index=False)


# ---------------------------------------------------------------- peer sanctioning

def peer_sanctions() -> None:
    """Peer sanction frequency, use of the opportunities to sanction, and its Gini coefficient over agents."""
    rows = []
    for tag in B.BUDGETS:
        for env in ENVS:
            for regime in ("indp", "grpp", "peer"):
                # Without an authority the budget does not apply: Peer has one batch.
                if tag == "b2" and regime == "peer":
                    continue
                tr = training(env, regime, tag, usecols=["seed", "episode", "psf", "psr", "agent_sanction_actions"])
                tr = tr[tr.episode > tr.episode.max() - END_TAIL]
                per_agent = tr.groupby("seed")["agent_sanction_actions"].apply(
                    lambda s: np.sum([json.loads(v) for v in s], axis=0))
                g = per_agent.apply(gini)
                s = tr.groupby("seed").agg(psf=("psf", "mean"), psr=("psr", "mean"))
                rows.append(dict(budget=tag, env=env, regime=regime, psf=s.psf.mean(), psf_ci=B.ci95(s.psf),
                                 psr=s.psr.mean(), psr_ci=B.ci95(s.psr), gini=g.mean(), gini_ci=B.ci95(g)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV / "peer_sanctions.csv", index=False)


# ---------------------------------------------------------------- critic predictions

def critic() -> None:
    """What the critic predicts on detached steps where the agent cleaned and on violating steps: the
    critic of the paper and, for the regimes with a peer channel, its same-step ablation.
    """
    columns = ["ss_hat_ant_comply_mean", "ss_hat_viol_mean"]
    rows = []
    for env in ENVS:
        for regime in SANCTIONED:
            for same_step in (False, True) if regime in B.PAPER_CRITIC["b4"] else (False,):
                tr = B.training_log(env, regime, same_step=same_step, usecols=["seed", "episode", *columns])
                tr = tr[tr.episode > tr.episode.max() - END_TAIL]
                s = tr.groupby("seed")[columns].mean()
                c, v = s.ss_hat_ant_comply_mean.dropna(), s.ss_hat_viol_mean.dropna()
                rows.append(dict(env=env, regime=regime, same_step=same_step, comply=c.mean(), comply_ci=B.ci95(c),
                                 violate=v.mean(), violate_ci=B.ci95(v)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV / "critic.csv", index=False)


def main() -> None:
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    for build in (definition6, frozen_policy, exposure, enforcement_stats, isr_stats, plateau,
                  peer_sanctions, critic):
        build()
    print(f"wrote {OUT_CSV.relative_to(ROOT)}/*.csv")


if __name__ == "__main__":
    main()
