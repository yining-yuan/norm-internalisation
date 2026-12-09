"""Compare the internalisation mechanisms: PPO, the self-sanction critic, ISR and EMIL-I-A.

Writes results/baselines/internalisation_comparison.{csv,txt} and alignment_tests.csv.

Usage:  python analysis/compare_mechanisms.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import internalisation_statistics as B  # noqa: E402
from utilities.file_names import environment_name, method_name, regime_name  # noqa: E402

RES = ROOT / "results" / "baselines"
TRAJ = RES / "trajectories"
CONT_DIR = B.CONT_DIR

ENVS = B.ENVS
# Head-to-head under ind (centralised individual sanctions, the setting of the ISR paper) and
# under peer (the setting of EMIL-I-A). regime -> mechanisms compared.
COMPARED = {"ind": ["control", "selfsanction", "isr"],
            "peer": ["control", "selfsanction", "isr", "emilia"]}
# Both predictors exist in two versions that differ in the step a peer sanction is credited to:
# the step before it is received, whose action it answers (the critic of the paper, the default
# of the ISR port), or the step on which it is received ("same step": sssame, isrsame).
# regime -> mechanisms compared; the ISR was run under peer sanctions only.
ALIGNED = {"peer": ["control", "selfsanction", "sssame", "isr", "isrsame"],
           "indp": ["control", "selfsanction", "sssame"],
           "grpp": ["control", "selfsanction", "sssame"]}
ALIGNMENT_TESTS = [("selfsanction", "sssame"), ("isr", "isrsame")]   # (previous step, same step)
ARMS = {"ppo_off": "control", "ss_on": "selfsanction", B.SAME_STEP_ARM: "sssame"}
TRAJECTORY_TAGS = ("isr", "isrsame", "emilia")
# PPO, self-sanction and ISR continue from the same enforcement checkpoint: the driver is seeded
# as the main pipeline and the ISR does not act during enforcement. EMIL-I-A changes the
# enforcement run, so it has its own.
SHARES_CHECKPOINT = ("isr", "isrsame")
K0, ENF_TAIL, TAIL = B.K0, B.ENF_TAIL, B.OUTCOME_TAIL
METRICS = ["before", "il", "il_min", "after", "task"]


def enforcement_compliance(env: str, regime: str) -> pd.Series:
    """Per seed: mean compliance over the last ENF_TAIL training episodes."""
    log = B.training_log(env, regime, usecols=["seed", "episode", "vr"])
    tail = log[log.episode > log.episode.max() - ENF_TAIL]
    return 1.0 - tail.groupby("seed")["vr"].mean()


def run_stats(log: pd.DataFrame) -> dict:
    """One run's sanction-free continuation (columns episode, vr, average_task_success_rate)."""
    log = log.sort_values("episode")
    # il: lowest block mean of compliance from episode K0 on; il_min: the lowest single episode;
    # after, task: compliance and task success rate over the last TAIL episodes.
    after = log[log.episode >= log.episode.min() + K0].vr.to_numpy()
    tail = log[log.episode > log.episode.max() - TAIL]
    return dict(il=B.internalisation_level(after), il_min=B.internalisation_level(after, block=1),
                after=float(1.0 - tail.vr.mean()), task=float(tail.average_task_success_rate.mean()))


def continuation_rows(cont: pd.DataFrame, env: str, regime: str, before: pd.Series) -> list[dict]:
    """PPO and both versions of the critic, from the continuation log of `env`."""
    cont = cont[cont.regime == regime]
    return [dict(env=env, regime=regime, method=ARMS[arm], seed=int(seed),
                 before=float(before.get(seed, np.nan)), **run_stats(d))
            for (arm, seed), d in cont.groupby(["arm", "seed"])]


def trajectory_rows(env: str, regime: str, tag: str, before: pd.Series) -> list[dict]:
    rows = []
    stem = f"{environment_name(env)}_{method_name(tag)}"
    for path in sorted((TRAJ / regime_name(regime)).glob(f"{stem}_seed*_trajectory.csv")):
        summary = pd.read_csv(path.with_name(path.name.replace("_trajectory.csv", ".csv"))).iloc[0]
        seed = int(summary.seed)
        own_c_enf = 1.0 - float(summary.VR_O)       # the driver's greedy evaluation
        rows.append(dict(
            env=env, regime=regime, method=tag, seed=seed,
            # C^enf: that of the shared checkpoint, or for EMIL-I-A the driver's own evaluation.
            before=float(before.get(seed, np.nan)) if tag in SHARES_CHECKPOINT else own_c_enf,
            before_driver=own_c_enf,
            intern_at_removal=float(summary.emilia_intern_at_removal),
            intern_final=float(summary.emilia_intern_final),
            isr_test_mse=float(summary.isr_test_mse), **run_stats(pd.read_csv(path))))
    return rows


def collect() -> pd.DataFrame:
    rows = []
    for env in ENVS:
        cont = B.continuation(env, usecols=["arm", "regime", "seed", "episode", "vr", "average_task_success_rate"])
        for regime in sorted(set(COMPARED) | set(ALIGNED)):
            before = enforcement_compliance(env, regime)
            rows += continuation_rows(cont, env, regime, before)
            for tag in TRAJECTORY_TAGS:
                rows += trajectory_rows(env, regime, tag, before)
    df = pd.DataFrame(rows)
    for column in ("before_driver", "intern_at_removal", "intern_final", "isr_test_mse"):
        if column not in df:
            df[column] = np.nan       # no trajectory results yet
    return df.sort_values(["env", "regime", "method", "seed"]).reset_index(drop=True)


def holm(pvalues: list[float]) -> list[float]:
    return B.holm(pvalues)


def ci95(values: pd.Series) -> float:
    n = len(values)
    return float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0


def paired_tests(df: pd.DataFrame, pairs: list[tuple[str, str]], regimes, metric: str = "il") -> pd.DataFrame:
    """Two-sided paired t-test of `a - b` on `metric` for every (a, b) in `pairs`, regime and
    environment that has both; Holm over all rows returned."""
    rows = []
    for a, b in pairs:
        for regime in regimes:
            for env in ENVS:
                wide = df[(df.env == env) & (df.regime == regime)].pivot(index="seed", columns="method", values=metric)
                if not {a, b} <= set(wide.columns):
                    continue
                pair = wide[[a, b]].dropna()
                if len(pair) < 3:
                    continue
                diff = pair[a] - pair[b]
                sd = diff.std(ddof=1)
                rows.append(dict(a=a, b=b, regime=regime, env=env, n=len(pair), mean_a=pair[a].mean(),
                                 mean_b=pair[b].mean(), diff=diff.mean(), ci_lo=diff.mean() - ci95(diff),
                                 ci_hi=diff.mean() + ci95(diff), d_z=diff.mean() / sd if sd > 0 else np.nan,
                                 p=float(stats.ttest_rel(pair[a], pair[b]).pvalue)))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out.p.tolist())
    return out


def main() -> None:
    df = collect()
    df.to_csv(RES / "internalisation_comparison.csv", index=False)
    # ISR against self-sanction on IL. EMIL-I-A is not tested: once the norm is internalised its
    # compliance is fixed by rule.
    tests = paired_tests(df, [("isr", "selfsanction")], COMPARED)
    # Previous step against same step for the same mechanism.
    alignment = paired_tests(df, ALIGNMENT_TESTS, list(ALIGNED))
    alignment_tsr = paired_tests(df, ALIGNMENT_TESTS, list(ALIGNED), metric="task")
    alignment.to_csv(RES / "alignment_tests.csv", index=False)

    summary = df.groupby(["env", "regime", "method"]).agg(
        n=("seed", "nunique"), **{m: (m, "mean") for m in METRICS},
        **{f"{m}_sd": (m, "std") for m in METRICS}).reset_index()
    out = ["INTERNALISATION COMPARISON  (mean +- s.d. over seeds)",
           f"IL = lowest {B.IL_BLOCK}-episode block mean from episode {K0}; il_min = lowest single episode; "
           f"after, task = last {TAIL} episodes",
           f"{'env':4s} {'regime':5s} {'method':13s} {'n':>2s}  "
           + "  ".join(f"{m:>12s}" for m in METRICS)]
    for r in summary.itertuples():
        out.append(f"{r.env:4s} {r.regime:5s} {r.method:13s} {r.n:2d}  " + "  ".join(
            f"{getattr(r, m):5.2f}+-{getattr(r, m + '_sd'):4.2f} " for m in METRICS))
    isr = df[df.method == "isr"]
    if len(isr):
        for regime, d in isr.groupby("regime"):
            gap = (d.before - d.before_driver).abs()
            out += ["", f"ISR under {regime}: C^enf from the training log vs the driver's greedy evaluation, "
                        f"mean |difference| = {gap.mean():.3f}; mean held-out ISR error by environment = "
                        + ", ".join(f"{d[d.env == env].isr_test_mse.mean():.4f}" for env in ENVS)]
    em = df[df.method == "emilia"]
    if len(em):
        out += ["", "EMIL-I-A share internalised (at withdrawal -> end), by environment:"]
        for env, d in em.groupby("env"):
            out.append(f"  {env}: {d.intern_at_removal.mean():.2f} -> {d.intern_final.mean():.2f}"
                       f"  (n={d.seed.nunique()})")

    def report(title: str, table: pd.DataFrame) -> None:
        if not len(table):
            return
        out.extend(["", title])
        for t in table.itertuples():
            out.append(f"  {t.a:12s} - {t.b:12s} {t.regime:5s}/{t.env}: n={t.n} {t.mean_a:.3f} vs {t.mean_b:.3f} "
                       f"diff={t.diff:+.3f} [{t.ci_lo:+.3f},{t.ci_hi:+.3f}] d_z={t.d_z:.2f} "
                       f"p={t.p:.4f} Holm p={t.p_holm:.4f}")

    report("ISR vs self-sanction on IL (paired by seed, two-sided t; Holm over the regime x env cells)", tests)
    report("Target alignment on IL: previous step vs same step for the same mechanism (Holm over all rows)",
           alignment)
    report("Target alignment on TSR (Holm over all rows)", alignment_tsr)
    text = "\n".join(out) + "\n"
    (RES / "internalisation_comparison.txt").write_text(text)
    print(text)

    print(f"wrote {RES}/internalisation_comparison.{{csv,txt}} and {RES}/alignment_tests.csv")


if __name__ == "__main__":
    main()
