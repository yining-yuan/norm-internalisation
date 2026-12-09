"""Figures of the paper, from the enforcement logs and the two-arm continuation logs.

Draws coverage_compliance_overlay (main paper) and task_success_rate_budget_4,
room_locks_budget_4 and critic_budget_4 (appendix) into results/figures/.

Usage:  python analysis/plot_internalisation_figures.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import internalisation_statistics as B

ROOT = Path(__file__).resolve().parent.parent
CONT_DIR = ROOT / "results" / "continuation"
OUT_DIR = ROOT / "results" / "figures"

ENVS = ("per", "sim", "seq")
ENV_TITLE = {"per": "Per", "sim": "Sim", "seq": "Seq"}
REGIMES = ("ind", "indp", "grp", "grpp", "peer", "none")
SANCTIONED = ("ind", "indp", "grp", "grpp", "peer")
LABEL = {"ind": "Ind", "indp": "I&P", "grp": "Group", "grpp": "G&P", "peer": "Peer", "none": "none"}
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#6f6f6f"
# Hue is who sanctions: blue = individual, orange = group, green = peers only, grey = nobody.
# A hybrid keeps the hue of its authority.
COLOR = {"ind": BLUE, "indp": BLUE, "grp": ORANGE, "grpp": ORANGE, "peer": GREEN, "none": GREY}
DOTTED = (0, (1, 1.3))
# Single-channel regimes are dotted; hybrids (and the no-sanction baseline) are solid.
LINESTYLE = {"ind": DOTTED, "indp": "-", "grp": DOTTED, "grpp": "-", "peer": DOTTED, "none": "-"}
LINEWIDTH = {"ind": 1.4, "indp": 1.1, "grp": 1.4, "grpp": 1.1, "peer": 1.4, "none": 1.1}
MARKER = {"ind": "o", "indp": "^", "grp": "s", "grpp": "D", "peer": "v", "none": "X"}
ARMS = (("ppo_off", "Without critic (PPO)"), ("ss_on", "With critic (SS)"))
BUDGETS = B.BUDGETS

REMOVAL = 500      # first sanction-free episode
SMOOTH = 15        # episodes in the rolling mean of each curve
WIDTH = 7.0        # AAAI text width in inches: drawn at the width it is printed, so the type is not rescaled
INK, MUTED, GRID = "#1a1a1a", "#555555", "#e3e3e3"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK, "text.color": INK, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 42,
    "legend.frameon": False, "savefig.dpi": 300,
})

# metric key -> (log column or callable, y label, fixed y range or None, share y across envs)
METRICS = {
    "compliance": (lambda d: 1.0 - d["vr"], "Compliance", (-0.03, 1.03), True),
    "locks": ("total_room_locks", "Room locks per episode", None, False),
    "tsr": ("average_task_success_rate", "Task success rate", None, True),
    "antecedent": ("antf", "Antecedent steps per agent", None, False),
}
LOG_COLUMNS = ["vr", "total_room_locks", "average_task_success_rate", "antf"]
CRITIC_COLUMNS = ["ss_hat_ant_comply_mean", "ss_hat_ant_noncomply_mean"]


# ---------------------------------------------------------------- data

def load(tag: str) -> dict:
    """{env: {regime: {"train": df, "cont": df}}} with per-seed, per-episode rows. SS is the
    critic of the paper (see internalisation_statistics.PAPER_CRITIC)."""
    data = {}
    for env in ENVS:
        cont = B.continuation(env, tag, usecols=["arm", "regime", "seed", "episode", *LOG_COLUMNS])
        data[env] = {}
        for regime in REGIMES:
            train = B.training_log(env, regime, tag)
            keep = ["seed", "episode", *LOG_COLUMNS, *[c for c in CRITIC_COLUMNS if c in train]]
            data[env][regime] = {"train": train[keep], "cont": cont[cont.regime == regime]}
    return data


def _value(df: pd.DataFrame, source) -> pd.Series:
    return source(df) if callable(source) else df[source]


def _smooth(matrix: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """matrix: episodes x seeds. Rolling mean per seed, then mean and s.d. over seeds."""
    # Curves are the across-seed mean of the rolling mean; bands are +-1 s.d. over seeds.
    rolled = matrix.rolling(SMOOTH, min_periods=1, center=True).mean()
    return rolled.index.to_numpy(), rolled.mean(axis=1).to_numpy(), rolled.std(axis=1, ddof=1).to_numpy()


def curve(cell: dict, arm: str, source):
    """Episodes 0-999 for one arm: enforcement, then the sanction-free continuation.
    The two stages are smoothed separately so the removal is not blurred."""
    parts = []
    for df in (cell["train"], cell["cont"][cell["cont"].arm == arm]):
        wide = df.assign(value=_value(df, source)).pivot(index="episode", columns="seed", values="value")
        parts.append(_smooth(wide))
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))


# ---------------------------------------------------------------- shared drawing

def regime_handles(regimes=REGIMES):
    return [Line2D([], [], color=COLOR[r], ls=LINESTYLE[r], lw=LINEWIDTH[r] + 0.2, label=LABEL[r])
            for r in regimes]


# Parts of a figure's key -> the words of its file name.
FIGURE_WORDS = {**B.BUDGET_NAMES, "per": "personal", "sim": "simultaneous", "seq": "sequential",
                "tsr": "task_success_rate", "locks": "room_locks", "il": "internalisation_level"}


def figure_name(key: str) -> str:
    return "_".join(FIGURE_WORDS.get(part, part) for part in key.split("_"))


def save(fig, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # PDF for the paper, PNG as a preview.
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{figure_name(name)}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def draw_curves(ax, cells: dict, arm: str, source) -> None:
    ax.axvspan(REMOVAL, 2 * REMOVAL, color="#000000", alpha=0.045, lw=0)
    ax.axvline(REMOVAL, color=MUTED, lw=0.6, ls=(0, (1, 1.5)))
    for regime in REGIMES:
        episodes, mean, sd = curve(cells[regime], arm, source)
        ax.fill_between(episodes, mean - sd, mean + sd, color=COLOR[regime], alpha=0.10, lw=0)
        ax.plot(episodes, mean, color=COLOR[regime], ls=LINESTYLE[regime], lw=LINEWIDTH[regime],
                zorder=3)
    ax.set_xlim(0, 2 * REMOVAL)
    ax.set_xticks([0, 250, 500, 750, 1000])


def curve_legend(fig, y: float) -> None:
    handles = regime_handles() + [Patch(facecolor="#000000", alpha=0.10, lw=0, label="sanctions removed")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=len(handles),
               handlelength=2.4, columnspacing=1.5, handletextpad=0.5)


def _ylims(data: dict, key: str) -> dict:
    """Per-environment y range; one common range when the metric is shared."""
    source, _, fixed, shared = METRICS[key]
    if fixed:
        return {env: fixed for env in ENVS}
    lims = {}
    for env in ENVS:
        lo, hi = np.inf, -np.inf
        for regime in REGIMES:
            for arm, _ in ARMS:
                _, mean, sd = curve(data[env][regime], arm, source)
                lo, hi = min(lo, np.nanmin(mean - sd)), max(hi, np.nanmax(mean + sd))
        lims[env] = (lo, hi)
    if shared:
        lo, hi = min(v[0] for v in lims.values()), max(v[1] for v in lims.values())
        lims = {env: (lo, hi) for env in ENVS}
    out = {}
    for env, (lo, hi) in lims.items():
        pad = 0.04 * (hi - lo)
        out[env] = (max(0.0, lo - pad) if key != "tsr" else lo - pad, hi + pad)
    return out


# ---------------------------------------------------------------- task success rate and room locks (appendix)

def fig_grid(data: dict, tag: str, key: str) -> None:
    """Rows: without / with the critic. Columns: environments."""
    source, ylabel, _, shared = METRICS[key]
    ylims = _ylims(data, key)
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.55), sharex=True, sharey=shared)
    for row, (arm, arm_label) in enumerate(ARMS):
        for col, env in enumerate(ENVS):
            ax = axes[row, col]
            draw_curves(ax, data[env], arm, source)
            ax.set_ylim(*ylims[env])
            if row == 0:
                ax.set_title(ENV_TITLE[env], pad=3, fontweight="bold")
            if row == 1:
                ax.set_xlabel("Episode", labelpad=1)
            if col == 0:
                ax.set_ylabel(f"{arm_label}\n{ylabel}", labelpad=3)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.10, top=0.875, wspace=0.10 if shared else 0.19,
                        hspace=0.13)
    curve_legend(fig, 0.925)
    save(fig, f"{key}_{tag}")


# ---------------------------------------------------------------- what the critic predicts (appendix)

def fig_critic(data: dict, tag: str) -> None:
    """Predicted self-sanction on steps where the antecedent holds, split by the action taken."""
    series = (("ss_hat_ant_noncomply_mean", "antecedent holds, agent did not clean", ORANGE, "-"),
              ("ss_hat_ant_comply_mean", "antecedent holds, agent cleaned", BLUE, (0, (4, 1.6))))
    fig, axes = plt.subplots(3, 5, figsize=(WIDTH, 3.75), sharex=True, sharey=True)
    for row, env in enumerate(ENVS):
        for col, regime in enumerate(SANCTIONED):
            ax = axes[row, col]
            train = data[env][regime]["train"]
            for column, _, color, ls in series:
                wide = train.pivot(index="episode", columns="seed", values=column)
                episodes, mean, sd = _smooth(wide)
                ax.fill_between(episodes, mean - sd, mean + sd, color=color, alpha=0.13, lw=0)
                ax.plot(episodes, mean, color=color, ls=ls, lw=1.1)
            ax.set_xlim(0, REMOVAL)
            ax.set_xticks([0, 200, 400])
            if row == 0:
                ax.set_title(LABEL[regime], pad=3, fontweight="bold")
            if row == 2:
                ax.set_xlabel("Enforcement episode", labelpad=1)
            if col == 0:
                ax.set_ylabel(f"{ENV_TITLE[env]}\n" + r"Predicted sanction $\hat{s}$", labelpad=3)
    for ax in axes.flat:
        ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
    handles = [Line2D([], [], color=color, ls=ls, lw=1.3, label=label) for _, label, color, ls in series]
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.10, top=0.885, wspace=0.09, hspace=0.14)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.935), ncol=2,
               handlelength=2.6, columnspacing=2.0)
    save(fig, f"critic_{tag}")


# ---------------------------------------------------------------- compliance at both coverages (main paper)


def fig_coverage_overlay(data: dict, key: str = "compliance") -> None:
    """Enforcement and withdrawal, one panel per (environment, regime with an authority).
    Line style is the coverage (solid B=1, dashed B=0.5). After sanctions are removed the
    continuation with the critic keeps the regime's hue and the PPO continuation is grey.
    The gap between the two coverages is shaded for each curve. The number in each panel is
    the change in the mean over the last 10 enforcement episodes, B=0.5 - B=1.
    data: {tag: load(tag)} for both budgets."""
    source, ylabel, fixed, _ = METRICS[key]
    regimes = ("ind", "indp", "grp", "grpp")
    styles = {"b4": "-", "b2": (0, (3.2, 1.4))}
    fig, axes = plt.subplots(3, len(regimes), figsize=(WIDTH, 3.9), sharex=True, sharey=True)
    for row, env in enumerate(ENVS):
        for col, regime in enumerate(regimes):
            ax, hue = axes[row, col], COLOR[regime]
            ax.axvspan(REMOVAL, 2 * REMOVAL, color="#000000", alpha=0.045, lw=0)
            ax.axvline(REMOVAL, color=MUTED, lw=0.6, ls=(0, (1, 1.5)))
            # segment -> (arm to read, episode mask, colour); enforcement is the same in both arms
            segments = (("enf", "ss_on", lambda e: e < REMOVAL, hue),
                        ("ppo", "ppo_off", lambda e: e >= REMOVAL, GREY),
                        ("ss", "ss_on", lambda e: e >= REMOVAL, hue))
            tails = {}
            for name, arm, mask, color in segments:
                means = {}
                for tag in BUDGETS:
                    cell = data[tag][env][regime]
                    episodes, mean, sd = curve(cell, arm, source)
                    keep = mask(episodes)
                    x, means[tag], sd = episodes[keep], mean[keep], sd[keep]
                    ax.fill_between(x, means[tag] - sd, means[tag] + sd, color=color, alpha=0.07, lw=0)
                    ax.plot(x, means[tag], color=color, ls=styles[tag], lw=1.2, zorder=4 if name != "ppo" else 3)
                    if name == "enf":
                        train = cell["train"]
                        last = train[train.episode > train.episode.max() - 10]
                        tails[tag] = _value(last, source).groupby(last.seed).mean().mean()
                ax.fill_between(x, means["b4"], means["b2"], color=color, alpha=0.28, lw=0, zorder=2)
            ax.text(REMOVAL - 15, 0.0, f"$\\Delta={tails['b2'] - tails['b4']:+.2f}$", ha="right", va="bottom",
                    fontsize=7)
            ax.set_xlim(0, 2 * REMOVAL)
            ax.set_xticks([0, 500, 1000])
            for label, align in zip(ax.get_xticklabels(), ("left", "center", "right")):
                label.set_horizontalalignment(align)   # keep 1000 and the next panel's 0 apart
            if fixed:
                ax.set_ylim(*fixed)
            if row == 0:
                ax.set_title(LABEL[regime], pad=3, fontweight="bold")
            if row == 2:
                ax.set_xlabel("Episode", labelpad=1)
            if col == 0:
                ax.set_ylabel(f"{ENV_TITLE[env]}\n{ylabel}", labelpad=3)
    line = lambda color, ls="-": Line2D([], [], color=color, ls=ls, lw=1.3)
    handles = [(line(INK, styles["b4"]), "$B=1$"), (line(INK, styles["b2"]), "$B=0.5$"),
               ((line(BLUE), line(ORANGE)), "enforcement, then with critic (SS)"),
               (line(GREY), "without critic (PPO)"),
               (Patch(facecolor="#000000", alpha=0.10, lw=0), "sanctions removed")]
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.095, top=0.885, wspace=0.08, hspace=0.14)
    fig.legend([h for h, _ in handles], [l for _, l in handles], loc="lower center",
               bbox_to_anchor=(0.5, 0.935), ncol=len(handles), handlelength=2.6, columnspacing=1.3,
               handletextpad=0.5, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    save(fig, f"coverage_{key}_overlay")


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    data = {tag: load(tag) for tag in BUDGETS}
    fig_coverage_overlay(data)            # main paper: compliance at both coverages, PPO and SS
    fig_grid(data["b4"], "b4", "tsr")     # appendix: task success rate
    fig_grid(data["b4"], "b4", "locks")   # appendix: room locks
    fig_critic(data["b4"], "b4")          # appendix: what the critic predicts
    print(f"figures written to {OUT_DIR}")


if __name__ == "__main__":
    main()
