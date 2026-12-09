"""
Figures for the bonus robustness experiment (run after robustness.py).

  figures/fig13_robustness.png       return and success per method and condition
  figures/fig14_robustness_change.png change from the original game (heatmaps)
  figures/fig15_failure_cases.png    three concrete failure cases

Usage:  python make_robustness_figures.py
"""

import csv
import json
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import make_figures  # noqa: E402,F401  (applies the shared matplotlib style)
from gridrl import config as C  # noqa: E402
from gridrl.agents.value_iteration import value_iteration  # noqa: E402
from gridrl.draw import INK, INK_2, METHOD_COLORS, SURFACE, deterministic_path, draw_map, draw_path  # noqa: E402
from gridrl.env import GridWorld  # noqa: E402
from robustness import ALL_METHODS, METHODS, load_frozen_policies, make_env, start_coverage  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
RES, FIG = "results", "figures"
COND_LABEL = {"original": "Original", "random_start": "(i) Random start",
              "slippery": "(ii) Slip 0.3", "no_coin_reward": "(iii) Coin reward 0"}


def read_summary():
    with open(os.path.join(RES, "robustness_summary.csv")) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("wrote", name)


def fig_robustness(summary):
    conds = list(C.ROBUSTNESS_VARIANTS)
    names = list(METHODS.values())
    oracle = {r["condition"]: r for r in csv.DictReader(open(os.path.join(RES, "robustness_oracle.csv")))}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.3))
    w = 0.16
    for ax, key, scale, ylabel, title in [
            (axes[0], "return", 1, "Avg. return per episode", "(a) Mean return (95% CI)"),
            (axes[1], "success", 100, "Goal reached (%)", "(b) Success rate (95% CI)")]:
        for k, name in enumerate(names):
            rs = [next(s for s in summary if s["method"] == name and s["condition"] == c) for c in conds]
            vals = np.array([float(r[f"mean_{key}"]) for r in rs]) * scale
            cis = np.array([float(r[f"ci_{key}"]) for r in rs]) * scale
            xs = np.arange(len(conds)) + (k - 2) * w
            ax.bar(xs, vals, width=w, color=METHOD_COLORS[name], edgecolor=SURFACE, lw=1.5, label=name)
            ax.errorbar(xs, vals, yerr=cis, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
        for i, c in enumerate(conds):            # oracle: VI re-planned on the variant (reference only)
            o = float(oracle[c][f"mean_{key}"]) * scale
            oci = float(oracle[c][f"ci_{key}"]) * scale
            ax.fill_between([i - 2.6 * w, i + 2.6 * w], o - oci, o + oci, color=INK_2, alpha=0.18, lw=0)
            ax.plot([i - 2.6 * w, i + 2.6 * w], [o, o], color=INK, lw=1.2, ls="--")
        ax.axhline(0, color=INK_2, lw=0.8)
        ax.set_xticks(np.arange(len(conds)))
        ax.set_xticklabels([COND_LABEL[c] for c in conds], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[1].set_ylim(0, 105)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=INK, ls="--", lw=1.2))
    labels.append("Oracle: VI re-planned on the variant (reference only; band = 95% CI)")
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Frozen agents on the original game and three held-out variants "
                 f"({C.ROBUSTNESS_EPISODES} episodes x 20 training seeds per condition)", fontweight="bold", y=1.02)
    save(fig, "fig13_robustness.png")


def fig_robustness_change(summary):
    variants = [c for c in C.ROBUSTNESS_VARIANTS if c != "original"]
    names = list(ALL_METHODS.values())
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"wspace": 0.65})
    for ax, key, scale, unit, lim, title in [
            (axes[0], "success", 100, " pp", 70, "(a) Change in success rate (percentage points)"),
            (axes[1], "return", 1, "", 30, "(b) Change in mean return")]:
        M = np.array([[float(next(s for s in summary if s["method"] == n and s["condition"] == v)[f"delta_{key}"]) * scale
                       for v in variants] for n in names])
        CI = np.array([[float(next(s for s in summary if s["method"] == n and s["condition"] == v)[f"delta_ci_{key}"]) * scale
                        for v in variants] for n in names])
        ax.grid(False)
        im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(len(names)):
            for j in range(len(variants)):
                ax.text(j, i, f"{M[i, j]:+.1f}{unit}\n± {CI[i, j]:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(M[i, j]) > 0.6 * lim else INK)
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels([COND_LABEL[v] for v in variants], fontsize=8.5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.85)
    save(fig, "fig14_robustness_change.png")


def fig_failure_cases():
    policies = load_frozen_policies()
    env_rs = make_env("random_start")
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), gridspec_kw={"wspace": 0.28})

    # (a)+(b): from which start cells does the frozen policy still reach the goal (noise-free)?
    for ax, m, title in [(axes[0], "vi", "(a) Value Iteration"), (axes[1], "qlearning", "(b) Q-learning")]:
        ax.grid(False)
        grid = np.full((env_rs.height, env_rs.width), np.nan)
        ok = {cell: 0 for cell in env_rs.start_cells}
        for _, pi in policies[m]:
            _, fails = start_coverage(env_rs, pi)
            failed = {tuple(f["start"]) for f in fails}
            for cell in env_rs.start_cells:
                ok[cell] += cell not in failed
        for (r, c), n in ok.items():
            grid[r, c] = n / len(policies[m])
        draw_map(ax, env_rs, values=grid, cmap="Blues", vmin=0, vmax=1)
        for (r, c), n in ok.items():
            v = n / len(policies[m])
            ax.text(c, r + 0.3, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 0.55 else INK)
        ax.set_title(f"{title}: % of seeds reaching the\ngoal from each start cell (random start)", fontsize=9)

    # (c): where Q-learning falls into traps under 30% slip
    ax = axes[2]
    ax.grid(False)
    fails = json.load(open(os.path.join(RES, "robustness_failures.json")))["trap_falls"]["Q-learning / slippery"]
    env = make_env("slippery")
    draw_map(ax, env)
    pi = policies["qlearning"][0][1]
    draw_path(ax, deterministic_path(GridWorld, pi.argmax(1)), color=METHOD_COLORS["Q-learning"])
    for f in fails:
        r, c = f["from_cell"]
        ax.add_patch(plt.Circle((c, r), 0.42, fill=False, ec=INK, lw=2, zorder=8))
        ax.text(c, r - 0.62, f"{f['falls']} falls", ha="center", fontsize=7.5, color=INK, zorder=9,
                bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none"))
    ax.set_title("(c) Slip 0.3: Q-learning route (line) and the\ncells most trap falls start from (circled)", fontsize=9)

    # (d): with worthless coins the frozen policy still detours; the oracle does not
    ax = axes[3]
    ax.grid(False)
    env = make_env("no_coin_reward")
    draw_map(ax, env)
    frozen = policies["vi"][0][1].argmax(1)
    oracle = value_iteration(env, C.GAMMA, track_policy_value=False, **C.VALUE_ITERATION)["policy"].argmax(1)
    draw_path(ax, deterministic_path(GridWorld, frozen), color=METHOD_COLORS["Value Iteration"])
    op = deterministic_path(GridWorld, oracle, rewards=env.rewards)
    ax.plot([p[1] + 0.12 for p in op], [p[0] + 0.12 for p in op], color=INK, lw=2, ls="--", zorder=6)
    ax.set_title(f"(d) Coin reward 0 (no slips): frozen route {len(deterministic_path(GridWorld, frozen)) - 1} "
                 f"steps (blue)\nvs re-planned oracle {len(op) - 1} steps (dashed)", fontsize=9)
    fig.suptitle("Failure cases of frozen policies on the held-out variants", fontweight="bold", y=0.96)
    save(fig, "fig15_failure_cases.png")


if __name__ == "__main__":
    summary = read_summary()
    fig_robustness(summary)
    fig_robustness_change(summary)
    fig_failure_cases()
