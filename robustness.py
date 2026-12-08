"""
Bonus challenge: robustness of FROZEN agents under unseen environment changes.

Procedure (matches the bonus specification)
-------------------------------------------
a. Train on the original game: the policies come from run_experiments.py,
   which trained every method on the original game only (20 seeds each for
   Q-learning, SARSA, Actor-Critic and REINFORCE; Value Iteration is
   deterministic, so all its seeds give the same single policy).
b. Three held-out variants, one factor changed at a time
   (config.ROBUSTNESS_VARIANTS):
     random_start     -- (i)   episodes start on any floor cell, not just S
     slippery         -- (ii)  slip probability 0.3 instead of 0.1
     no_coin_reward   -- (iii) coins pay 0 instead of +3
   Observations and actions are unchanged. The variants were never used for
   training, tuning or re-planning.
c. Freeze and test: each saved final greedy policy is evaluated AS IS on the
   original game and on every variant, ROBUSTNESS_EPISODES (200) episodes per
   training seed per condition, same 100-step limit, success = reaching the goal.
d. Analyse: mean return and success with 95% CIs, change from the original
   game (paired over training seeds), ranking per condition.
e. Failure cases are extracted automatically (see FAILURES below).

Reference only (not an agent): an "oracle" Value Iteration re-planned on each
variant, to show the best achievable performance there.

Outputs (results/):
  robustness_runs.csv       one row per method x seed x condition
  robustness_summary.csv    per method x condition: mean, 95% CI, change vs original
  robustness_episodes.npz   every episode's return and success (the raw data)
  robustness_failures.json  concrete failure cases
Usage:  python robustness.py
"""

import csv
import json
import os
from collections import Counter

import numpy as np

from gridrl import config as C
from gridrl.agents.value_iteration import value_iteration
from gridrl.env import GridWorld
from gridrl.evaluation import exact_policy_value, run_episode
from gridrl.stats import ci95, welch

RES = "results"
METHODS = {"vi": "Value Iteration", "qlearning": "Q-learning", "sarsa": "SARSA",
           "actor_critic": "Actor-Critic", "reinforce": "REINFORCE"}
CONDITIONS = list(C.ROBUSTNESS_VARIANTS)
METRICS = ("return", "success", "trap", "truncated", "coins", "length")


def make_env(condition):
    return GridWorld(**C.ROBUSTNESS_VARIANTS[condition])


def load_frozen_policies():
    """Final greedy policies saved after training on the ORIGINAL game: {method: [(seed, pi)]}."""
    policies = {"vi": [(0, np.load(os.path.join(RES, "vi.npz"))["policy"])]}
    for m in METHODS:
        if m != "vi":
            policies[m] = [(s, np.load(os.path.join(RES, "runs", f"{m}_seed{s}.npz"))["policy"])
                           for s in C.TRAIN_SEEDS]
    return policies


def play(env, pi):
    """Play the evaluation episodes with a frozen policy; also record where trap falls start."""
    data = {k: [] for k in METRICS}
    trap_from = []
    for i in range(C.ROBUSTNESS_EPISODES):
        ep = run_episode(env, pi, C.ROBUSTNESS_SEED_OFFSET + i, record=True)
        for k in METRICS:
            data[k].append(float(ep[k]))
        if ep["trap"]:
            trap_from.append(env.decode(ep["trajectory"][-2])[:2])   # cell the agent slipped from
    return {k: np.array(v) for k, v in data.items()}, trap_from


def exact_value(env, pi):
    """Exact expected discounted return, averaged over the variant's start cells."""
    V = exact_policy_value(env, pi, C.GAMMA)
    return float(np.mean([V[env.encode(r, c, 0)] for r, c in env.start_cells]))


def start_coverage(env, pi):
    """Noise-free check of every start cell: does the frozen policy reach the goal from it?"""
    det = GridWorld(slip_prob=0.0, rewards=env.rewards)
    failures = []
    for cell in env.start_cells:
        det.reset()
        det.state = det.encode(*cell, 0)
        info = {"event": None}
        for _ in range(C.MAX_STEPS):
            _, _, term, trunc, info = det.step(int(pi[det.state].argmax()))
            if term or trunc:
                break
        if info["event"] != "goal":
            failures.append({"start": list(cell), "outcome": "trap" if info["event"] == "trap" else "loops until time limit"})
    return 1 - len(failures) / len(env.start_cells), failures


def main():
    policies = load_frozen_policies()
    rows, episodes, trap_cells, coverage_fail = [], {}, {}, {}

    # ---------------- evaluate every frozen policy in every condition ----------------
    for cond in CONDITIONS:
        env = make_env(cond)
        for m, lst in policies.items():
            trap_cells[(m, cond)] = Counter()
            for seed, pi in lst:
                data, trap_from = play(env, pi)
                trap_cells[(m, cond)].update(trap_from)
                row = {"method": METHODS[m], "seed": seed, "condition": cond,
                       **{f"mean_{k}": float(v.mean()) for k, v in data.items()},
                       "exact_value": exact_value(env, pi)}
                if cond == "random_start":
                    row["start_coverage"], fails = start_coverage(env, pi)
                    coverage_fail[(m, seed)] = fails
                rows.append(row)
                episodes[f"{m}_seed{seed}_{cond}_return"] = data["return"]
                episodes[f"{m}_seed{seed}_{cond}_success"] = data["success"]
            print(f"{cond:16s} {METHODS[m]:16s} return "
                  f"{np.mean([r['mean_return'] for r in rows if r['method'] == METHODS[m] and r['condition'] == cond]):6.2f}")

    # ---------------- reference ceiling: Value Iteration re-planned on each variant ----------------
    oracle = {}
    for cond in CONDITIONS:
        env = make_env(cond)
        pi = value_iteration(env, C.GAMMA, track_policy_value=False, **C.VALUE_ITERATION)["policy"]
        data, _ = play(env, pi)
        oracle[cond] = {"condition": cond, **{f"mean_{k}": float(v.mean()) for k, v in data.items()},
                        "exact_value": exact_value(env, pi)}

    # ---------------- summary: mean, 95% CI, change vs the original game ----------------
    summary = []
    for m, name in METHODS.items():
        base = {r["seed"]: r for r in rows if r["method"] == name and r["condition"] == "original"}
        for cond in CONDITIONS:
            rs = [r for r in rows if r["method"] == name and r["condition"] == cond]
            s = {"method": name, "condition": cond, "runs": len(rs)}
            if len(rs) > 1:      # learning methods: unit = training run, paired change over seeds
                s["ci_basis"] = f"{len(rs)} training runs"
                for k in ("return", "success", "trap", "coins", "length"):
                    s[f"mean_{k}"], s[f"ci_{k}"] = ci95([r[f"mean_{k}"] for r in rs])
                    s[f"sd_{k}"] = float(np.std([r[f"mean_{k}"] for r in rs], ddof=1))
                    d = [r[f"mean_{k}"] - base[r["seed"]][f"mean_{k}"] for r in rs]
                    s[f"delta_{k}"], s[f"delta_ci_{k}"] = ci95(d)
            else:                # Value Iteration: one deterministic policy, CI over episodes
                s["ci_basis"] = f"{C.ROBUSTNESS_EPISODES} episodes (deterministic method)"
                for k in ("return", "success", "trap", "coins", "length"):
                    ep = episodes[f"{m}_seed0_{cond}_{k}"] if k in ("return", "success") else None
                    s[f"mean_{k}"] = rs[0][f"mean_{k}"]
                    s[f"ci_{k}"] = ci95(ep)[1] if ep is not None else 0.0
                    s[f"sd_{k}"] = float(np.std(ep, ddof=1)) if ep is not None else 0.0
                    if ep is not None:
                        w = welch(ep, episodes[f"{m}_seed0_original_{k}"])
                        s[f"delta_{k}"], s[f"delta_ci_{k}"] = w["diff"], (w["ci_high"] - w["ci_low"]) / 2
                    else:
                        s[f"delta_{k}"] = rs[0][f"mean_{k}"] - base[0][f"mean_{k}"]
                        s[f"delta_ci_{k}"] = 0.0
            s["exact_value"] = float(np.mean([r["exact_value"] for r in rs]))
            s["oracle_return"] = oracle[cond]["mean_return"]
            s["oracle_exact_value"] = oracle[cond]["exact_value"]
            s["regret_exact"] = s["oracle_exact_value"] - s["exact_value"]
            if cond == "random_start":
                s["start_coverage"] = float(np.mean([r["start_coverage"] for r in rs]))
            summary.append(s)

    # ---------------- rankings per condition ----------------
    rankings = {cond: [s["method"] for s in sorted((s for s in summary if s["condition"] == cond),
                                                    key=lambda s: -s["mean_return"])] for cond in CONDITIONS}

    # ---------------- concrete failure cases ----------------
    failures = {"rankings_by_mean_return": rankings, "trap_falls": {}, "random_start_coverage": {},
                "no_coin_reward_detours": {}}
    for (m, cond), cnt in trap_cells.items():
        if cnt:
            failures["trap_falls"][f"{METHODS[m]} / {cond}"] = [
                {"from_cell": list(cell), "falls": n} for cell, n in cnt.most_common(3)]
    for m in METHODS:
        runs = [(seed, coverage_fail[(m, seed)]) for seed, _ in policies[m]]
        worst_seed, worst = max(runs, key=lambda x: len(x[1]))
        failures["random_start_coverage"][METHODS[m]] = {
            "mean_failing_start_cells": float(np.mean([len(f) for _, f in runs])),
            "worst_seed": int(worst_seed), "worst_seed_failures": worst}
    for m in METHODS:
        s = next(s for s in summary if s["method"] == METHODS[m] and s["condition"] == "no_coin_reward")
        failures["no_coin_reward_detours"][METHODS[m]] = {
            "coins_collected": s["mean_coins"], "oracle_coins": oracle["no_coin_reward"]["mean_coins"],
            "episode_length": s["mean_length"], "oracle_episode_length": oracle["no_coin_reward"]["mean_length"],
            "exact_regret": s["regret_exact"]}

    # ---------------- write everything ----------------
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(RES, "robustness_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    fields = list(dict.fromkeys(k for s in summary for k in s))
    with open(os.path.join(RES, "robustness_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(RES, "robustness_oracle.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(oracle["original"].keys()))
        w.writeheader()
        w.writerows(oracle.values())
    np.savez_compressed(os.path.join(RES, "robustness_episodes.npz"), **episodes)
    with open(os.path.join(RES, "robustness_failures.json"), "w") as f:
        json.dump(failures, f, indent=2)

    print("\nmethod            condition         return (95% CI)   change     success   change    exact V")
    for s in summary:
        print(f"{s['method']:17s} {s['condition']:16s} {s['mean_return']:6.2f} ± {s['ci_return']:4.2f}  "
              f"{s['delta_return']:+6.2f}   {100 * s['mean_success']:5.1f}%  {100 * s['delta_success']:+6.1f}  "
              f"{s['exact_value']:6.2f}")
    print("\noracle (re-planned VI, reference only):",
          {c: round(o["mean_return"], 2) for c, o in oracle.items()})
    print("rankings:", json.dumps(rankings, indent=1))


if __name__ == "__main__":
    main()
