"""
Bonus challenge: robustness of FROZEN agents under unseen environment changes.

Procedure (matches the bonus specification)
-------------------------------------------
a. Train on the original game, 20 independent seeds per method:
   - Q-learning, SARSA, Actor-Critic, REINFORCE: the 20 runs saved by
     run_experiments.py (seeds 0-19), trained on the original game only.
   - Value Iteration: planned here on the ORIGINAL game's model 20 times, each
     from a different seeded random initial V (value_iteration(init_seed=k)).
     All runs converge to the same V*; a few differ in exactly-tied actions.
b. Three held-out variants, one factor changed at a time
   (config.ROBUSTNESS_VARIANTS):
     random_start     -- (i)   episodes start on any floor cell, not just S
     slippery         -- (ii)  slip probability 0.3 instead of 0.1
     no_coin_reward   -- (iii) coins pay 0 instead of +3
   Observations and actions are unchanged. The variants are never used for
   training, tuning or re-planning of these agents.
c. Freeze and test: every final policy is evaluated AS IS on the original game
   and on every variant. Training seed k plays its own block of
   ROBUSTNESS_EPISODES (200) episodes with environment seeds
   ROBUSTNESS_SEED_OFFSET + 1000*k + i, the SAME block in every condition
   (so changes are paired). Same 100-step limit; success = reaching the goal.
   The policy-gradient agents are evaluated both greedily (argmax, as in the
   main experiment) and with the stochastic policy they actually learned.
d. Analyse: mean return and success rate with 95% CIs over the 20 seeds,
   change from the original game (paired over seeds, with 95% CI), exact
   expected value and regret against an oracle, ranking per condition.
e. Failure cases are extracted automatically (robustness_failures.json).

Reference only (not an agent): an "oracle" Value Iteration re-planned on each
variant, evaluated on the same 20 episode blocks, to show the best achievable
performance there.

Outputs (results/):
  robustness_runs.csv       one row per method x seed x condition
  robustness_summary.csv    per method x condition: mean, 95% CI, change vs original
  robustness_oracle.csv     the re-planned oracle per condition (mean, 95% CI)
  robustness_episodes.npz   every episode's return and success (the raw data)
  robustness_failures.json  concrete failure cases and VI seed check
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
from gridrl.stats import ci95

RES = "results"
# the five methods compared in the main experiment (greedy policies)
METHODS = {"vi": "Value Iteration", "qlearning": "Q-learning", "sarsa": "SARSA",
           "actor_critic": "Actor-Critic", "reinforce": "REINFORCE"}
# plus the stochastic policies the two policy-gradient agents actually learned
ALL_METHODS = {**METHODS, "actor_critic_stoch": "Actor-Critic (stochastic)",
               "reinforce_stoch": "REINFORCE (stochastic)"}
CONDITIONS = list(C.ROBUSTNESS_VARIANTS)
METRICS = ("return", "success", "trap", "truncated", "coins", "length")


def make_env(condition):
    return GridWorld(**C.ROBUSTNESS_VARIANTS[condition])


def train_vi_seeds():
    """Value Iteration planned on the ORIGINAL game from 20 seeded random initial values."""
    env = GridWorld()
    return [(s, value_iteration(env, C.GAMMA, track_policy_value=False, init_seed=s,
                                **C.VALUE_ITERATION)) for s in C.TRAIN_SEEDS]


def load_frozen_policies(vi_runs=None):
    """Final policies trained on the ORIGINAL game: {method: [(seed, pi)]}."""
    vi_runs = vi_runs or train_vi_seeds()
    policies = {"vi": [(s, r["policy"]) for s, r in vi_runs]}
    for m in ALL_METHODS:
        if m == "vi":
            continue
        base, key = (m[:-6], "policy_stochastic") if m.endswith("_stoch") else (m, "policy")
        policies[m] = [(s, np.load(os.path.join(RES, "runs", f"{base}_seed{s}.npz"))[key])
                       for s in C.TRAIN_SEEDS]
    return policies


def episode_seed(seed, i):
    return C.ROBUSTNESS_SEED_OFFSET + 1000 * seed + i


def play(env, pi, seed):
    """Play training seed `seed`'s block of evaluation episodes with a frozen policy."""
    data = {k: [] for k in METRICS}
    trap_from = []
    for i in range(C.ROBUSTNESS_EPISODES):
        ep = run_episode(env, pi, episode_seed(seed, i), record=True)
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
    """Noise-free check of every start cell: does the frozen greedy policy reach the goal from it?"""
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
            failures.append({"start": list(cell),
                             "outcome": "trap" if info["event"] == "trap" else "loops until time limit"})
    return 1 - len(failures) / len(env.start_cells), failures


def main():
    vi_runs = train_vi_seeds()
    policies = load_frozen_policies(vi_runs)

    # ---------------- check the Value Iteration seeds ----------------
    env0 = GridWorld()
    ref = value_iteration(env0, C.GAMMA, track_policy_value=False, **C.VALUE_ITERATION)  # main experiment's VI (V0 = 0)
    active = np.array([env0.is_valid(s) and not env0.is_terminal(s) for s in range(env0.n_states)])
    vi_check = {
        "seeds": len(vi_runs),
        "max_abs_V_difference": float(max(np.abs(r["V"] - ref["V"]).max() for _, r in vi_runs)),
        "sweeps": [int(r["sweeps"]) for _, r in vi_runs],
        "actions_differing_from_zero_init_vi": [int((r["policy"].argmax(1) != ref["policy"].argmax(1))[active].sum())
                                         for _, r in vi_runs],
    }
    vi_check["identical_policies"] = int(sum(d == 0 for d in vi_check["actions_differing_from_zero_init_vi"]))

    # ---------------- evaluate every frozen policy in every condition ----------------
    rows, episodes, trap_cells, coverage_fail = [], {}, {}, {}
    for cond in CONDITIONS:
        env = make_env(cond)
        for m, lst in policies.items():
            trap_cells[(m, cond)] = Counter()
            for seed, pi in lst:
                data, trap_from = play(env, pi, seed)
                trap_cells[(m, cond)].update(trap_from)
                row = {"method": ALL_METHODS[m], "seed": seed, "condition": cond,
                       "episode_seeds": f"{episode_seed(seed, 0)}-{episode_seed(seed, C.ROBUSTNESS_EPISODES - 1)}",
                       **{f"mean_{k}": float(v.mean()) for k, v in data.items()},
                       "exact_value": exact_value(env, pi)}
                if cond == "random_start" and m in METHODS:
                    row["start_coverage"], fails = start_coverage(env, pi)
                    coverage_fail[(m, seed)] = fails
                rows.append(row)
                episodes[f"{m}_seed{seed}_{cond}_return"] = data["return"]
                episodes[f"{m}_seed{seed}_{cond}_success"] = data["success"]
            print(f"{cond:16s} {ALL_METHODS[m]:26s} return "
                  f"{np.mean([r['mean_return'] for r in rows if r['method'] == ALL_METHODS[m] and r['condition'] == cond]):6.2f}")

    # ---------------- reference ceiling: Value Iteration re-planned on each variant ----------------
    oracle = {}
    for cond in CONDITIONS:
        env = make_env(cond)
        pi = value_iteration(env, C.GAMMA, track_policy_value=False, **C.VALUE_ITERATION)["policy"]
        per_block = [play(env, pi, s)[0] for s in C.TRAIN_SEEDS]
        o = {"condition": cond}
        for k in METRICS:
            o[f"mean_{k}"], o[f"ci_{k}"] = ci95([d[k].mean() for d in per_block])
        o["exact_value"] = exact_value(env, pi)
        oracle[cond] = o

    # ---------------- summary: mean, 95% CI, paired change vs the original game ----------------
    summary = []
    for m, name in ALL_METHODS.items():
        base = {r["seed"]: r for r in rows if r["method"] == name and r["condition"] == "original"}
        for cond in CONDITIONS:
            rs = [r for r in rows if r["method"] == name and r["condition"] == cond]
            s = {"method": name, "condition": cond, "runs": len(rs),
                 "ci_basis": f"{len(rs)} training seeds x {C.ROBUSTNESS_EPISODES} episodes"}
            for k in ("return", "success", "trap", "truncated", "coins", "length"):
                vals = [r[f"mean_{k}"] for r in rs]
                s[f"mean_{k}"], s[f"ci_{k}"] = ci95(vals)
                s[f"sd_{k}"] = float(np.std(vals, ddof=1))
                s[f"delta_{k}"], s[f"delta_ci_{k}"] = ci95([r[f"mean_{k}"] - base[r["seed"]][f"mean_{k}"] for r in rs])
            s["exact_value"] = float(np.mean([r["exact_value"] for r in rs]))
            s["oracle_exact_value"] = oracle[cond]["exact_value"]
            s["regret_exact"], s["regret_exact_ci"] = ci95([oracle[cond]["exact_value"] - r["exact_value"] for r in rs])
            if cond == "random_start" and m in METHODS:
                s["start_coverage"] = float(np.mean([r["start_coverage"] for r in rs]))
            summary.append(s)

    # ---------------- rankings per condition (the five main methods) ----------------
    rankings = {cond: [s["method"] for s in sorted((s for s in summary if s["condition"] == cond
                                                    and s["method"] in METHODS.values()),
                                                   key=lambda s: -s["mean_return"])] for cond in CONDITIONS}

    # ---------------- concrete failure cases ----------------
    failures = {"value_iteration_seeds": vi_check, "rankings_by_mean_return": rankings, "trap_falls": {},
                "random_start_coverage": {}, "no_coin_reward_detours": {}}
    for (m, cond), cnt in trap_cells.items():
        if cnt:
            failures["trap_falls"][f"{ALL_METHODS[m]} / {cond}"] = [
                {"from_cell": list(cell), "falls": n} for cell, n in cnt.most_common(3)]
    for m in METHODS:
        runs = [(seed, coverage_fail[(m, seed)]) for seed, _ in policies[m]]
        worst_seed, worst = max(runs, key=lambda x: len(x[1]))
        failures["random_start_coverage"][METHODS[m]] = {
            "mean_failing_start_cells": float(np.mean([len(f) for _, f in runs])),
            "worst_seed": int(worst_seed), "worst_seed_failures": worst}
    for m in ALL_METHODS:
        s = next(s for s in summary if s["method"] == ALL_METHODS[m] and s["condition"] == "no_coin_reward")
        failures["no_coin_reward_detours"][ALL_METHODS[m]] = {
            "coins_collected": s["mean_coins"], "oracle_coins": oracle["no_coin_reward"]["mean_coins"],
            "episode_length": s["mean_length"], "oracle_episode_length": oracle["no_coin_reward"]["mean_length"],
            "exact_regret": s["regret_exact"]}

    # ---------------- write everything ----------------
    def write(name, table):
        fields = list(dict.fromkeys(k for r in table for k in r))
        with open(os.path.join(RES, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(table)

    write("robustness_runs.csv", rows)
    write("robustness_summary.csv", summary)
    write("robustness_oracle.csv", list(oracle.values()))
    np.savez_compressed(os.path.join(RES, "robustness_episodes.npz"), **episodes)
    with open(os.path.join(RES, "robustness_failures.json"), "w") as f:
        json.dump(failures, f, indent=2)

    print(f"\nValue Iteration seeds: {vi_check['identical_policies']}/{vi_check['seeds']} identical policies, "
          f"max |V diff| {vi_check['max_abs_V_difference']:.1e}")
    print("\nmethod                     condition         return (95% CI)    change          success   change")
    for s in summary:
        print(f"{s['method']:26s} {s['condition']:16s} {s['mean_return']:6.2f} ± {s['ci_return']:4.2f}  "
              f"{s['delta_return']:+6.2f} ± {s['delta_ci_return']:4.2f}  {100 * s['mean_success']:5.1f}%  "
              f"{100 * s['delta_success']:+6.1f}")
    print("\noracle (re-planned VI, reference only):",
          {c: f"{o['mean_return']:.2f} ± {o['ci_return']:.2f}" for c, o in oracle.items()})
    print("rankings:", json.dumps(rankings))


if __name__ == "__main__":
    main()
