# Coin-Collector Gridworld: A Reinforcement Learning Comparison

**Course:** AIE322 Advanced Machine Learning  
**Institution:** Alamein International University  
**Group:** 24

| Group member | Student ID |
|---|---|
| Taher Abdelbary Abdelmalek Awad | 21100797 |
| Ahmed Mohamed Abdelhady | 20100453 |
| Mohamed Amr Mohamed Abdelraof | 21100811 |
| Ahmed Yehia Salem Ali | 21100913 |
| Yousef Tarek Mohamed Ahmed Elshafie | 22101359 |
| Ahmed Hamed Abdelaziz Alsayed Mohamed | 20100316 |

**Source and attribution:** This report reviews the existing project by Taher Awad in [aie322-rl-gridworld](https://github.com/TaherKasheek/aie322-rl-gridworld). The group roster and proposed discussion responsibilities do not establish individual authorship of earlier work. Confirm actual contributions before submission.

## Abstract

This project compares reinforcement-learning methods in a small grid game. An agent starts in an 8 × 8 world and must reach a goal while collecting coins and avoiding traps. Movement is uncertain: an intended action sometimes results in a sideways move. The project compares Value Iteration, Q-learning, SARSA, REINFORCE, and a one-step Actor-Critic implementation. The learning methods were trained for 3,000 episodes per run and evaluated on held-out episodes.

In the saved main experiment, Value Iteration, Q-learning, SARSA and Actor-Critic achieved similar average returns, while REINFORCE varied considerably between runs. A separate robustness experiment showed that good performance from the usual starting position did not necessarily transfer to other starting cells. This was particularly clear for the learned policies.

## 1. Introduction

Reinforcement learning studies how an agent can choose actions through interaction with an environment. Instead of being given the correct action for each situation, the agent receives rewards and penalties and tries to improve its long-term return.

The gridworld is small enough to inspect, but it includes several competing goals. The agent should reach the goal quickly, collect useful rewards, and avoid traps. The slippery movement makes a route near a trap risky even if the intended actions are correct. These features make the environment useful for comparing a planning method with methods that learn from experience.

The main questions are:

1. How close do the learning methods get to a model-based planning baseline?
2. How consistent are the results across training runs?
3. Do policies trained from one starting point remain useful when the environment changes?

## 2. Environment and problem formulation

The game uses an 8 × 8 grid containing a starting cell, a goal, walls, traps and coins. The agent can choose up, right, down or left. A wall blocks movement. Each coin can be collected once, so the observation includes the agent's row and column and a bitmask indicating which coins have already been collected. With three coins, this gives 8 × 8 × 2³ = 512 possible state indices; some indices represent invalid or terminal positions.

| Event | Reward |
|---|---:|
| Each step | −0.1 |
| Hitting a wall | an additional −0.5 |
| Collecting a coin | +3 |
| Reaching the goal | +10 |
| Entering a trap | −10 |

An episode ends at the goal or a trap, or is truncated after 100 steps. The normal slip probability is 0.1: on a slip, the agent moves sideways instead of following the intended direction. The discount factor is 0.99.

The coin bitmask matters because position alone does not say whether a coin is still available. Two visits to the same cell can therefore have different future rewards. Including the mask gives the agent enough information to distinguish these situations.

The implementation provides a Gymnasium-style interface and an exact transition model. The latter lets Value Iteration plan using the known probabilities. The environment and tests are in [gridrl/env.py](../gridrl/env.py) and [tests/test_env.py](../tests/test_env.py). The map is shown in [Figure 1](../figures/fig01_layout.png).

## 3. Methods

### 3.1 Value Iteration

Value Iteration uses the transition model to repeatedly update the value of each state. At each update, it compares the expected reward and discounted future value of the available actions. Once the values converge, the action with the highest expected value gives the policy. This method is a useful reference, but it has an advantage over the learning methods: it knows the model instead of estimating it from sampled experience.

### 3.2 Q-learning and SARSA

Both methods learn action values from experience. Q-learning uses the largest estimated value at the next state in its update, while SARSA uses the value of the action actually selected next. Q-learning is therefore off-policy, whereas SARSA is on-policy. Exploration is needed during training so the agent can discover useful routes rather than always repeating its current preference.

### 3.3 REINFORCE and Actor-Critic

REINFORCE adjusts a parameterised policy using the return from an episode. The implementation includes a learned baseline and an entropy bonus. The baseline helps reduce variation in the update, while the entropy term encourages exploration.

The one-step Actor-Critic also uses a policy, but updates it using the critic's temporal-difference error. This supplies a learning signal after each transition rather than waiting for the full episode return. In this experiment, the distinction matters because some REINFORCE runs settled on an early trap-ending behaviour.

## 4. Experimental setup

The saved main experiment uses 20 training runs for each learning method, with 3,000 episodes per run. Hyperparameters were selected using separate tuning seeds. The final policies were evaluated on 200 held-out episodes. Results for the learned methods are summarised across runs using 95% confidence intervals. Value Iteration is a deterministic planning baseline in the main comparison; repeating the same policy on the same evaluation episodes does not create independent training variation.

The evaluation includes average episode reward, goal success rate, trap rate, episode length, training time and an exact discounted value computed from the model. The repository also contains ablation studies and statistical comparisons using Welch's tests with Holm correction. The saved data and scripts are in [results/](../results/) and [run_experiments.py](../run_experiments.py).

## 5. Main results

The following numbers are taken from [results/summary.csv](../results/summary.csv). Intervals are 95% confidence intervals across runs; the Value Iteration row is the reference result.

| Method | Average reward | Goal reached |
|---|---:|---:|
| Value Iteration | 12.85 | 97.5% |
| Q-learning | 12.78 ± 0.12 | 97.5 ± 0.3% |
| SARSA | 12.75 ± 0.18 | 96.8 ± 1.1% |
| Actor-Critic, greedy | 12.66 ± 0.24 | 95.8 ± 1.9% |
| REINFORCE, greedy | 0.44 ± 4.26 | 38.4 ± 20.4% |

Q-learning, SARSA and Actor-Critic all achieved returns close to the planning baseline in this environment. The selected comparisons in [results/significance.csv](../results/significance.csv) did not find a significant difference among the tested pairs of these methods after correction. This does not prove that the methods are identical; it means the experiment did not establish a difference for those comparisons.

REINFORCE was much less consistent. The large interval reflects strong differences between runs: some learned useful routes, while others converged on poor behaviour. The saved comparison reports a significant difference between REINFORCE and Actor-Critic, and between REINFORCE and Q-learning, for average return and success rate. The learning curves and individual runs are shown in [Figure 5](../figures/fig05_learning_curves.png) and [Figure 7](../figures/fig07_pg_runs.png).

## 6. Robustness to changed conditions

The bonus experiment freezes the learned policies and tests them without retraining. It changes one factor at a time: the starting position, slip probability, or coin reward. It uses a separate evaluation setup, with 20 seed-specific blocks of 200 episodes, so its original-condition percentages should not be confused with the main table above.

| Greedy policy | Original | Random start | Slip probability 0.3 | Zero coin reward |
|---|---:|---:|---:|---:|
| Value Iteration | 99.1% | 94.0% | 88.4% | 99.1% |
| Q-learning | 98.9% | 39.8% | 87.7% | 98.9% |
| SARSA | 97.9% | 33.8% | 82.3% | 97.9% |
| Actor-Critic | 96.8% | 26.6% | 79.7% | 96.8% |
| REINFORCE | 38.0% | 11.8% | 22.1% | 38.0% |

The largest change is under random starts. Value Iteration plans for every valid state, while the learned policies receive most of their experience along paths reached from the normal starting point. A different starting cell can lead to unfamiliar state and coin-mask combinations. The learned policy may then loop or enter a trap.

Increasing slip makes all routes less reliable. Setting the coin reward to zero leaves goal success largely unchanged, but a frozen policy can still take detours to collect coins that no longer pay. That illustrates why success rate alone is not enough to describe policy quality. See [robustness.py](../robustness.py) and [results/robustness_summary.csv](../results/robustness_summary.csv).

## 7. Limitations and conclusion

The environment is small and tabular, so the results should not be assumed to hold for larger or continuous tasks. Value Iteration has access to the exact model, making it a reference rather than a directly equivalent learning method. Results also depend on the selected reward structure, hyperparameters and training budget. Finally, failure to reject a statistical comparison should not be read as proof of equal performance.

Within these limits, the experiment shows that Q-learning, SARSA and Actor-Critic can learn effective policies for the original starting condition, while REINFORCE was unstable under the chosen setup. The robustness test adds a useful warning: a policy can look successful during ordinary evaluation but perform poorly when it starts in less familiar states.

## 8. Reproducing the work

From the repository root, install the dependencies in [requirements.txt](../requirements.txt). Run `python tests/test_env.py` for the environment checks and `python run_experiments.py` to regenerate the main experiment. The interactive demonstration can be opened with `python play.py --method actor_critic`; `python play.py --human` starts human-play mode. The full set of commands and dependencies is documented in the [README](../README.md). Re-running the experiments may replace saved result files.

## Sources

- Project implementation, saved results and original report: [TaherKasheek/aie322-rl-gridworld](https://github.com/TaherKasheek/aie322-rl-gridworld).
- Original detailed report and its references: [AIE322_RL_Gridworld_Report.pdf](AIE322_RL_Gridworld_Report.pdf).
