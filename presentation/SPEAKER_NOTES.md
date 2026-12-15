# Coin-Collector Gridworld speaker notes

Group 24, B2C, AIE322 Advanced Machine Learning

## 1. Coin-Collector Gridworld

**Taher Awad**

Welcome. We’re Group 24. Imagine a player one move away from a coin with a trap just beside it. Would you still take the coin if your next move could slip sideways?

## 2. Can the agent cope with a new starting cell?

**Taher Awad**

Most of the methods do well from the top left. Later we’ll move the agent to another square without giving it any more practice. Ahmed will show us the rules first.

## 3. Reach the goal, grab coins, don’t fall in

**Ahmed Hamed**

Point to the blue start, the green goal and one red trap. A coin gives three points once. A move costs a tenth of a point even if it hits a wall. The agent can finish without collecting every coin. Ask which coin looks expensive to reach.

## 4. The game as a Markov Decision Process

**Ahmed Mohamed Abdelhady**

Returning to a square after taking a coin changes what the player can earn. Three bits record the coins already collected. Each of the 64 positions has eight possible masks, giving 512 indices before exclusions.

## 5. One function drives both play and planning

**Ahmed Mohamed Abdelhady**

If the agent chooses right, it moves right 90% of the time and slips up or down 5% each. A blocked move leaves it in place. The tests compare sampled steps with the model that the planner uses.

## 6. Three families, five methods

**Ahmed Mohamed Abdelhady**

Value Iteration knows the possible outcomes. The other methods learn through experience. Q-learning and SARSA estimate action values. The two policy-gradient methods adjust the probability of each move.

## 7. Value Iteration: optimal in 72 sweeps

**Ahmed Mohamed Abdelhady**

Each sweep updates the state values using the previous sweep. The best move can settle before the numbers stop changing. The maximum change fell below the stopping threshold after 72 sweeps.

## 8. Q-learning vs SARSA: one word apart

**Mohamed Amr Abdelraof**

Suppose the next state offers a best action worth 8, but exploration picks one worth 2. Q-learning uses 8 in its target. SARSA uses 2. Both multiply by the discount factor before adding the immediate reward.

## 9. REINFORCE vs Actor-Critic: same policy, different feedback

**Ahmed Yehia Ali**

REINFORCE waits for the whole episode. Actor-Critic uses the difference between what the critic predicted and what the next step suggests. This matters when early episodes end badly.

## 10. A fair, repeatable comparison

**Yousef Elshafie**

Each learner trains with 20 seeds for 3,000 episodes per seed. The same 200 held-out episodes test each final policy. A confidence interval here measures variation across runs. The planner repeats the same evaluation.

## 11. Four methods near the optimum, one far behind

**Mohamed Amr Abdelraof**

Read the Q-learning and SARSA rows. Their average returns differ by less than 0.03. REINFORCE has a much wider interval because 11 runs failed to reach the goal in a majority of tests.

## 12. How large are the differences?

**Mohamed Amr Abdelraof**

The corrected tests find no clear gap among Q-learning, SARSA and Actor-Critic. This leaves room for small differences. The two direct comparisons with REINFORCE both show large gaps.

## 13. Actor-Critic learns fastest

**Ahmed Yehia Ali**

The right plot evaluates the greedy policy without exploration. The median first crossing of 95% of the optimal discounted value occurs after 450 episodes for Actor-Critic, 700 for Q-learning and 1,450 for SARSA.

## 14. Why REINFORCE walks into a trap

**Ahmed Yehia Ali**

An early trap can cost less than a long walk with repeated collisions. That can make a bad action look good relative to the baseline. The split between successful and failed seeds is why the mean alone is hard to interpret.

## 15. Different algorithms, same route

**Mohamed Amr Abdelraof**

Trace the route down the left and across the lower part of the map. A detour to the top right adds steps and risk. The lines show routes without slips, so an actual episode can deviate.

## 16. What the design choices change

**Yousef Elshafie**

Hiding the coin mask drops Actor-Critic’s average return from 12.66 to 3.67. The same position now mixes visits before and after collection. The ablations retrain the agents for each change.

## 17. Do frozen agents survive a game they never saw?

**Yousef Elshafie**

Now training stops. Each seed gets a new block of 200 episodes, repeated across conditions. Only one change applies at a time. A separate planner can solve each changed game as a reference.

## 18. Value Iteration stays robust; learners collapse on random starts

**Yousef Elshafie**

Use the baseline from this experiment. Q-learning falls from 98.9% to 39.8% with random starts. Its main evaluation used a different set of episodes. That explains the other baseline of 97.5%.

## 19. Three ways a frozen policy fails

**Yousef Elshafie**

Point to a square along the route that the agent usually reaches with two coins. Starting there with no coins creates a different state. When coin rewards disappear, a frozen agent still takes the detour even though it no longer pays.

## 20. Five trained agents, one test episode

**Ahmed Hamed**

Start the comparison animation. This example includes a particularly good REINFORCE run. It shows what a successful policy looks like. The results table tells us how often training succeeded.

## 21. The Actor-Critic over its lifetime

**Ahmed Hamed**

Run the first Actor-Critic episode with training seed zero. Pause after the second coin. Twenty moves cost two points and two bumps cost another point. The goal and coins pay sixteen, so the final score is thirteen.

## 22. What changes the result?

**Ahmed Mohamed Abdelhady**

A trap ends the game. A time limit ends the recording while further moves would still be possible. This distinction changes how the temporal-difference methods estimate future rewards.

## 23. Which method fits the task?

**Taher Awad**

If the map and slip rules are known, the planner works across the board. With only experience from one corner, Q-learning works well there. A useful next experiment would vary the starting cell during training.

## 24. Questions?

**Taher Awad**

Ask the audience which change they would try first. More training from the same corner and training from different corners test different explanations for the failures.

## Live demo and practice questions for Ahmed Hamed

From the project folder, run this command after installing the requirements.

```bash
python play.py --method actor_critic --seed 0 --episodes 1 --fps 2
```

Press Space to pause or resume, R to restart and Esc to quit. If the display is unavailable, use the [comparison animation](../media/final_comparison.gif) and explain the rules. The animation shows a separate example.

**Opening line**

“Watch the coin near the top right. The agent can win without it. Every move costs a little and there’s a chance of slipping sideways, so collecting all three coins can cost more than it pays.”

**How did the agent score 13?**

The goal gives 10 and two coins give 6. Twenty moves cost 2. On moves 7 and 13 the agent bumps into obstacles, losing another 0.5 each time. That leaves 13 points.

**Why does the agent sometimes ignore an arrow?**

An arrow shows the chosen action. The game follows it 90% of the time and slips to either side with a 5% chance each.

**Can the same coin pay twice?**

No. Each of the three coins has a bit that switches on after collection. Returning to that square gives no second reward.

**Is 13 the average score?**

It’s one episode. The greedy Actor-Critic policy averaged 12.66 across 20 training runs, each tested on 200 episodes.

**What happens if the start changes?**

In a separate test, Actor-Critic reached the goal 96.8% of the time from the usual corner and 26.6% from random starts. A familiar position with no coins collected may be a state the agent rarely saw in training.
