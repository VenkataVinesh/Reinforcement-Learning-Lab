# Reinforcement Learning Lab

Q-learning, Double Q-learning and SARSA written from scratch in NumPy on a simulated 5×5 GridWorld.

[![CI](https://github.com/VenkataVinesh/Reinforcement-Learning-Lab/actions/workflows/ci.yml/badge.svg)](https://github.com/VenkataVinesh/Reinforcement-Learning-Lab/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Cumulative reward per episode for all three agents, 10 seeds, mean ± 1 sd](reward_curve.png)

## Quick start

```bash
git clone https://github.com/VenkataVinesh/Reinforcement-Learning-Lab.git
cd Reinforcement-Learning-Lab
pip install -r requirements.txt
python train.py            # 10 seeds x 1000 episodes for each agent, prints the table, writes reward_curve.png
pip install -r requirements-dev.txt && pytest -q
```

## How it works

| | |
|---|---|
| Environment (`gridworld.py`) | 5×5 grid, start `(0,0)`, goal `(4,4)` worth +10, pit `(2,2)` worth −10, −1 per step, walls block movement |
| Behaviour policy | ε-greedy with random tie-breaking. ε decays from 1.0 by ×0.995 per episode to a floor of 0.05 |
| Update (`agents.py`) | `Q(s,a) += α [target − Q(s,a)]` with α = 0.1, γ = 0.95 |
| Q-learning target | `r + γ max_a' Q(s', a')` (off-policy: bootstraps from the greedy action) |
| SARSA target | `r + γ Q(s', a')`, where `a'` is the action actually taken next (on-policy) |

## Why Double Q-learning?

Plain Q-learning uses the same estimates to pick the best next action and to value it.
When estimates are noisy, an action with a lucky high estimate is more likely to win,
so the maximum can overestimate the true best value. Double Q-learning randomly picks
one table to update. That table selects the next action and the other table supplies its
value, reducing the effect of a lucky estimate. The behaviour policy uses the sum of
both tables, and training returns their average for greedy rollouts.

## Results

`python train.py` (10 seeds, 1,000 episodes each):

| Agent | Mean reward, last 100 episodes | Greedy policy reaches goal | Greedy path is the optimal 8 steps |
|---|---:|---:|---:|
| Q-learning | 2.45 ± 0.18 | 10/10 | 10/10 |
| Double Q-learning | 2.44 ± 0.17 | 10/10 | 10/10 |
| SARSA | 2.60 ± 0.17 | 10/10 | 10/10 |

An optimal episode scores +3 (7 steps at −1, then +10). Training rewards stay just below that
because the behaviour policy still explores 5% of the time. This simulation measures rewards and path lengths.
It does not measure estimation bias directly.

### Paired differences between agents

The environment is simulated, so these comparisons say nothing about a real-world task. The ± values above
are the standard deviation across seeds for each agent on its own. They are not intervals for the difference
between two agents.

For each pair of agents, `python train.py` also subtracts their mean rewards over the last 100 episodes seed by
seed. It prints every per-seed difference, the mean difference and a 95% percentile bootstrap interval (10,000
resamples of the seeds, fixed bootstrap seed 0, so reruns match). Each line ends with "includes zero" or
"excludes zero". If the interval includes zero, the run does not show a clear difference between the two agents.

Ten seeds is a small sample, so the intervals are approximate. The three comparisons are not corrected for
multiple testing. Matching seeds gives both agents the same starting random generator, but their random draws
stop lining up once their behaviour differs, so pairing may remove little noise.

### Gap to the exact optimum

```bash
python optimality_gap.py    # seeds 0-9, 1000 episodes for each agent
```

The simulated grid is small enough to solve exactly. `value_iteration.py` reads every transition and reward by
calling `GridWorld.step`, then computes the best possible discounted return with the same γ as the agents.
The script trains each agent on fixed seeds, scores its greedy policy exactly, and prints the optimal return from
the start state minus the greedy policy's return. A gap of 0 means the greedy policy is optimal from the start.
It does not mean the learned Q-values are accurate, or that the policy is optimal from every other cell.

SARSA learns the value of the policy it follows, including its random exploring moves. The greedy policy read from
those values can differ from the optimal one, so a SARSA gap is not automatically a bug.

## Limitations

- A 25-state tabular problem: it shows the update rules, not anything about scale. No function
  approximation.
- The pit sits off the optimal route, so the classic "cliff-walking" contrast (SARSA choosing a safer
  path) does not show up here.
- Hyperparameters were not tuned. These are textbook defaults.

## Project layout

```
gridworld.py        environment
agents.py           epsilon-greedy, agent targets, training loop, greedy rollout
stats.py            paired bootstrap interval across seeds
train.py            multi-seed comparison and plot
value_iteration.py  exact optimal values and exact policy values
optimality_gap.py   gap between each agent's greedy policy and the optimum
tests/              pytest: environment dynamics, targets, reproducibility, convergence, bootstrap interval, exact optimum
```

## License

MIT, see [LICENSE](LICENSE).
