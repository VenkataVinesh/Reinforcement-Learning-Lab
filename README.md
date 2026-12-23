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
train.py            multi-seed comparison and plot
tests/              pytest: environment dynamics, targets, reproducibility, convergence
```

## License

MIT, see [LICENSE](LICENSE).
