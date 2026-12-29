"""Compare each agent's greedy policy with the exact optimum on the simulated GridWorld.

    python optimality_gap.py                 # seeds 0-9, 1000 episodes each
    python optimality_gap.py --episodes 100  # shorter training
"""
from __future__ import annotations

import argparse

import numpy as np

from agents import Config, train
from gridworld import GridWorld
from value_iteration import policy_values, value_iteration

ALGORITHMS = ("q_learning", "double_q_learning", "sarsa")
ROUNDING = 1e-9


def start_gaps(algorithm: str, cfg: Config, seeds: range) -> np.ndarray:
    """Optimal minus greedy-policy discounted return from the start state, one value per seed."""
    start = GridWorld().reset()
    optimum = value_iteration(cfg.gamma)[0][start]
    gaps = []
    for seed in seeds:
        q, _ = train(algorithm, cfg, seed=seed)
        gaps.append(optimum - policy_values(q.argmax(axis=1), cfg.gamma)[start])
    gaps = np.array(gaps)
    gaps[np.abs(gaps) < ROUNDING] = 0.0
    return gaps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=Config.episodes)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    cfg = Config(episodes=args.episodes)

    optimum = value_iteration(cfg.gamma)[0][GridWorld().reset()]
    print(f"simulated 5x5 GridWorld, gamma {cfg.gamma}, {args.episodes} episodes, seeds 0-{args.seeds - 1}")
    print(f"optimal discounted return from the start: {optimum:.4f}")
    print("gap = optimal return - greedy policy return (0 means the greedy policy is optimal from the start)\n")
    print(f"{'algorithm':<17} {'mean gap':>9} {'worst gap':>10} {'zero gap':>9}")
    per_seed = {}
    for algo in ALGORITHMS:
        gaps = per_seed[algo] = start_gaps(algo, cfg, range(args.seeds))
        print(f"{algo:<17} {gaps.mean():>9.4f} {gaps.max():>10.4f} {f'{(gaps == 0).sum()}/{args.seeds}':>9}")
    print("\ngap per seed")
    for algo, gaps in per_seed.items():
        print(f"{algo:<17} " + " ".join(f"{gap:.4f}" for gap in gaps))
    print("\nSARSA learns the value of its exploring policy, not of the greedy one,")
    print("so a SARSA gap is not automatically a bug.")


if __name__ == "__main__":
    main()
