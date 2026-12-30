"""Measure the share of non-terminal states from which each agent's greedy policy is optimal.

Evaluates the agents on the simulated GridWorld using the exact value-iteration solver.

    python policy_all_states.py                 # seeds 0-9, 1000 episodes each
    python policy_all_states.py --episodes 100  # shorter training
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agents import Config, train
from gridworld import GridWorld
from value_iteration import policy_values, value_iteration

ALGORITHMS = ("q_learning", "double_q_learning", "sarsa")
DEFAULT_OUTPUT = Path("policy_all_states_results.txt")
ROUNDING = 1e-9


@dataclass(frozen=True)
class PolicyReport:
    optimal_count: int
    total_non_terminal: int
    share: float
    start_optimal: bool
    worst_gap: float


def non_terminal_states(size: int = 5) -> np.ndarray:
    """Indices of all non-terminal cells in GridWorld(size)."""
    if size < 2:
        raise ValueError("size must be at least 2")
    env = GridWorld(size=size)
    terminal = {env.state_to_index(env.goal), env.state_to_index(env.pit)}
    return np.array([s for s in range(env.num_states) if s not in terminal], dtype=int)


def evaluate_policy(
    policy: np.ndarray,
    gamma: float,
    size: int = 5,
    tol: float = ROUNDING,
    optimum: np.ndarray | None = None,
) -> PolicyReport:
    """Score a deterministic policy from every non-terminal state.

    Solves V = r + gamma * P V via policy_values, so policies that loop forever
    get a finite discounted return instead of hanging, and tied best actions
    count as optimal because they achieve the same optimal value V*(s).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be non-negative and finite")
    states = non_terminal_states(size=size)
    env = GridWorld(size=size)
    actions = np.asarray(policy)
    if actions.ndim != 1 or len(actions) != env.num_states or not np.issubdtype(actions.dtype, np.integer):
        raise ValueError(f"policy must be a 1-D integer array of length {env.num_states}")
    if np.any((actions < 0) | (actions >= len(env.action_space))):
        raise ValueError("policy actions must be valid action indices")

    if optimum is None:
        optimum, _ = value_iteration(gamma, size=size)
    values = policy_values(actions, gamma, size=size)
    gaps = optimum - values
    gaps[np.abs(gaps) <= tol] = 0.0

    non_terminal_gaps = gaps[states]
    optimal_count = int(np.sum(non_terminal_gaps == 0.0))
    total = len(states)
    start = env.reset()
    return PolicyReport(
        optimal_count=optimal_count,
        total_non_terminal=total,
        share=optimal_count / total,
        start_optimal=bool(gaps[start] == 0.0),
        worst_gap=float(non_terminal_gaps.max()),
    )


def evaluate_algorithm(
    algorithm: str, cfg: Config, seeds: range, size: int = 5, tol: float = ROUNDING
) -> list[PolicyReport]:
    """Train one agent over fixed seeds and score each greedy policy on all non-terminal states."""
    optimum, _ = value_iteration(cfg.gamma, size=size)
    reports = []
    for seed in seeds:
        q, _ = train(algorithm, cfg, seed=seed, size=size)
        reports.append(evaluate_policy(q.argmax(axis=1), cfg.gamma, size=size, tol=tol, optimum=optimum))
    return reports


def format_report(
    results: dict[str, list[PolicyReport]], cfg: Config, seeds: range, size: int = 5
) -> str:
    total = len(non_terminal_states(size=size))
    lines = [
        f"simulated {size}x{size} GridWorld ({total} non-terminal states), "
        f"gamma {cfg.gamma}, alpha {cfg.alpha}, {cfg.episodes} episodes, seeds {seeds.start}-{seeds.stop - 1}",
        "each greedy policy (argmax Q) is scored from every non-terminal state using value_iteration.policy_values",
        "tied best actions count as optimal; looping policies get their exact finite return -1 / (1 - gamma)",
        "",
        f"{'algorithm':<17} {'mean share':>10} {'min share':>10} {'all optimal':>12} {'start optimal':>14} {'worst gap':>10}",
    ]
    for algo, reports in results.items():
        shares = np.array([r.share for r in reports])
        all_opt = sum(r.optimal_count == r.total_non_terminal for r in reports)
        start_opt = sum(r.start_optimal for r in reports)
        worst = max(r.worst_gap for r in reports)
        n = len(reports)
        lines.append(
            f"{algo:<17} {shares.mean():>10.4f} {shares.min():>10.4f} "
            f"{f'{all_opt}/{n}':>12} {f'{start_opt}/{n}':>14} {worst:>10.4f}"
        )

    lines.append("")
    lines.append(f"optimal non-terminal states per seed (out of {total})")
    for algo, reports in results.items():
        counts = " ".join(f"{r.optimal_count}/{r.total_non_terminal}" for r in reports)
        lines.append(f"{algo:<17} {counts}")

    lines.append("")
    lines.append("optimal state share per seed")
    for algo, reports in results.items():
        shares = " ".join(f"{r.share:.4f}" for r in reports)
        lines.append(f"{algo:<17} {shares}")

    lines.append("")
    lines.append("SARSA learns the value of its exploring policy, not of the greedy one,")
    lines.append("so suboptimal greedy states under SARSA are not automatically a bug.")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=Config.episodes)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.episodes < 0:
        parser.error("--episodes must be at least 0")

    cfg = Config(episodes=args.episodes)
    seeds = range(args.seeds)
    results = {algo: evaluate_algorithm(algo, cfg, seeds) for algo in ALGORITHMS}
    report = format_report(results, cfg, seeds)
    print(report, end="")
    args.output.write_text(report, encoding="utf-8")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
