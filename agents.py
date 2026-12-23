"""Tabular Q-learning, Double Q-learning and SARSA on GridWorld."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gridworld import GridWorld


@dataclass(frozen=True)
class Config:
    episodes: int = 1000
    alpha: float = 0.1
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_decay: float = 0.995
    epsilon_min: float = 0.05
    max_steps: int = 200  # safety cap so an early random policy cannot loop forever


def epsilon_greedy(q_row: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(len(q_row)))
    # Break ties at random so an all-zero row does not always pick action 0.
    best = np.flatnonzero(q_row == q_row.max())
    return int(rng.choice(best))


def q_learning_target(q: np.ndarray, reward: float, next_state: int, done: bool, gamma: float) -> float:
    return reward if done else reward + gamma * float(q[next_state].max())


def double_q_target(
    q_update: np.ndarray, q_other: np.ndarray, reward: float, next_state: int, done: bool, gamma: float
) -> float:
    if done:
        return reward
    best = np.argmax(q_update[next_state])
    return reward + gamma * float(q_other[next_state, best])


def sarsa_target(q: np.ndarray, reward: float, next_state: int, next_action: int, done: bool, gamma: float) -> float:
    return reward if done else reward + gamma * float(q[next_state, next_action])


def train(algorithm: str, cfg: Config = Config(), seed: int = 0, size: int = 5):
    """Train one agent. Returns (Q-table, per-episode cumulative reward)."""
    if algorithm not in ("q_learning", "double_q_learning", "sarsa"):
        raise ValueError(f"unknown algorithm: {algorithm}")
    rng = np.random.default_rng(seed)
    env = GridWorld(size=size)
    q = np.zeros((env.num_states, len(env.action_space)))
    other = np.zeros_like(q) if algorithm == "double_q_learning" else None

    def choose_action(state: int) -> int:
        values = q[state] if other is None else q[state] + other[state]
        return epsilon_greedy(values, epsilon, rng)

    epsilon = cfg.epsilon_start
    rewards = np.zeros(cfg.episodes)

    for ep in range(cfg.episodes):
        state = env.reset()
        action = choose_action(state)
        total = 0.0
        for _ in range(cfg.max_steps):
            next_state, reward, done = env.step(action)
            next_action = choose_action(next_state)
            update = q
            if other is not None:
                update, evaluate = (q, other) if rng.random() < 0.5 else (other, q)
                target = double_q_target(update, evaluate, reward, next_state, done, cfg.gamma)
            elif algorithm == "q_learning":
                target = q_learning_target(q, reward, next_state, done, cfg.gamma)
            else:
                target = sarsa_target(q, reward, next_state, next_action, done, cfg.gamma)
            update[state, action] += cfg.alpha * (target - update[state, action])
            total += reward
            state, action = next_state, next_action
            if done:
                break
        rewards[ep] = total
        epsilon = max(cfg.epsilon_min, epsilon * cfg.epsilon_decay)
    if other is not None:
        q = (q + other) / 2
    return q, rewards


def greedy_path(q: np.ndarray, size: int = 5, max_steps: int = 50) -> list[tuple[int, int]]:
    """Follow argmax Q from the start. Returns visited cells, including the start."""
    env = GridWorld(size=size)
    state = env.reset()
    path = [env.state]
    for _ in range(max_steps):
        state, _, done = env.step(int(np.argmax(q[state])))
        path.append(env.state)
        if done:
            break
    return path
