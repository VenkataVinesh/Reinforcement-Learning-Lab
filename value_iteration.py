"""Exact optimal values and exact policy values for GridWorld."""
from __future__ import annotations

import numpy as np

from gridworld import GridWorld


def transition_tables(size: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Call env.step once per (state, action). Returns (next state, reward, done) tables."""
    env = GridWorld(size=size)
    shape = (env.num_states, len(env.action_space))
    next_state, reward, done = np.zeros(shape, dtype=int), np.zeros(shape), np.zeros(shape, dtype=bool)
    for row in range(size):
        for col in range(size):
            state = env.state_to_index((row, col))
            for action in env.action_space:
                env.state = (row, col)
                next_state[state, action], reward[state, action], done[state, action] = env.step(action)
    # An episode never continues from a terminal cell, so nothing can be earned there.
    terminal = np.unique(next_state[done])
    next_state[terminal] = terminal[:, None]
    reward[terminal] = 0.0
    done[terminal] = True
    return next_state, reward, done


def value_iteration(gamma: float, size: int = 5, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Returns (optimal state values, optimal Q-table)."""
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1)")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    next_state, reward, done = transition_tables(size)
    values = np.zeros(len(reward))
    while True:
        q = reward + gamma * np.where(done, 0.0, values[next_state])
        new_values = q.max(axis=1)
        if np.abs(new_values - values).max() < tol:
            return new_values, q
        values = new_values


def policy_values(policy: np.ndarray, gamma: float, size: int = 5) -> np.ndarray:
    """Discounted return of a deterministic policy from every state, with no step limit.

    Solves V = r + gamma * P V directly, so a policy that loops forever gets its true value.
    """
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1)")
    next_state, reward, done = transition_tables(size)
    states = np.arange(len(reward))
    p = np.zeros((len(states), len(states)))
    p[states, next_state[states, policy]] = ~done[states, policy]
    return np.linalg.solve(np.eye(len(states)) - gamma * p, reward[states, policy])
