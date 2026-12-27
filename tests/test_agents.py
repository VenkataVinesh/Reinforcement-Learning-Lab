from unittest.mock import Mock

import numpy as np
import pytest

from agents import Config, double_q_target, greedy_path, q_learning_target, sarsa_target, train
from gridworld import GridWorld


def test_env_walls_goal_and_pit():
    env = GridWorld(size=5)
    assert env.reset() == 0
    s, r, done = env.step(0)  # up from (0,0) hits the wall
    assert (s, r, done) == (0, -1.0, False)
    env.state = (4, 3)
    _, r, done = env.step(3)
    assert (r, done) == (10.0, True)
    env.state = (2, 1)
    _, r, done = env.step(3)
    assert (r, done) == (-10.0, True)


def test_targets_differ_only_in_bootstrap():
    q = np.zeros((25, 4))
    q[7] = [1.0, 5.0, 2.0, 0.0]
    assert q_learning_target(q, -1.0, 7, False, 0.9) == pytest.approx(-1 + 0.9 * 5.0)
    assert sarsa_target(q, -1.0, 7, 2, False, 0.9) == pytest.approx(-1 + 0.9 * 2.0)
    # Terminal transitions never bootstrap.
    assert q_learning_target(q, 10.0, 7, True, 0.9) == 10.0
    assert sarsa_target(q, 10.0, 7, 1, True, 0.9) == 10.0


def test_double_q_selects_and_evaluates_with_different_tables():
    a = np.array([[5.0, 1.0]])
    b = np.array([[2.0, 7.0]])
    assert double_q_target(a, b, -1, 0, False, 0.9) == pytest.approx(-1 + 0.9 * 2)
    assert double_q_target(b, a, -1, 0, False, 0.9) == pytest.approx(-1 + 0.9 * 1)
    assert double_q_target(a, b, 10, 0, True, 0.9) == 10


def test_double_q_updates_only_one_table_on_first_step():
    cfg = Config(episodes=1, max_steps=1, alpha=0.4)
    q, rewards = train("double_q_learning", cfg, seed=0)
    assert np.count_nonzero(q) == 1
    assert q.sum() == pytest.approx(cfg.alpha * rewards[0] / 2)


@pytest.mark.parametrize("algorithm", ["q_learning", "sarsa"])
def test_training_is_reproducible(algorithm):
    cfg = Config(episodes=50)
    original = np.random.get_state()
    try:
        q1, r1 = train(algorithm, cfg, seed=3)
        np.testing.assert_equal(np.random.get_state(), original)
        np.random.random(10)
        after_draws = np.random.get_state()
        q2, r2 = train(algorithm, cfg, seed=3)
        np.testing.assert_equal(np.random.get_state(), after_draws)
    finally:
        np.random.set_state(original)

    np.testing.assert_array_equal(q1, q2)
    np.testing.assert_array_equal(r1, r2)


@pytest.mark.parametrize("algorithm, seed", [
    ("q_learning", 0), ("sarsa", 0),
    ("double_q_learning", 0), ("double_q_learning", 1), ("double_q_learning", 2),
])
def test_learns_the_optimal_8_step_path(algorithm, seed):
    q, _ = train(algorithm, Config(episodes=1000), seed=seed)
    path = greedy_path(q)
    assert path[-1] == (4, 4)
    assert len(path) - 1 == 8
    assert (2, 2) not in path


def test_unknown_algorithm_rejected():
    with pytest.raises(ValueError):
        train("dqn")


@pytest.fixture
def one_step(monkeypatch):
    def run(algorithm, start):
        env = GridWorld(size=3)

        def reset(self):
            self.state = start
            return env.state_to_index(start)

        monkeypatch.setattr(GridWorld, "reset", reset)
        state = env.state_to_index(start)
        q = np.zeros((9, 4))
        other = np.zeros_like(q)
        q[state, 3] = 2
        q[state + 1] = [1, 10, 4, 0]
        other[state + 1] = [8, 2, 1, 0]
        arrays = Mock(wraps=np)
        arrays.zeros.side_effect = [q, np.zeros(1)]
        arrays.zeros_like.return_value = other
        monkeypatch.setattr("agents.np", arrays)
        monkeypatch.setattr("agents.epsilon_greedy", Mock(side_effect=[3, 2]))
        cfg = Config(episodes=1, max_steps=1, alpha=0.25, gamma=0.5)
        # With actions fixed, seed 2 selects q for the Double Q update.
        train(algorithm, cfg, seed=2, size=3)
        assert other[state, 3] == 0
        return q[state, 3]

    return run


@pytest.mark.parametrize("algorithm", ["q_learning", "sarsa", "double_q_learning"])
def test_one_update_into_pit(one_step, algorithm):
    # Right enters the pit. Only the reward counts: 2 + 0.25 * (-10 - 2) = -1.
    assert one_step(algorithm, (1, 0)) == -1


@pytest.mark.parametrize("algorithm, expected", [
    ("q_learning", 2.5),        # -1 + 0.5 * 10 = 4, so 2 + 0.25 * (4 - 2) = 2.5
    ("sarsa", 1.75),            # -1 + 0.5 * 4 = 1, so 2 + 0.25 * (1 - 2) = 1.75
    ("double_q_learning", 1.5),  # -1 + 0.5 * 2 = 0, so 2 + 0.25 * (0 - 2) = 1.5
])
def test_one_update_at_step_limit(one_step, algorithm, expected):
    assert one_step(algorithm, (0, 0)) == expected
