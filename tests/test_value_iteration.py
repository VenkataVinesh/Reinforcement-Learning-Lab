from itertools import product

import numpy as np
import pytest

from agents import Config, train
from optimality_gap import ALGORITHMS, main, start_gaps
from value_iteration import policy_values, value_iteration

UP, DOWN, LEFT, RIGHT = range(4)


def test_solver_matches_3x3_grid_worked_by_hand():
    # Pit at (1,1), goal at (2,2), gamma 0.5. Moving back from the goal along the edge:
    # 10, then -1 + 0.5 * 10 = 4, then -1 + 0.5 * 4 = 1, then -1 + 0.5 * 1 = -0.5.
    values, q = value_iteration(gamma=0.5, size=3)
    expected = [
        [-0.5, 1, 4],
        [1, 0, 10],
        [4, 10, 0],
    ]
    np.testing.assert_allclose(values.reshape(3, 3), expected, atol=1e-9)
    # From (0,1): up stays put, down is the pit, left is the start, right is (0,2).
    np.testing.assert_allclose(q[1], [-0.5, -10, -1.25, 1], atol=1e-9)


def test_policy_that_never_leaves_the_start():
    # -1 on every step forever: -1 / (1 - 0.5) = -2.
    values = policy_values(np.full(9, UP), gamma=0.5, size=3)
    assert values[0] == pytest.approx(-2)


def test_no_3x3_policy_beats_the_optimum():
    gamma = Config().gamma
    optimum, _ = value_iteration(gamma, size=3)
    best = np.full(9, -np.inf)
    # Every deterministic policy. Actions in the pit (4) and goal (8) do not matter.
    for a in product(range(4), repeat=7):
        policy = np.array([*a[:4], UP, *a[4:], UP])
        best = np.maximum(best, policy_values(policy, gamma, size=3))
    assert np.all(best <= optimum + 1e-9)
    np.testing.assert_allclose(best, optimum, atol=1e-9)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("episodes", [20, 300])
def test_no_learned_policy_beats_the_optimum(algorithm, episodes):
    cfg = Config(episodes=episodes)
    optimum, _ = value_iteration(cfg.gamma)
    for seed in range(3):
        q, _ = train(algorithm, cfg, seed=seed)
        assert np.all(policy_values(q.argmax(axis=1), cfg.gamma) <= optimum + 1e-9)


def test_gap_is_positive_for_an_untrained_agent():
    # An all-zero Q-table always picks up, which loops at the start: -1 / (1 - gamma).
    cfg = Config(episodes=0)
    optimum = value_iteration(cfg.gamma)[0][0]
    gaps = start_gaps("q_learning", cfg, range(2))
    np.testing.assert_allclose(gaps, optimum + 1 / (1 - cfg.gamma))


def test_report_covers_every_agent_and_explains_sarsa(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["optimality_gap.py", "--seeds", "2", "--episodes", "0"])
    main()
    out = capsys.readouterr().out
    optimum = value_iteration(Config().gamma)[0][0]
    gap = f"{optimum + 1 / (1 - Config().gamma):.4f}"
    assert "simulated" in out
    assert f"optimal discounted return from the start: {optimum:.4f}" in out
    for algorithm in ALGORITHMS:
        assert f"{algorithm:<17} {gap} {gap}\n" in out
    assert "a SARSA gap is not automatically a bug" in out


@pytest.mark.parametrize("tol", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_tolerance_rejected_before_iteration(monkeypatch, tol):
    def unexpected_setup(size):
        pytest.fail("Invalid tolerance reached solver setup")

    monkeypatch.setattr("value_iteration.transition_tables", unexpected_setup)
    with pytest.raises(ValueError, match="tol must be positive and finite"):
        value_iteration(gamma=0.5, tol=tol)


@pytest.mark.parametrize("gamma", [-0.1, 1.0, 1.1, np.nan, np.inf, -np.inf])
def test_invalid_gamma_rejected(gamma):
    with pytest.raises(ValueError, match="gamma"):
        value_iteration(gamma=gamma)
    with pytest.raises(ValueError, match="gamma"):
        policy_values(np.zeros(25, dtype=int), gamma=gamma)
