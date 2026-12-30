"""Tests for all-states policy optimality on the simulated GridWorld."""
import numpy as np
import pytest

from agents import Config
from optimality_gap import start_gaps
from policy_all_states import ALGORITHMS, evaluate_algorithm, evaluate_policy, main, non_terminal_states
from value_iteration import value_iteration

UP, DOWN, LEFT, RIGHT = range(4)


def test_handmade_3x3_policy_with_known_share():
    # 3x3 grid, pit at (1,1), goal at (2,2), gamma 0.5.
    # Start (0,0) takes the optimal bottom edge, so start_optimal is True,
    # while (0,1) detours LEFT to (0,0) instead of going RIGHT to (0,2).
    policy = np.array([
        DOWN, LEFT, DOWN,
        DOWN, UP,   DOWN,
        RIGHT, RIGHT, UP,
    ])
    report = evaluate_policy(policy, gamma=0.5, size=3)
    assert report.optimal_count == 6
    assert report.total_non_terminal == 7
    assert report.share == pytest.approx(6 / 7)
    assert report.start_optimal is True
    # At (0,1): V* = 1.0, V_pi = -1 + 0.5 * (-0.5) = -1.25, so gap = 2.25.
    assert report.worst_gap == pytest.approx(2.25)


def test_tied_best_actions_both_count_as_optimal():
    # From (0,0) on a 3x3 grid, DOWN and RIGHT tie for the optimal value.
    _, q_star = value_iteration(gamma=0.5, size=3)
    assert q_star[0, DOWN] == pytest.approx(q_star[0, RIGHT])
    assert int(np.argmax(q_star[0])) == DOWN

    via_down = np.array([
        DOWN, RIGHT, DOWN,
        DOWN, UP,    DOWN,
        RIGHT, RIGHT, UP,
    ])
    via_right = via_down.copy()
    via_right[0] = RIGHT

    for policy in (via_down, via_right):
        report = evaluate_policy(policy, gamma=0.5, size=3)
        assert report.optimal_count == 7
        assert report.total_non_terminal == 7
        assert report.share == 1.0
        assert report.start_optimal is True
        assert report.worst_gap == 0.0


def test_policy_that_loops_forever_returns_defined_result():
    # Every non-terminal state loops against a wall forever: V_pi = -1 / (1 - 0.5) = -2.
    # (2,1) uses DOWN instead of UP because UP from (2,1) enters the pit at (1,1).
    all_loop = np.array([
        UP, UP,   UP,
        UP, UP,   UP,
        UP, DOWN, UP,
    ])
    report = evaluate_policy(all_loop, gamma=0.5, size=3)
    assert report.optimal_count == 0
    assert report.total_non_terminal == 7
    assert report.share == 0.0
    assert report.start_optimal is False
    # Adjacent-to-goal states have V* = 10, so worst gap is 10 - (-2) = 12.
    assert report.worst_gap == pytest.approx(12.0)

    # Two-cell loop (0,0) <-> (0,1); all other 5 non-terminal states reach the goal optimally.
    two_cell_loop = np.array([
        RIGHT, LEFT, DOWN,
        DOWN,  UP,   DOWN,
        RIGHT, RIGHT, UP,
    ])
    loop_report = evaluate_policy(two_cell_loop, gamma=0.5, size=3)
    assert loop_report.optimal_count == 5
    assert loop_report.total_non_terminal == 7
    assert loop_report.share == pytest.approx(5 / 7)
    assert loop_report.start_optimal is False


def test_terminal_actions_do_not_affect_share():
    base = np.array([
        RIGHT, RIGHT, DOWN,
        DOWN,  UP,    DOWN,
        RIGHT, RIGHT, UP,
    ])
    for pit_action in range(4):
        for goal_action in range(4):
            policy = base.copy()
            policy[4] = pit_action
            policy[8] = goal_action
            report = evaluate_policy(policy, gamma=0.5, size=3)
            assert report.optimal_count == 7
            assert report.total_non_terminal == 7
            assert report.share == 1.0


def test_untrained_agent_loops_and_gets_zero_share():
    cfg = Config(episodes=0)
    reports = evaluate_algorithm("q_learning", cfg, range(2))
    expected_worst_gap = 10.0 + 1.0 / (1.0 - cfg.gamma)
    for report in reports:
        assert report.optimal_count == 0
        assert report.total_non_terminal == 23
        assert report.share == 0.0
        assert report.start_optimal is False
        assert report.worst_gap == pytest.approx(expected_worst_gap)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_start_optimal_matches_optimality_gap(algorithm):
    cfg = Config(episodes=50)
    seeds = range(2)
    reports = evaluate_algorithm(algorithm, cfg, seeds)
    gaps = start_gaps(algorithm, cfg, seeds)
    assert [r.start_optimal for r in reports] == [bool(g == 0.0) for g in gaps]


def test_cli_writes_results_file_and_mentions_simulated(monkeypatch, capsys, tmp_path):
    out_file = tmp_path / "results.txt"
    monkeypatch.setattr(
        "sys.argv",
        ["policy_all_states.py", "--seeds", "2", "--episodes", "0", "--output", str(out_file)],
    )
    main()
    stdout = capsys.readouterr().out
    saved = out_file.read_text(encoding="utf-8")

    assert stdout == f"{saved}saved {out_file}\n"
    assert "simulated 5x5 GridWorld (23 non-terminal states)" in saved
    for algorithm in ALGORITHMS:
        assert f"{algorithm:<17} 0/23 0/23\n" in saved
        assert f"{algorithm:<17} 0.0000 0.0000\n" in saved
    assert "not automatically a bug" in saved


def test_invalid_inputs_rejected():
    valid = np.zeros(9, dtype=int)
    with pytest.raises(ValueError, match="size"):
        non_terminal_states(size=1)
    with pytest.raises(ValueError, match="size"):
        evaluate_policy(np.zeros(1, dtype=int), gamma=0.5, size=1)
    with pytest.raises(ValueError, match="length"):
        evaluate_policy(np.zeros(8, dtype=int), gamma=0.5, size=3)
    with pytest.raises(ValueError, match="integer"):
        evaluate_policy(np.zeros(9, dtype=float), gamma=0.5, size=3)
    with pytest.raises(ValueError, match="valid action"):
        bad = valid.copy()
        bad[0] = 4
        evaluate_policy(bad, gamma=0.5, size=3)
    with pytest.raises(ValueError, match="tol"):
        evaluate_policy(valid, gamma=0.5, size=3, tol=-1e-9)
    with pytest.raises(ValueError, match="gamma"):
        evaluate_policy(valid, gamma=1.0, size=3)
