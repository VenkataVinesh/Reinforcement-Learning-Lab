"""The solver must solve the same simulated GridWorld that the agents play."""
import pytest

from agents import Config
from gridworld import GridWorld
from value_iteration import transition_tables, value_iteration


def played_steps():
    """{(state, action): (next state, reward, done)} for every non-terminal state.

    Plays from reset() with step() only, as the agents do, and never sets env.state.
    GridWorld is deterministic, so one step per pair gives the exact transition.
    """
    env = GridWorld()
    paths = {env.reset(): []}
    queue = list(paths)
    steps = {}
    for state in queue:
        for action in env.action_space:
            current = env.reset()
            for previous in paths[state]:
                current, _, _ = env.step(previous)
            assert current == state
            next_state, reward, done = steps[state, action] = env.step(action)
            if not done and next_state not in paths:
                paths[next_state] = [*paths[state], action]
                queue.append(next_state)
    return steps


def test_every_non_terminal_transition_matches_step():
    next_state, reward, done = transition_tables()
    env = GridWorld()
    assert next_state.shape == reward.shape == done.shape == (env.num_states, len(env.action_space))

    steps = played_steps()
    terminal = {env.state_to_index(env.goal), env.state_to_index(env.pit)}
    assert {state for state, _ in steps} == set(range(env.num_states)) - terminal
    solver = {pair: (next_state[pair], reward[pair], done[pair]) for pair in steps}
    assert solver == steps


def test_optimal_q_values_follow_from_played_steps():
    # Catches a change made inside value_iteration after the tables are built.
    gamma = Config().gamma
    values, q = value_iteration(gamma)
    expected = {
        pair: reward + (0.0 if done else gamma * values[next_state])
        for pair, (next_state, reward, done) in played_steps().items()
    }
    assert {pair: q[pair] for pair in expected} == pytest.approx(expected, abs=1e-9)
