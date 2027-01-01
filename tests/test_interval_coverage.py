"""Does the 95% paired interval contain the true mean difference about 95% of the time?

All scores here are simulated from normal distributions with a known mean difference.
None of them come from trained agents, so this checks the interval, not the agents.
Coverage for skewed or otherwise non-normal differences is not checked and may be lower.
"""
import numpy as np
import pytest

from stats import _t_critical, paired_bootstrap_ci

TRAINING_SEEDS = 10  # the default of `python train.py`
SIMULATIONS = 2_000
STATED_LEVEL = 0.95
# Hits are binomial, so the measured coverage has standard error sqrt(p(1 - p) / simulations).
# Three standard errors is about 1.5 percentage points here.
TOLERANCE = 3 * (STATED_LEVEL * (1 - STATED_LEVEL) / SIMULATIONS) ** 0.5


def simulated_pair(rng, true_difference):
    shared = rng.normal(2.5, 0.1, TRAINING_SEEDS)
    a = shared + true_difference + rng.normal(0, 0.15, TRAINING_SEEDS)
    b = shared + rng.normal(0, 0.15, TRAINING_SEEDS)
    return a, b


def test_coverage_on_simulated_scores_matches_the_stated_level():
    rng = np.random.default_rng(242)
    true_difference = 0.15
    hits = 0
    for _ in range(SIMULATIONS):
        _, low, high = paired_bootstrap_ci(*simulated_pair(rng, true_difference))
        hits += low <= true_difference <= high
    coverage = hits / SIMULATIONS
    print(f"measured coverage {coverage:.4f}, tolerance {TOLERANCE:.4f}")
    assert abs(coverage - STATED_LEVEL) <= TOLERANCE, f"measured coverage {coverage:.4f}"


def test_small_example_matches_hand_computed_interval():
    # Nine differences of 0 and one of 10: a resampled mean equals the number of times the 10 is
    # picked, which is Binomial(10, 0.1).
    # 2.5th percentile: P(count = 0) = 0.349, so it is 0.
    # 97.5th percentile: P(count >= 3) = 0.0702 and P(count >= 4) = 0.0128, so it is 3.
    # Widening: t(9 df) / z * sqrt(10 / 9) = 2.2622 / 1.9600 * 1.0541 = 1.2166.
    # Around the mean of 1: low = 1 - 1.2166 * 1 and high = 1 + 1.2166 * 2.
    a = np.array([10.0] + [0.0] * 9)
    assert paired_bootstrap_ci(a, np.zeros(10)) == pytest.approx((1.0, -0.2166, 3.4332), abs=1e-3)


@pytest.mark.parametrize("df, table_value", [(1, 12.706), (2, 4.303), (9, 2.262), (30, 2.042)])
def test_t_critical_matches_printed_tables(df, table_value):
    assert _t_critical(df) == pytest.approx(table_value, abs=1e-3)


def test_swapping_agents_only_flips_the_sign():
    rng = np.random.default_rng(7)
    for _ in range(20):
        a, b = simulated_pair(rng, 0.15)
        mean, low, high = paired_bootstrap_ci(a, b)
        assert paired_bootstrap_ci(b, a) == pytest.approx((-mean, -high, -low))
