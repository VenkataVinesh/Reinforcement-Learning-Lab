"""All arrays here are synthetic."""
import numpy as np
import pytest

from stats import paired_bootstrap_ci
from train import print_paired_differences


def test_identical_inputs_give_zero():
    a = np.array([2.1, 2.5, 2.3, 2.8])
    assert paired_bootstrap_ci(a, a.copy()) == (0.0, 0.0, 0.0)


def test_constant_shift_has_zero_width_despite_seed_spread():
    b = np.array([0.0, 10.0, -5.0, 40.0])
    assert paired_bootstrap_ci(b + 2, b) == (2.0, 2.0, 2.0)


def test_interval_brackets_mean_and_flips_with_argument_order():
    a, b = np.array([1.0, 2.0, 3.0, 6.0]), np.zeros(4)
    mean, low, high = paired_bootstrap_ci(a, b)
    assert mean == 3.0
    # Of the 256 equally likely resamples, the 2.5% and 97.5% points have means 1.5 and 5.0.
    # Widening for 4 seeds: 3.1824 / 1.9600 * sqrt(4 / 3) = 1.8749, applied to -1.5 and +2.0.
    assert (low, high) == pytest.approx((0.1876, 6.7498), abs=1e-3)
    assert paired_bootstrap_ci(b, a) == pytest.approx((-mean, -high, -low))


def test_symmetric_differences_include_zero():
    _, low, high = paired_bootstrap_ci([1.0, -1.0, 2.0, -2.0], np.zeros(4))
    assert low < 0 < high


def test_same_bootstrap_seed_gives_same_interval():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=10), rng.normal(size=10)
    assert paired_bootstrap_ci(a, b) == paired_bootstrap_ci(a, b)


def test_report_pairs_seeds_and_states_whether_zero_is_included(capsys):
    print_paired_differences({"x": [1.0, 2.0], "y": [1.0, 2.0], "z": [0.5, 1.5]})
    out = capsys.readouterr().out
    assert "x - y\n  per seed: +0.000 +0.000\n  mean +0.000, 95% interval [+0.000, +0.000], includes zero" in out
    assert "x - z\n  per seed: +0.500 +0.500\n  mean +0.500, 95% interval [+0.500, +0.500], excludes zero" in out


def test_report_handles_a_single_seed(capsys):
    print_paired_differences({"x": [1.0], "y": [2.0]})
    assert "interval needs at least 2 seeds" in capsys.readouterr().out


@pytest.mark.parametrize("a, b", [([1.0, 2.0], [1.0]), ([1.0], [1.0]), ([], [])])
def test_unmatched_or_too_few_seeds_rejected(a, b):
    with pytest.raises(ValueError):
        paired_bootstrap_ci(a, b)
