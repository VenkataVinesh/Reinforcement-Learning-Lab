"""Paired bootstrap interval for comparing two agents on the same seeds."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np


def _t_critical(df: int) -> float:
    """Two-sided 95% Student t value, using t = sqrt(df) * tan(x) where x has density cos(x)^(df - 1)."""
    x = np.linspace(0, np.pi / 2, 10_001)
    density = np.cos(x) ** (df - 1)
    mass = np.concatenate([[0], np.cumsum((density[1:] + density[:-1]) / 2)])
    return float(np.sqrt(df) * np.tan(np.interp(0.95, mass / mass[-1], x)))


def paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, resamples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Return (mean of a - b, low, high) for a 95% percentile interval, widened for few seeds.

    a[i] and b[i] must come from the same training seed. `seed` only drives the resampling.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("a and b must be 1-D arrays of the same length")
    if len(a) < 2:
        raise ValueError("need at least 2 matched seeds")
    diff = a - b
    mean, n = diff.mean(), len(diff)
    rng = np.random.default_rng(seed)
    picks = rng.integers(n, size=(resamples, n))
    ends = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    # Plain percentiles are too narrow for few seeds, so stretch them around the mean by the Student t / normal ratio.
    # This is an approximation, not an exact t interval. Its coverage is only tested on normal differences.
    widen = _t_critical(n - 1) / NormalDist().inv_cdf(0.975) * (n / (n - 1)) ** 0.5
    low, high = mean + widen * (ends - mean)
    return float(mean), float(low), float(high)
