"""Paired bootstrap interval for comparing two agents on the same seeds."""
from __future__ import annotations

import numpy as np


def paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, resamples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Return (mean of a - b, low, high) for a 95% percentile interval.

    a[i] and b[i] must come from the same training seed. `seed` only drives the resampling.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("a and b must be 1-D arrays of the same length")
    if len(a) < 2:
        raise ValueError("need at least 2 matched seeds")
    diff = a - b
    rng = np.random.default_rng(seed)
    picks = rng.integers(len(diff), size=(resamples, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)
