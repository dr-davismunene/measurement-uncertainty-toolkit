"""Uncertainty from data: bootstrap intervals and block averaging for correlated series."""
from __future__ import annotations

import numpy as np


def bootstrap_ci(data, statistic=np.mean, n_resamples=5000, level=0.95, rng=None):
    """Percentile bootstrap interval for ``statistic`` of independent data."""
    rng = np.random.default_rng(rng)
    data = np.asarray(data)
    idx = rng.integers(0, data.size, size=(n_resamples, data.size))
    stats = np.apply_along_axis(statistic, 1, data[idx]) if statistic is not np.mean else data[idx].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(stats, [tail, 1 - tail])
    return float(statistic(data)), (float(low), float(high))


def block_average(series, min_blocks=16):
    """Standard error of the mean of a time-correlated series by block averaging.

    The naive error sigma/sqrt(N) is too small when samples are correlated, as
    in molecular dynamics trajectories. Averaging over blocks longer than the
    correlation time gives nearly independent block means. The estimate rises
    with block size and then levels off; the plateau is the reported error.

    Returns (mean, standard_error, block_sizes, errors_by_block_size).
    """
    x = np.asarray(series, float)
    sizes, errors = [], []
    size = 1
    while x.size // size >= min_blocks:
        nb = x.size // size
        means = x[: nb * size].reshape(nb, size).mean(axis=1)
        sizes.append(size)
        errors.append(means.std(ddof=1) / np.sqrt(nb))
        size *= 2
    errors = np.array(errors)
    sizes = np.array(sizes)
    # Plateau: from the first block size where the estimate stops rising (< 5 % growth),
    # average the estimates, weighting each by its number of blocks because estimates
    # from few large blocks are noisier.
    growth = errors[1:] / errors[:-1]
    flat = np.nonzero(growth < 1.05)[0]
    start = int(flat[0]) if flat.size else len(errors) - 1
    weights = x.size // sizes[start:]
    plateau = float(np.average(errors[start:], weights=weights))
    return float(x.mean()), plateau, sizes, errors
