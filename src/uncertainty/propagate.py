"""Propagation of uncertainty through a measurement model y = f(x1, ..., xn).

First-order (GUM) propagation uses a numerical Jacobian. Monte Carlo
propagation samples the inputs and needs no linearisation.
"""
from __future__ import annotations

import numpy as np


def _jacobian(f, x, rel_step=1e-6):
    x = np.asarray(x, float)
    grad = np.empty_like(x)
    for i in range(x.size):
        h = rel_step * max(abs(x[i]), 1.0)
        up, dn = x.copy(), x.copy()
        up[i] += h
        dn[i] -= h
        grad[i] = (f(*up) - f(*dn)) / (2 * h)
    return grad


def propagate_linear(f, values, uncertainties, correlation=None):
    """Return (y, u_y) by first-order propagation, with optional input correlation matrix."""
    x = np.asarray(values, float)
    u = np.asarray(uncertainties, float)
    c = np.eye(x.size) if correlation is None else np.asarray(correlation, float)
    grad = _jacobian(f, x)
    cov = c * np.outer(u, u)
    return float(f(*x)), float(np.sqrt(grad @ cov @ grad))


def propagate_monte_carlo(f, values, uncertainties, n=200_000, level=0.95, rng=None):
    """Return (mean, std, (low, high)) by sampling Gaussian inputs."""
    rng = np.random.default_rng(rng)
    x = np.asarray(values, float)
    u = np.asarray(uncertainties, float)
    samples = rng.normal(x, u, size=(n, x.size))
    y = f(*samples.T)
    tail = (1 - level) / 2
    return float(np.mean(y)), float(np.std(y, ddof=1)), tuple(np.quantile(y, [tail, 1 - tail]))


def budget(f, names, values, uncertainties):
    """Uncertainty budget: each input's sensitivity, contribution and share of variance."""
    x = np.asarray(values, float)
    u = np.asarray(uncertainties, float)
    grad = _jacobian(f, x)
    contrib = np.abs(grad) * u
    share = contrib**2 / np.sum(contrib**2)
    rows = [
        {"input": n, "value": v, "u": ui, "sensitivity": g, "contribution": c, "share": s}
        for n, v, ui, g, c, s in zip(names, x, u, grad, contrib, share)
    ]
    return rows, float(np.sqrt(np.sum(contrib**2)))
