"""Simulation studies of when standard uncertainty methods hold.

Reproduces the results of the accompanying paper:

    python study/method_limits.py bootstrap     # coverage of bootstrap and t intervals
    python study/method_limits.py propagation   # linear versus Monte Carlo propagation
    python study/method_limits.py blocks        # block averaging for AR(1) series

Results are written as JSON next to this script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uncertainty import block_average, bootstrap_ci, propagate_linear, propagate_monte_carlo  # noqa: E402


def bootstrap_study(trials: int = 1000) -> dict:
    rng = np.random.default_rng(2026)
    distributions = {
        "normal": (lambda n: rng.normal(10, 2, n), 10.0),
        "exponential": (lambda n: rng.exponential(1.0, n), 1.0),
        "lognormal": (lambda n: rng.lognormal(0, 1, n), float(np.exp(0.5))),
    }
    out = {}
    for name, (draw, mu) in distributions.items():
        for n in (5, 10, 20, 40, 100):
            hits_boot = hits_t = 0
            widths_boot, widths_t = [], []
            for _ in range(trials):
                x = draw(n)
                _, (lo, hi) = bootstrap_ci(x, n_resamples=2000, rng=rng)
                hits_boot += lo <= mu <= hi
                widths_boot.append(hi - lo)
                half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
                hits_t += x.mean() - half <= mu <= x.mean() + half
                widths_t.append(2 * half)
            out[f"{name}_{n}"] = {
                "boot": hits_boot / trials,
                "t": hits_t / trials,
                "width_ratio": float(np.mean(widths_boot) / np.mean(widths_t)),
            }
            print(name, n, out[f"{name}_{n}"])
    return out


def propagation_study() -> dict:
    models = {
        "1/x": lambda x: 1 / x,
        "x^2": lambda x: x**2,
        "exp(x)": np.exp,
        "sqrt(x)": lambda x: np.sqrt(np.abs(x)),
    }
    out = {}
    for name, f in models.items():
        for u in (0.01, 0.05, 0.10, 0.20, 0.30):
            y, u_lin = propagate_linear(f, [1.0], [u])
            mean, sd, (lo, hi) = propagate_monte_carlo(f, [1.0], [u], n=400_000, rng=7)
            samples = f(np.random.default_rng(8).normal(1.0, u, 400_000))
            coverage = float(np.mean((samples >= y - 1.96 * u_lin) & (samples <= y + 1.96 * u_lin)))
            out[f"{name}_{u}"] = {
                "y": y,
                "u_lin": u_lin,
                "mean": mean,
                "sd": sd,
                "lo": float(lo),
                "hi": float(hi),
                "coverage": coverage,
            }
            print(name, u, out[f"{name}_{u}"])
    return out


def ar1(phi: float, n: int, rng) -> np.ndarray:
    x = lfilter([1.0], [1.0, -phi], rng.normal(size=n))
    return x + rng.normal() / np.sqrt(1 - phi**2) * phi ** np.arange(1, n + 1)


def block_study(replicates: int = 200) -> dict:
    rng = np.random.default_rng(11)
    out = {}
    for phi in (0.0, 0.5, 0.9, 0.99):
        for n in (2**12, 2**14, 2**16):
            g = (1 + phi) / (1 - phi)
            true_se = np.sqrt(g / (n * (1 - phi**2)))
            ratio_block, ratio_naive, cover_block, cover_naive = [], [], 0, 0
            for _ in range(replicates):
                mean, se, _, errors = block_average(ar1(phi, n, rng))
                ratio_block.append(se / true_se)
                ratio_naive.append(errors[0] / true_se)
                cover_block += abs(mean) <= 1.96 * se
                cover_naive += abs(mean) <= 1.96 * errors[0]
            out[f"{phi}_{n}"] = {
                "effective_samples": n / g,
                "block_ratio_mean": float(np.mean(ratio_block)),
                "block_ratio_sd": float(np.std(ratio_block)),
                "naive_ratio": float(np.mean(ratio_naive)),
                "coverage_block": cover_block / replicates,
                "coverage_naive": cover_naive / replicates,
            }
            print(phi, n, out[f"{phi}_{n}"])
    return out


def main(argv):
    studies = {"bootstrap": bootstrap_study, "propagation": propagation_study, "blocks": block_study}
    mode = argv[1] if len(argv) > 1 else ""
    if mode not in studies:
        print(__doc__)
        return 2
    (ROOT / "study" / f"{mode}.json").write_text(json.dumps(studies[mode](), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
