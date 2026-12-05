import numpy as np
import pytest

from uncertainty import block_average, bootstrap_ci, budget, propagate_linear, propagate_monte_carlo


def conductivity(q, thickness, dt):
    """k = q L / dT, the model used in several tests."""
    return q * thickness / dt


def test_product_relative_errors_add_in_quadrature():
    y, u = propagate_linear(lambda a, b: a * b, [3.0, 5.0], [0.03, 0.1])
    assert y == pytest.approx(15.0)
    assert u / y == pytest.approx(np.hypot(0.01, 0.02), rel=1e-6)


def test_fully_correlated_sum_adds_linearly():
    _, u = propagate_linear(lambda a, b: a + b, [1.0, 2.0], [0.3, 0.4], correlation=[[1, 1], [1, 1]])
    assert u == pytest.approx(0.7, rel=1e-6)


def test_anticorrelated_difference_cancels():
    _, u = propagate_linear(lambda a, b: a + b, [1.0, 2.0], [0.4, 0.4], correlation=[[1, -1], [-1, 1]])
    assert u == pytest.approx(0.0, abs=1e-6)


def test_monte_carlo_agrees_with_linear_for_small_errors():
    f = conductivity
    vals, us = [12.0, 0.10, 15.0], [0.24, 0.001, 0.15]
    _, u_lin = propagate_linear(f, vals, us)
    _, u_mc, _ = propagate_monte_carlo(f, vals, us, rng=1)
    assert u_mc == pytest.approx(u_lin, rel=0.02)


def test_monte_carlo_reveals_bias_of_a_nonlinear_model():
    # E[1/x] > 1/E[x] for a wide positive input; linear propagation misses this.
    mean, _, _ = propagate_monte_carlo(lambda x: 1 / x, [1.0], [0.2], rng=2)
    assert mean > 1.03


def test_budget_shares_sum_to_one_and_rank_inputs():
    rows, u = budget(conductivity, ["q", "L", "dT"], [12.0, 0.10, 15.0], [0.24, 0.001, 0.15])
    assert sum(r["share"] for r in rows) == pytest.approx(1.0)
    assert max(rows, key=lambda r: r["share"])["input"] == "q"  # 2 % beats 1 % and 1 %
    assert u == pytest.approx(propagate_linear(conductivity, [12.0, 0.10, 15.0], [0.24, 0.001, 0.15])[1])


def test_bootstrap_interval_has_correct_coverage():
    rng = np.random.default_rng(3)
    hits = 0
    trials = 300
    for _ in range(trials):
        sample = rng.normal(10.0, 2.0, 40)
        _, (lo, hi) = bootstrap_ci(sample, n_resamples=2000, rng=rng)
        hits += lo <= 10.0 <= hi
    assert 0.90 <= hits / trials <= 0.98


def ar1(phi, n, rng):
    x = np.empty(n)
    x[0] = rng.normal() / np.sqrt(1 - phi**2)
    noise = rng.normal(size=n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + noise[i]
    return x


def test_block_average_recovers_correlated_error():
    phi, n = 0.9, 2**17
    x = ar1(phi, n, np.random.default_rng(4))
    _, se, _, errors = block_average(x)
    sigma = 1 / np.sqrt(1 - phi**2)
    true_se = sigma / np.sqrt(n) * np.sqrt((1 + phi) / (1 - phi))
    assert se == pytest.approx(true_se, rel=0.2)
    assert errors[0] < 0.35 * se  # the naive estimate is far too small


def test_block_average_on_independent_data_matches_naive():
    x = np.random.default_rng(5).normal(size=2**14)
    _, se, _, errors = block_average(x)
    assert se == pytest.approx(errors[0], rel=0.25)
