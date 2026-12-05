# Measurement Uncertainty Toolkit

![tests](https://github.com/dr-davismunene/measurement-uncertainty-toolkit/actions/workflows/tests.yml/badge.svg)

Small, tested tools for stating how far a measured or simulated value can be trusted: first-order and Monte Carlo propagation, uncertainty budgets, bootstrap intervals, and block averaging for time-correlated data.

**Origin.** This is an open reference implementation of the uncertainty methods I used in my doctoral research at the University of Nairobi (2021–2025), where block averaging and bootstrap estimates gave every reported value an error budget, and in the laboratory teaching I led there (2020–2023), where I revised two lab manuals to add uncertainty analysis. The code here was written in 2026 as a clean, tested version.

![Uncertainty budget and block averaging](docs/uncertainty_demo.png)

## Tools

| Function | Use |
|---|---|
| `propagate_linear(f, values, u, correlation)` | First-order (GUM) propagation through any model, with optional correlated inputs |
| `propagate_monte_carlo(f, values, u)` | Sampling-based propagation; reveals bias and asymmetry that linearisation misses |
| `budget(f, names, values, u)` | Sensitivity, contribution and share of variance for each input |
| `bootstrap_ci(data, statistic)` | Percentile bootstrap confidence interval |
| `block_average(series)` | Standard error of the mean for correlated series such as molecular dynamics trajectories |

## What the tests check

| Test | Expectation |
|---|---|
| Product rule | Relative uncertainties add in quadrature |
| Correlation | Fully correlated inputs add linearly; anticorrelated ones cancel |
| Monte Carlo versus linear | Agree within 2 % when uncertainties are small |
| Nonlinear bias | Monte Carlo detects `E[1/x] > 1/E[x]` |
| Budget | Shares sum to one and rank the dominant input first |
| Bootstrap | 95 % intervals cover the true mean in 90–98 % of 300 trials |
| Block averaging | Recovers the known standard error of an AR(1) series within 20 %; the naive estimate is shown to be several times too small |

## Run it

```bash
pip install -r requirements.txt
pytest -q
PYTHONPATH=src python examples/demo.py     # regenerate docs/uncertainty_demo.png
```

## Example

```python
from uncertainty import budget

# thermal conductivity from steady heat flow: k = q L / dT
rows, u_k = budget(lambda q, L, dT: q * L / dT,
                   ["q", "L", "dT"], [12.0, 0.10, 15.0], [0.24, 0.001, 0.15])
for r in rows:
    print(f"{r['input']:>3}: {100 * r['share']:.0f} % of variance")
```

## Author

Dr. Davis Munene, PhD Physicist and Computational Researcher
[Portfolio](https://dr-davismunene.github.io) · [LinkedIn](https://www.linkedin.com/in/dr-davis-munene-449544447/)

Licence: MIT
