# Measurement Uncertainty Toolkit

[![tests](https://github.com/dr-davismunene/measurement-uncertainty-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/dr-davismunene/measurement-uncertainty-toolkit/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24863464.svg)](https://doi.org/10.5281/zenodo.24863464)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Code style: ruff](https://img.shields.io/badge/lint-ruff-informational)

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

## Installation

```bash
git clone https://github.com/dr-davismunene/measurement-uncertainty-toolkit.git
cd measurement-uncertainty-toolkit
pip install -e ".[dev]"      # package plus test and plotting tools
```

## Run it

```bash
pytest -q                     # run the test suite
ruff check .                  # lint
python examples/demo.py       # regenerate the figure in docs/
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

## Project structure

```
measurement-uncertainty-toolkit/
├── src/uncertainty/propagate.py   linear and Monte Carlo propagation, budgets
├── src/uncertainty/resample.py    bootstrap intervals and block averaging
├── tests/test_uncertainty.py      analytic, coverage and correlated-series checks
├── examples/demo.py               regenerates docs/uncertainty_demo.png
├── docs/uncertainty_demo.png
└── .github/workflows/             runs lint and tests on every push
```

## Scope and limitations

- Monte Carlo propagation samples independent Gaussian inputs; correlated or non-Gaussian inputs need the linear method or a custom sampler.
- The percentile bootstrap can under-cover for very small or strongly skewed samples.
- Block averaging needs a series several hundred correlation times long for a stable plateau.

## Citation

If this code helps your work, please cite it using the metadata in [`CITATION.cff`](CITATION.cff), or use GitHub's **Cite this repository** button.

## Author

Dr. Davis Munene, PhD Physicist and Computational Researcher
[Portfolio](https://dr-davismunene.github.io) · [LinkedIn](https://www.linkedin.com/in/dr-davis-munene-449544447/)

Licence: MIT
