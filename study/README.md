# Simulation studies

Material for the preprint *When Do Standard Uncertainty Methods Fail? A Tested Python Toolkit and Simulation Study of Linear and Monte Carlo Propagation, Bootstrap Intervals and Block Averaging* (Munene, 2026).

```bash
pip install -e ".[dev]" scipy
python study/method_limits.py bootstrap     # coverage of bootstrap and t intervals (about 10 minutes)
python study/method_limits.py propagation   # linear versus Monte Carlo propagation
python study/method_limits.py blocks        # block averaging for AR(1) series
```

Each command writes a JSON file of results to this folder.
