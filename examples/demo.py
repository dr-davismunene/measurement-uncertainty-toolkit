"""Produce docs/uncertainty_demo.png: an uncertainty budget and a block-averaging plateau."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uncertainty import block_average, budget

# Thermal conductivity from a steady heat-flow measurement: k = q L / dT
names = ["heat flux q", "thickness L", "temperature drop ΔT"]
rows, u_k = budget(lambda q, thickness, dt: q * thickness / dt, names, [12.0, 0.10, 15.0], [0.24, 0.001, 0.15])
k = 12.0 * 0.10 / 15.0

rng = np.random.default_rng(0)
phi, n = 0.95, 2**16
x = np.empty(n)
x[0] = 0.0
noise = rng.normal(size=n)
for i in range(1, n):
    x[i] = phi * x[i - 1] + noise[i]
mean, se, sizes, errors = block_average(x)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
shares = [r["share"] * 100 for r in rows]
ax1.barh(names, shares, color="#2f5fb3")
for i, s in enumerate(shares):
    ax1.text(s + 1, i, f"{s:.0f} %", va="center")
ax1.set(xlim=(0, 100), xlabel="share of variance (%)", title=f"Budget: k = {k:.3f} ± {u_k:.3f} W/(m K)")
ax1.invert_yaxis()

ax2.semilogx(sizes, errors, "o-", color="#2f5fb3", base=2)
ax2.axhline(se, color="#d1772e", ls="--", label=f"plateau, SE = {se:.3f}")
ax2.axhline(errors[0], color="grey", ls=":", label=f"naive σ/√N = {errors[0]:.3f}")
ax2.set(xlabel="block size", ylabel="standard error of mean", title="Block averaging of a correlated series")
ax2.legend(fontsize=8)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "docs" / "uncertainty_demo.png"
fig.savefig(out, dpi=130)
print("saved", out)
