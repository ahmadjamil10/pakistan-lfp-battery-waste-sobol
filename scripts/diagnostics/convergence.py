"""Is N = 2,048 enough? Sample-size convergence of the uncertainty band.

Runs the model at N = 512 to 4,096 with five seeds each, for Latin hypercube
and plain random sampling, and compares the summed P10-P90 band width.
Writes results/diagnostics/convergence.png. Takes about a minute.

    python scripts/diagnostics/convergence.py
"""
import _common  # noqa: F401  (sets the import path)

import matplotlib.pyplot as plt
import numpy as np

from lfp_waste import plotting as pl
from lfp_waste.results import convergence_study

df = convergence_study()
stats = df.groupby(["method", "n"]).band_width_kt.agg(["mean", "std"]).reset_index()

lhs = stats[stats.method == "lhs"].set_index("n")
drift = abs(lhs.loc[4096, "mean"] - lhs.loc[2048, "mean"]) / lhs.loc[2048, "mean"]
noise = lhs.loc[2048, "std"] / lhs.loc[2048, "mean"]
print(stats.round(1).to_string(index=False))
print(f"\n2,048 -> 4,096 drift in mean band width : {drift:.1%}")
print(f"seed-to-seed scatter at N = 2,048 (1 sd): {noise:.1%}")
print("converged: drift lies within seed scatter" if drift <= noise else
      "check: drift exceeds seed scatter")

fig, ax = plt.subplots(figsize=(8, 4.8))
for method, colour, label in (("lhs", pl.TEAL, "Latin hypercube"),
                              ("random", pl.ROSE, "Plain random")):
    s = stats[stats.method == method]
    ax.plot(s.n, s["mean"], "o-", c=colour, lw=2, label=f"{label}, mean of 5 seeds")
    ax.fill_between(s.n, s["mean"] - s["std"], s["mean"] + s["std"],
                    color=colour, alpha=0.18, lw=0)
ax.set_xscale("log", base=2)
ax.set_xticks(stats.n.unique())
ax.set_xticklabels([f"{n:,}" for n in stats.n.unique()])
ax.set_xlabel("Number of runs, N")
ax.set_ylabel("Summed P10–P90 band width (kt)")
ax.set_title(f"Convergence: drift 2,048→4,096 = {drift:.1%}, "
             f"seed scatter = {noise:.1%}", loc="left")
ax.legend()
fig.tight_layout()
fig.savefig(_common.out_path("convergence"))
print(f"-> {_common.out_path('convergence')}")
