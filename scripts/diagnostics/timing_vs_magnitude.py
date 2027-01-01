"""Are timing and magnitude independent? Peak year against total mass, per run.

Reads results/run_metrics.parquet (run scripts/run_model.py first) and writes
results/diagnostics/timing_vs_magnitude.png.

    python scripts/diagnostics/timing_vs_magnitude.py
"""
import _common  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lfp_waste import plotting as pl

m = pd.read_parquet(_common.ROOT / "results" / "run_metrics.parquet")
year, mass = m.peak_year.to_numpy(float), m.total_kt.to_numpy()
r = np.corrcoef(year, mass)[0, 1]
print(f"correlation(peak year, total mass) = {r:+.3f}")

fig = plt.figure(figsize=(9, 7))
gs = fig.add_gridspec(2, 2, width_ratios=[4, 1.1], height_ratios=[1.1, 4],
                      hspace=0.05, wspace=0.05)
ax = fig.add_subplot(gs[1, 0])
top = fig.add_subplot(gs[0, 0], sharex=ax)
side = fig.add_subplot(gs[1, 1], sharey=ax)

hb = ax.hexbin(year, mass, gridsize=28, cmap=pl.SEQUENTIAL, mincnt=1, linewidths=0)
ax.set_xlabel("Peak year (timing)")
ax.set_ylabel("Total end-of-life mass, kt (magnitude)")
ax.text(0.98, 0.96, f"correlation = {r:+.2f}", transform=ax.transAxes,
        ha="right", va="top", fontsize=11)
bins = np.arange(year.min() - 0.5, year.max() + 1.5)
top.hist(year, bins=bins, color=pl.TEAL, alpha=0.85)
top.tick_params(labelbottom=False)
top.set_ylabel("Runs")
top.set_title("Timing and magnitude, one point per run", loc="left")
side.hist(mass, bins=40, orientation="horizontal", color=pl.BLUE, alpha=0.85)
side.tick_params(labelleft=False)
side.set_xlabel("Runs")
fig.colorbar(hb, ax=side, fraction=0.12, pad=0.3, label="Runs per cell")
fig.savefig(_common.out_path("timing_vs_magnitude"))
print(f"-> {_common.out_path('timing_vs_magnitude')}")
