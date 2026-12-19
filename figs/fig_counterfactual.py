# -*- coding: utf-8 -*-
"""Figure 4 — arisings with and without second-life diversion.

v2 (paper v3.4 figure pass): no title, larger fonts, no gridlines, sentence
case, axes "Year" and "End-of-life arisings (kt)", wider label and tick
padding, x tick labels at 45 degrees.
"""
# Run from anywhere: locate the repository root, import the model from there,
# and read/write out/ relative to it.
import os, sys, pathlib
_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
os.chdir(_ROOT)
os.makedirs("out/paper_figures", exist_ok=True)
import os
os.environ["FORGE_RUN"] = "0"
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import qmc
import forge2026 as fg

FS_LABEL, FS_TICK, FS_LEGEND = 18, 16, 14
PAD_LABEL, PAD_TICK = 16, 9

U = qmc.LatinHypercube(d=fg.N_DIM, seed=fg.SEED).random(fg.N_RUNS)
P = fg.transform(U)
W = fg.run_batch(P)
W_cf = fg.run_batch({**P, "divert": np.zeros_like(P["divert"])})
Y = fg.YEAR_AXIS
p90a = np.percentile(W, 90, axis=0)
live = Y[p90a > p90a.max() * 1e-3]
END = int(min(fg.HORIZON_END, live.max() + 5))

q10, q50, q90 = np.percentile(W, [10, 50, 90], axis=0)
d10, d50, d90 = np.percentile(W_cf, [10, 50, 90], axis=0)
fig, a = plt.subplots(figsize=(11.5, 6.6))
a.fill_between(Y, d10 / 1e3, d90 / 1e3, facecolor="none", edgecolor="#e34948",
               hatch="///", linewidth=0.0, alpha=.55, zorder=2)
a.fill_between(Y, q10 / 1e3, q90 / 1e3, color="#2a78d6", alpha=.20, zorder=1)
a.plot(Y, q50 / 1e3, c="#2a78d6", lw=1.4, zorder=3)
a.plot(Y, d50 / 1e3, c="#e34948", lw=1.4, ls="--", zorder=3)
a.set_xlim(fg.HORIZON_START, END)
a.set_xlabel("Year", fontsize=FS_LABEL, labelpad=PAD_LABEL)
a.set_ylabel("End-of-life arisings (kt)", fontsize=FS_LABEL, labelpad=PAD_LABEL)
a.tick_params(axis="both", labelsize=FS_TICK, pad=PAD_TICK)
plt.setp(a.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
a.grid(False)
a.legend(handles=[
    Patch(facecolor="#2a78d6", alpha=.3, label="With diversion, P10–P90"),
    Line2D([], [], c="#2a78d6", lw=1.4, label="With diversion, median"),
    Patch(facecolor="white", edgecolor="#e34948", hatch="///", label="No diversion, P10–P90"),
    Line2D([], [], c="#e34948", lw=1.4, ls="--", label="No diversion, median"),
], fontsize=FS_LEGEND, loc="upper right", framealpha=.94)
plt.tight_layout()
fig.savefig("out/paper_figures/figure4_counterfactual.png", dpi=600, bbox_inches="tight")
print("wrote out/paper_figures/figure4_counterfactual.png; mass rel diff",
      abs(W.sum() - W_cf.sum()) / W.sum())
