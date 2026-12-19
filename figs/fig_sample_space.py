# -*- coding: utf-8 -*-
"""Figure 2 — sample space: jittered total imports, residential inside.

v2 (paper v3.4 figure pass): no title, larger axis labels, ticks and legend,
sentence case throughout, axes labelled "Year" and "Mass (kt)".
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
from scipy.stats import qmc
import forge2026 as fg

FS_LABEL, FS_TICK, FS_LEGEND = 18, 16, 14

N_SHOW, OBS_END = 150, 2025
U = qmc.LatinHypercube(d=fg.N_DIM, seed=fg.SEED).random(fg.N_RUNS)
P = fg.transform(U)
Y = fg.COHORT_YEARS.astype(float)

tot = fg.total_low + P["p"][:, None] * (fg.total_high - fg.total_low)
share = fg.share_low + P["q"][:, None] * (fg.share_high - fg.share_low)
M0 = tot * share
jit = 2.0 * (np.modf(P["p"][:, None] * fg._JIT_PRIMES[None, :])[0] - 0.5)
jit -= (M0 * jit).sum(axis=1, keepdims=True) / M0.sum(axis=1, keepdims=True)
f = 1.0 + P["m_jitter_sd"][:, None] * jit
TOT = tot * f / 1e3
RES = fg.cohort_mass(P) / 1e3
assert np.allclose(RES, TOT * share, atol=1e-9)

lo_t, hi_t = fg.total_low / 1e3, fg.total_high / 1e3
obs, fc = Y <= OBS_END, Y >= OBS_END
fig, ax = plt.subplots(figsize=(11.5, 6.9))
rng = np.random.default_rng(11)
idx = rng.choice(fg.N_RUNS, N_SHOW, replace=False)
for i in idx:
    ax.plot(Y, TOT[i], lw=.55, c="#7a7873", alpha=.32, zorder=2)
for i in idx:
    ax.plot(Y, RES[i], lw=.55, c="#3b86d1", alpha=.34, zorder=3)
for arr in (lo_t, hi_t):
    ax.plot(Y[obs], arr[obs], c="black", lw=2.1, zorder=6)
    ax.plot(Y[fc], arr[fc], c="black", lw=2.1, ls="--", zorder=6)
ax.plot(Y, np.median(RES, axis=0), c="#1f4e79", lw=1.3, zorder=7)
ax.plot(Y, np.median(TOT, axis=0), c="#4a4842", lw=1.3, zorder=7)
ax.set_xlim(2018, 2036); ax.set_ylim(0, hi_t.max() * 1.05)
ax.set_xlabel("Year", fontsize=FS_LABEL)
ax.set_ylabel("Mass (kt)", fontsize=FS_LABEL)
ax.tick_params(axis="both", labelsize=FS_TICK)
plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")
ax.grid(False)
ax.legend(handles=[
    Line2D([], [], c="black", lw=2.1, label="Import bounds — reported"),
    Line2D([], [], c="black", lw=2.1, ls="--", label="Import bounds — forecast"),
    Line2D([], [], c="#7a7873", lw=1.3, alpha=.7, label=f"{N_SHOW} draws — total imports"),
    Line2D([], [], c="#3b86d1", lw=1.3, alpha=.7, label=f"{N_SHOW} draws — residential"),
    Line2D([], [], c="#4a4842", lw=1.3, label="Median, total"),
    Line2D([], [], c="#1f4e79", lw=1.3, label="Median, residential"),
], fontsize=FS_LEGEND, loc="upper left", framealpha=.94)
plt.tight_layout()
fig.savefig("out/paper_figures/figure2_import_envelope.png", dpi=600, bbox_inches="tight")
print("wrote out/paper_figures/figure2_import_envelope.png")
