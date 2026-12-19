# -*- coding: utf-8 -*-
"""Figure 6 — Sobol heat map, parameters with ST >= 0.10 on any output.
Reads saved parquets only (no model run).

v3 (paper v3.4 figure pass): portrait layout, parameters down the page and
strongest first, larger fonts, no title, parameter names taken from Appendix A,
sentence case throughout, "announced policy" in place of "MEDIUM POLICY".
"""
# Run from anywhere: locate the repository root, import the model from there,
# and read/write out/ relative to it.
import os, sys, pathlib
_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
os.chdir(_ROOT)
os.makedirs("out/paper_figures", exist_ok=True)
import textwrap
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS_CELL, FS_TICK, FS_INDEX, FS_GROUP, FS_CBAR = 13, 15, 15, 16, 14
WRAP = 30

a = pd.read_parquet("out/09_sobol.parquet")
b = pd.read_parquet("out/09_sobol_timing.parquet")
c = pd.read_parquet("out/09_sobol_collected.parquet")
assert (a.param == b.param).all() and (a.param == c.param).all()

# wording follows the Meaning column of Appendix A
LABEL = {
    "p": "Position in the import envelope",
    "q_resid": "Independent part of the residential share",
    "m_jitter_sd": "Amplitude of the year-to-year reporting perturbation",
    "T_offset": "Enclosure and self-heating rise above ambient",
    "w_shared": "Position in the seven-city climate band",
    "w_spread": "Month-to-month deviation from that position",
    "warming_rate": "Warming trend",
    "defect_2018": "Defection fraction in 2018",
    "defect_2036": "Defection fraction in 2036",
    "y_mid": "Midpoint year of the defection curve",
    "soh_retire18": "Retirement health of the 2018 cohort",
    "soh_retire36": "Retirement health of the 2036 cohort",
    "soh_eol_keep": "Health at which a battery retained in the home is finished",
    "soh_eol_tel": "Health at which a telecom battery is finished",
    "T_tel": "Telecom site temperature",
    "SOC_tel": "State of charge in telecom use",
    "DOD_tel": "Depth of discharge in telecom use",
    "N_tel_base": "Telecom cycling rate in 2018",
    "N_tel_growth": "Growth in telecom cycling to 2036",
    "refurb_gain": "Health gained by refurbishment at transfer",
    "divert_mid": "Year the second-life market is half developed",
    "coll_u1": "Coordinate setting the eventual collection rate",
    "coll_u2": "Coordinate setting the collection midpoint year",
    "coll_mult_keep": "Recovery multiplier, retained stream",
    "coll_mult_divert": "Recovery multiplier, repurposed stream",
    "early_loss": "Fraction lost early to failure or theft",
    "derate_frac": "Cycle-damage multiplier above the 45 °C threshold",
    "life_cv": "Spread of service life within a cohort",
    "E_A": "Activation energy",
    "a_d1": "Depth-of-discharge coefficient",
    "fork_divert": "Coordinate setting the repurposed fraction",
    "fork_keep": "Coordinate setting the retained fraction",
}

Z = np.column_stack([a.S1, a.ST, b.S1, b.ST, c.S1, c.ST])
STs = np.column_stack([a.ST, b.ST, c.ST])
CONF = np.column_stack([a.ST_conf, b.ST_conf, c.ST_conf])
nm = a.param.to_numpy()
ST_FLOOR = 0.10
keep = ((STs > CONF) & (STs >= ST_FLOOR)).any(axis=1)
Z, nm = Z[keep], nm[keep]
o = np.argsort(np.maximum.reduce([Z[:, 1], Z[:, 3], Z[:, 5]]))[::-1]  # strongest first
Z, nm = Z[o], nm[o]
Zc = np.clip(Z, 0.0, None)
n = len(nm)

fig, ax = plt.subplots(figsize=(11.0, 0.88 * n + 3.0))
im = ax.imshow(Zc, cmap="magma_r", aspect="auto", vmin=0.0,
               vmax=float(Zc.max()), interpolation="nearest")
for i in range(n):
    for j in range(6):
        if Z[i, j] < 0.004:
            continue
        ax.text(j, i, f"{Z[i, j]:.2f}".lstrip("0"), ha="center", va="center",
                fontsize=FS_CELL,
                color="white" if Zc[i, j] > Zc.max() * 0.55 else "#2a2824")
for x in (1.5, 3.5):
    ax.axvline(x, color="white", lw=3)
for x in (0.5, 2.5, 4.5):
    ax.axvline(x, color="white", lw=0.8, alpha=0.65)
for y in np.arange(n) + 0.5:
    ax.axhline(y, color="white", lw=0.5, alpha=0.5)

ax.set_yticks(range(n))
ax.set_yticklabels([textwrap.fill(LABEL.get(k, k), WRAP) for k in nm],
                   fontsize=FS_TICK)
ax.set_xticks(range(6))
ax.set_xticklabels(["S1", "ST", "S1", "ST", "S1", "ST"], fontsize=FS_INDEX)
ax.tick_params(axis="both", length=0, pad=8)

sec = ax.secondary_xaxis("top")
sec.set_xticks([0.5, 2.5, 4.5])
sec.set_xticklabels(["Arisings to 2050\n(Magnitude)", "Peak year\n(Timing)",
                     "Collected mass\n(Announced policy)"], fontsize=FS_GROUP)
sec.tick_params(length=0, pad=10)

cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cb.set_label("Sobol index (shared scale)", fontsize=FS_CBAR)
cb.ax.tick_params(labelsize=FS_CBAR)
fig.tight_layout()
fig.savefig("out/paper_figures/figure6_sobol_heatmap.png", dpi=600, bbox_inches="tight")
print(f"wrote out/paper_figures/figure6_sobol_heatmap.png — {n} of {len(keep)} parameters")
