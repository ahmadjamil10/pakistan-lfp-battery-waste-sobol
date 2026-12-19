# -*- coding: utf-8 -*-
"""Figure 3 — monthly cell temperature; warming vs enclosure spread.

v2 (paper v3.4 figure pass): panels labelled (a) and (b), no titles, larger
fonts, no gridlines, month names, x tick labels at 45 degrees, sentence case,
units in parentheses, light-blue derating bars.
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

FS_LABEL, FS_TICK, FS_LEGEND, FS_ANNOT, FS_PANEL = 18, 16, 14, 14, 20
BAR_BLUE = "#a6cee3"
PAD_LABEL, PAD_TICK = 16, 9

N_SHOW = 150
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
U = qmc.LatinHypercube(d=fg.N_DIM, seed=fg.SEED).random(fg.N_RUNS)
P = fg.transform(U)
m = np.arange(12)
Tb = (fg.MONTHLY_T_LOW + P["w"] * (fg.MONTHLY_T_HIGH - fg.MONTHLY_T_LOW)
      + P["T_offset"][:, None])

fig, ax = plt.subplots(1, 2, figsize=(19.0, 7.2))
a = ax[0]
a.fill_between(m, fg.MONTHLY_T_LOW, fg.MONTHLY_T_HIGH, color="#b8b6b0", alpha=.45, zorder=1)
rng = np.random.default_rng(11)
for i in rng.choice(fg.N_RUNS, N_SHOW, replace=False):
    a.plot(m, Tb[i], lw=.55, c="#eb6834", alpha=.28, zorder=2)
q10, q50, q90 = np.percentile(Tb, [10, 50, 90], axis=0)
a.plot(m, q50, c="#a8391a", lw=1.6, zorder=4)
a.plot(m, q10, c="#a8391a", lw=1.8, ls="--", zorder=4)
a.plot(m, q90, c="#a8391a", lw=1.8, ls="--", zorder=4)
a.axhline(fg.BMS_T, c="black", lw=1.4, ls="--", zorder=5)
frac = (Tb > fg.BMS_T).mean(0) * 100
a2 = a.twinx()
a2.bar(m, frac, width=.55, color=BAR_BLUE, alpha=.75, zorder=0)
a2.set_ylim(0, 100)
a2.set_ylabel("Draws above the threshold (%)", fontsize=FS_LABEL,
               labelpad=PAD_LABEL)
a2.tick_params(axis="y", labelsize=FS_TICK, pad=PAD_TICK)
a2.grid(False)
a.set_xticks(m); a.set_xticklabels(MON); a.set_xlim(-0.5, 11.5)
a.set_ylabel("Temperature (°C)", fontsize=FS_LABEL, labelpad=PAD_LABEL)
a.set_xlabel("Month", fontsize=FS_LABEL, labelpad=PAD_LABEL)
a.tick_params(axis="both", labelsize=FS_TICK, pad=PAD_TICK)
plt.setp(a.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
a.grid(False)
a.set_zorder(a2.get_zorder() + 1); a.patch.set_visible(False)
a.legend(handles=[
    Patch(facecolor="#b8b6b0", alpha=.6, label="Ambient band, 7 cities"),
    Line2D([], [], c="#eb6834", lw=1.2, alpha=.7, label=f"{N_SHOW} draws — cell temperature"),
    Line2D([], [], c="#a8391a", lw=1.6, label="Median"),
    Line2D([], [], c="#a8391a", lw=1.8, ls="--", label="P10 / P90"),
    Line2D([], [], c="black", lw=1.4, ls="--", label=f"Battery-management threshold, {fg.BMS_T:.0f} °C"),
    Patch(facecolor=BAR_BLUE, alpha=.8, label="Share of draws above the threshold"),
], fontsize=FS_LEGEND, loc="upper center", bbox_to_anchor=(0.5, -0.30),
    ncol=2, framealpha=.94, borderaxespad=0)

b = ax[1]
Y = fg.COHORT_YEARS.astype(float)
ann = Tb.mean(axis=1)
dT = P["warming_rate"][:, None] * (Y[None, :] - fg.HORIZON_START) / 10.0
T_by_year = ann[:, None] + dT
p05, p50c, p95 = np.percentile(T_by_year, [5, 50, 95], axis=0)
b.fill_between(Y, p05, p95, color="#b8b6b0", alpha=.40, zorder=1)
b.plot(Y, p50c, c="#4a4842", lw=1.4, zorder=3)
base = np.median(ann)
w05, w50, w95 = [base + np.percentile(dT, q, axis=0) for q in (5, 50, 95)]
b.fill_between(Y, w05, w95, color="#eb6834", alpha=.55, zorder=4)
b.plot(Y, w50, c="#a8391a", lw=1.6, zorder=5)
b.annotate("", xy=(2019.0, p95[1]), xytext=(2019.0, p05[1]),
           arrowprops=dict(arrowstyle="<->", color="#4a4842", lw=1.2))
b.annotate(f"Thermal-rise spread\n{p95[1]-p05[1]:.0f} °C",
           (2019.4, p05[1] + 0.75 * (p95[1] - p05[1])),
           fontsize=FS_ANNOT, color="#4a4842", va="center")
b.annotate("", xy=(2035.4, w95[-1]), xytext=(2035.4, base),
           arrowprops=dict(arrowstyle="<->", color="#a8391a", lw=1.2))
b.annotate(f"Warming by 2036\n+{w50[-1]-base:.2f} °C median",
           (2035.0, base - 1.6), fontsize=FS_ANNOT,
           color="#a8391a", ha="right", va="top")
b.set_xlim(2018, 2036)
b.set_xlabel("Year", fontsize=FS_LABEL, labelpad=PAD_LABEL)
b.set_ylabel("Annual mean cell temperature (°C)", fontsize=FS_LABEL,
             labelpad=PAD_LABEL)
b.tick_params(axis="both", labelsize=FS_TICK, pad=PAD_TICK)
plt.setp(b.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
b.grid(False)
b.legend(handles=[
    Patch(facecolor="#b8b6b0", alpha=.55, label="P5–P95 across draws (thermal rise + climate position)"),
    Line2D([], [], c="#4a4842", lw=1.4, label="Median"),
    Patch(facecolor="#eb6834", alpha=.6, label="Warming trend alone, P5–P95, from the median run"),
    Line2D([], [], c="#a8391a", lw=1.6, label="Median warming"),
], fontsize=FS_LEGEND, loc="upper center", bbox_to_anchor=(0.5, -0.30),
    ncol=1, framealpha=.94, borderaxespad=0)

fig.tight_layout(w_pad=6.0)
fig.canvas.draw()
rend = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()
legs = [x.get_legend() for x in (a, b)]
y_bot = min(l.get_window_extent(rend).transformed(inv).y0 for l in legs)
for axis, tag in ((a, "(a)"), (b, "(b)")):
    bb = axis.get_window_extent(rend).transformed(inv)
    fig.text((bb.x0 + bb.x1) / 2, y_bot - 0.05, tag, ha="center", va="top",
             fontsize=FS_PANEL)
fig.savefig("out/paper_figures/figure3_cell_temperature.png", dpi=600, bbox_inches="tight")
print("wrote out/paper_figures/figure3_cell_temperature.png")
