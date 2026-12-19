# -*- coding: utf-8 -*-
"""Figure 5 — five cases as distributions: total mass and peak year.

v2 (paper v3.4 figure pass): panels (a) and (b) with headers, larger fonts,
darker x gridlines, sentence case, policy names spelled out, and a separator
line between the arisings rows and the collected rows.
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
import textwrap
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import qmc
import forge2026 as fg

FS_LABEL, FS_TICK, FS_ANNOT, FS_HEAD, FS_PANEL = 25, 23, 21, 25, 24
PAD_LABEL, PAD_TICK = 16, 9
GRID = dict(alpha=.35, color="#a8a8a8", lw=0.8)

U = qmc.LatinHypercube(d=fg.N_DIM, seed=fg.SEED).random(fg.N_RUNS)
P = fg.transform(U)
W, WS = fg.run_batch(P, by_stream=True)
W_cf = fg.run_batch({**P, "divert": np.zeros_like(P["divert"])})
Y = fg.YEAR_AXIS
CASES = [
    ("No diversion", W_cf, "#e34948"),
    ("With diversion", W, "#2a78d6"),
    ("Collected — ambitious policy", fg.collected_total(WS, P, "High"), "#1baf7a"),
    ("Collected — announced policy", fg.collected_total(WS, P, "Medium"), "#eb9c34"),
    ("Collected — business-as-usual", fg.collected_total(WS, P, "Low"), "#8a4fd6"),
]
mass = [A.sum(axis=1) / 1e3 for _, A, _ in CASES]
peak = [Y[np.argmax(A, axis=1)].astype(float) for _, A, _ in CASES]
labels = [textwrap.fill(c[0], 18) for c in CASES]
cols = [c[2] for c in CASES]
pos = np.arange(len(CASES))[::-1]
SPLIT = pos[1] - 0.5          # between the arisings rows and the collected rows

fig, ax = plt.subplots(1, 2, figsize=(17.0, 7.0),
                       gridspec_kw={"width_ratios": [1, 1]})


def panel(a, data, xlabel, title, fmt, xlim=None, xticks=None):
    v = a.violinplot(data, positions=pos, orientation="horizontal", widths=.82,
                     showextrema=False, showmedians=False)
    for body, c in zip(v["bodies"], cols):
        body.set_facecolor(c); body.set_alpha(.55)
        body.set_edgecolor(c); body.set_linewidth(.9)
    for p_, d, c in zip(pos, data, cols):
        lo, md, hi = np.percentile(d, [10, 50, 90])
        a.plot([lo, hi], [p_, p_], c="black", lw=1.1, zorder=4)
        a.plot([md], [p_], marker="|", ms=13, c="black", mew=1.8, zorder=5)
        a.annotate(fmt.format(md), (0.035, p_),
                   xycoords=a.get_yaxis_transform(), ha="left", va="center",
                   fontsize=FS_ANNOT, color="black", zorder=7,
                   bbox=dict(facecolor="white", edgecolor="none",
                             alpha=.75, pad=1.5))
    a.set_yticks(pos)
    a.set_yticklabels(labels, fontsize=FS_TICK, ha="left",
                      multialignment="left")
    a.set_xlabel(xlabel, fontsize=FS_LABEL, labelpad=PAD_LABEL)
    a.set_title(title, fontsize=FS_HEAD, pad=14)
    a.tick_params(axis="x", labelsize=FS_TICK, pad=PAD_TICK,
                  direction="inout", length=14, width=2.0)
    a.tick_params(axis="y", labelsize=FS_TICK, pad=PAD_TICK,
                  direction="inout", length=14, width=2.0)
    a.grid(axis="x", **GRID)
    a.set_axisbelow(True)
    a.margins(x=.12)
    a.set_ylim(-0.7, len(CASES) - 0.3)
    if xlim is not None:
        a.set_xlim(*xlim)
    if xticks is not None:
        a.set_xticks(xticks)

    # separator runs across the plotting area only
    a.axhline(SPLIT, color="#3a3833", lw=1.2, zorder=6)


panel(ax[0], mass, "Mass (kt)", "Arisings (How much?)", "{:,.0f}")
panel(ax[1], peak, "Year", "Timing (When?)", "{:.0f}",
      xlim=(2030, 2090), xticks=[2030, 2050, 2070, 2090])
ax[1].set_yticklabels([])

# left-align the row labels: push the anchor out by the widest label so
# every label starts at the same x and none runs into the panel
fig.canvas.draw()
_r = fig.canvas.get_renderer()
_w = max(t.get_window_extent(_r).width for t in ax[0].get_yticklabels())
ax[0].tick_params(axis="y", pad=PAD_TICK + _w * 72.0 / fig.dpi)

fig.tight_layout(w_pad=3.0)
fig.canvas.draw()
rend = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()
y_bot = min(a.xaxis.get_label().get_window_extent(rend)
            .transformed(inv).y0 for a in ax)
for a, tag in zip(ax, ("(a)", "(b)")):
    bb = a.get_window_extent(rend).transformed(inv)
    fig.text((bb.x0 + bb.x1) / 2, y_bot - 0.04, tag, ha="center", va="top",
             fontsize=FS_PANEL)
fig.savefig("out/paper_figures/figure5_distributions.png", dpi=600, bbox_inches="tight")
print("wrote out/paper_figures/figure5_distributions.png")
for (lab, _, _), m_, p_ in zip(CASES, mass, peak):
    print(f"  {lab:32} mass {np.percentile(m_,[10,50,90]).round(0)}  "
          f"peak {np.percentile(p_,[10,50,90]).round(0)}")
