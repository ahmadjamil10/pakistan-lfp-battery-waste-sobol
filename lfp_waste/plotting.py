"""Figure style and the paper's Figures 2-6.

Every figure in the repository uses the palette and style defined here. Each
`fig*` function takes model output and returns a matplotlib Figure; nothing is
computed from scratch except cheap derived quantities.
"""

import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .config import COHORT_YEARS, HORIZON_END, HORIZON_START, MONTH_LABELS, YEAR_AXIS
from .envelope import share_high, share_low, total_high, total_low
from .inputs import BMS_T, MONTHLY_T_HIGH, MONTHLY_T_LOW, PARAM_LABELS
from .kernel import _JIT_PRIMES, cohort_mass

# ── palette (checked for colour-vision deficiency separation) ─────────
TEAL = "#00897A"
AMBER = "#C98A12"
BLUE = "#3B6FB6"
ROSE = "#B8475F"
VIOLET = "#7B68B5"

INK = "#1F2A36"          # text and key lines
MUTED = "#5B6770"        # secondary text
CONTEXT = "#A9B1B8"      # context bands and background draws
GRID = "#E3E7EA"
AMBER_DARK = "#8A5D08"   # amber summary lines on amber draws
TEAL_DARK = "#00564C"

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "teal_seq", ["#F2F8F7", "#BFE0DA", "#5FB3A6", TEAL, TEAL_DARK, "#00302A"])

SCENARIO_COLOURS = {"bau": VIOLET, "announced": AMBER, "ambitious": BLUE}


def use_style():
    """Apply the shared figure style."""
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "text.color": INK,
    })


use_style()


def _draws(n_total, n_show=150, seed=11):
    return np.random.default_rng(seed).choice(n_total, n_show, replace=False)


def _plot_end(W):
    """Last year with noticeable arisings, plus a margin."""
    p90 = np.percentile(W, 90, axis=0)
    live = YEAR_AXIS[p90 > p90.max() * 1e-3]
    return int(min(HORIZON_END, live.max() + 5))


# ── Figure 2: import envelope ─────────────────────────────────────────
def fig_import_envelope(P, n_show=150):
    """Total and residential imports for a sample of draws, inside the envelope."""
    Y = COHORT_YEARS.astype(float)
    tot = total_low + P["p"][:, None] * (total_high - total_low)
    share = share_low + P["q"][:, None] * (share_high - share_low)
    M0 = tot * share
    jit = 2.0 * (np.modf(P["p"][:, None] * _JIT_PRIMES[None, :])[0] - 0.5)
    jit -= (M0 * jit).sum(axis=1, keepdims=True) / M0.sum(axis=1, keepdims=True)
    TOT = tot * (1.0 + P["m_jitter_sd"][:, None] * jit) / 1e3
    RES = cohort_mass(P) / 1e3

    fig, ax = plt.subplots(figsize=(9, 5.2))
    idx = _draws(len(P["p"]), n_show)
    for i in idx:
        ax.plot(Y, TOT[i], lw=0.6, c=CONTEXT, alpha=0.45, zorder=2)
    for i in idx:
        ax.plot(Y, RES[i], lw=0.6, c=TEAL, alpha=0.30, zorder=3)
    obs, fc = Y <= 2025, Y >= 2025
    for arr in (total_low / 1e3, total_high / 1e3):
        ax.plot(Y[obs], arr[obs], c=INK, lw=1.8, zorder=6)
        ax.plot(Y[fc], arr[fc], c=INK, lw=1.8, ls="--", zorder=6)
    ax.plot(Y, np.median(TOT, axis=0), c=MUTED, lw=2.0, zorder=7)
    ax.plot(Y, np.median(RES, axis=0), c=TEAL_DARK, lw=2.0, zorder=7)
    ax.set_xlim(2018, 2036)
    ax.set_ylim(0, total_high.max() / 1e3 * 1.05)
    ax.set_xticks(range(2018, 2037, 2))
    ax.set_xlabel("Year")
    ax.set_ylabel("Imports (kt per year)")
    ax.legend(handles=[
        Line2D([], [], c=INK, lw=1.8, label="Import bounds, measured"),
        Line2D([], [], c=INK, lw=1.8, ls="--", label="Import bounds, forecast"),
        Line2D([], [], c=CONTEXT, lw=1.5, label=f"Total imports, {n_show} draws"),
        Line2D([], [], c=MUTED, lw=2.0, label="Total imports, median"),
        Line2D([], [], c=TEAL, lw=1.5, alpha=0.7, label=f"Residential, {n_show} draws"),
        Line2D([], [], c=TEAL_DARK, lw=2.0, label="Residential, median"),
    ], loc="upper left")
    fig.tight_layout()
    return fig


# ── Figure 3: cell temperature ────────────────────────────────────────
def fig_cell_temperature(P, n_show=150):
    """(a) monthly cell temperature and share of draws above the threshold;
    (b) warming trend compared with the spread from enclosure heating."""
    m = np.arange(12)
    Tb = (MONTHLY_T_LOW + P["w"] * (MONTHLY_T_HIGH - MONTHLY_T_LOW)
          + P["T_offset"][:, None])

    fig = plt.figure(figsize=(14, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1], width_ratios=[1, 1],
                          hspace=0.08, wspace=0.22)
    a = fig.add_subplot(gs[0, 0])
    s = fig.add_subplot(gs[1, 0], sharex=a)
    b = fig.add_subplot(gs[:, 1])

    a.fill_between(m, MONTHLY_T_LOW, MONTHLY_T_HIGH, color=CONTEXT, alpha=0.45,
                   lw=0, zorder=1)
    for i in _draws(len(P["p"]), n_show):
        a.plot(m, Tb[i], lw=0.6, c=AMBER, alpha=0.25, zorder=2)
    q10, q50, q90 = np.percentile(Tb, [10, 50, 90], axis=0)
    a.plot(m, q50, c=AMBER_DARK, lw=2.0, zorder=4)
    a.plot(m, q10, c=AMBER_DARK, lw=1.4, ls="--", zorder=4)
    a.plot(m, q90, c=AMBER_DARK, lw=1.4, ls="--", zorder=4)
    a.axhline(BMS_T, c=INK, lw=1.2, ls=":", zorder=5)
    a.text(11.3, BMS_T + 0.8, f"Battery-management limit, {BMS_T:.0f} °C",
           fontsize=9.5, color=INK, ha="right")
    a.set_ylim(5, 68)
    a.set_ylabel("Temperature (°C)")
    a.set_title("(a) Monthly cell temperature", loc="left")
    a.tick_params(labelbottom=False)
    a.legend(handles=[
        Patch(facecolor=CONTEXT, alpha=0.6, label="Ambient, seven cities"),
        Line2D([], [], c=AMBER, lw=1.5, alpha=0.6, label=f"Cell, {n_show} draws"),
        Line2D([], [], c=AMBER_DARK, lw=2.0, label="Cell, median"),
        Line2D([], [], c=AMBER_DARK, lw=1.4, ls="--", label="Cell, P10 / P90"),
    ], loc="upper left", fontsize=9.5, ncol=2)

    frac = (Tb > BMS_T).mean(axis=0) * 100
    s.bar(m, frac, width=0.6, color=BLUE, alpha=0.85)
    for x, v in zip(m, frac):
        if v >= 1:
            s.text(x, v + 3, f"{v:.0f}", ha="center", fontsize=8.5, color=INK)
    s.set_ylim(0, 100)
    s.set_yticks([0, 50, 100])
    s.set_ylabel("Above\nlimit (%)")
    s.set_xticks(m)
    s.set_xticklabels(MONTH_LABELS)

    Y = COHORT_YEARS.astype(float)
    ann = Tb.mean(axis=1)
    dT = P["warming_rate"][:, None] * (Y[None, :] - HORIZON_START) / 10.0
    p05, p50, p95 = np.percentile(ann[:, None] + dT, [5, 50, 95], axis=0)
    b.fill_between(Y, p05, p95, color=CONTEXT, alpha=0.45, lw=0, zorder=1)
    b.plot(Y, p50, c=MUTED, lw=1.8, zorder=3)
    base = np.median(ann)
    w05, w50, w95 = [base + np.percentile(dT, q, axis=0) for q in (5, 50, 95)]
    b.fill_between(Y, w05, w95, color=AMBER, alpha=0.55, lw=0, zorder=4)
    b.plot(Y, w50, c=AMBER_DARK, lw=2.0, zorder=5)
    b.annotate("", xy=(2019.0, p95[1]), xytext=(2019.0, p05[1]),
               arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.2))
    b.text(2019.4, p05[1] + 0.72 * (p95[1] - p05[1]),
           f"Spread from enclosure\nheating: {p95[1] - p05[1]:.0f} °C",
           fontsize=9.5, color=INK, va="center")
    b.text(2035.6, base - 1.2, f"Warming by 2036:\n+{w50[-1] - base:.2f} °C (median)",
           fontsize=9.5, color=INK, ha="right", va="top")
    b.set_xlim(2018, 2036)
    b.set_xticks(range(2018, 2037, 3))
    b.set_xlabel("Year of installation")
    b.set_ylabel("Annual mean cell temperature (°C)")
    b.set_title("(b) Warming trend vs spread between draws", loc="left")
    b.legend(handles=[
        Patch(facecolor=CONTEXT, alpha=0.6, label="All draws, P5–P95"),
        Line2D([], [], c=MUTED, lw=1.8, label="All draws, median"),
        Patch(facecolor=AMBER, alpha=0.6, label="Warming trend alone, P5–P95"),
        Line2D([], [], c=AMBER_DARK, lw=2.0, label="Warming trend, median"),
    ], loc="upper right", fontsize=9.5)
    b.set_ylim(p05.min() - 1.0, p95.max() + 3.5)
    return fig


# ── Figure 4: with and without second life ────────────────────────────
def fig_second_life(W, W_no_second_life):
    """End-of-life arisings with and without telecom second life, same draws."""
    Y = YEAR_AXIS
    q10, q50, q90 = np.percentile(W, [10, 50, 90], axis=0) / 1e3
    d10, d50, d90 = np.percentile(W_no_second_life, [10, 50, 90], axis=0) / 1e3

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.fill_between(Y, d10, d90, facecolor="none", edgecolor=ROSE, hatch="////",
                    lw=0, alpha=0.6, zorder=2)
    ax.fill_between(Y, q10, q90, color=TEAL, alpha=0.22, lw=0, zorder=1)
    ax.plot(Y, q50, c=TEAL, lw=2.0, zorder=3)
    ax.plot(Y, d50, c=ROSE, lw=2.0, ls="--", zorder=3)
    ax.set_xlim(HORIZON_START, _plot_end(W))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Year")
    ax.set_ylabel("End-of-life arisings (kt per year)")
    ax.legend(handles=[
        Patch(facecolor=TEAL, alpha=0.3, label="With second life, P10–P90"),
        Line2D([], [], c=TEAL, lw=2.0, label="With second life, median"),
        Patch(facecolor="white", edgecolor=ROSE, hatch="////",
              label="No second life, P10–P90"),
        Line2D([], [], c=ROSE, lw=2.0, ls="--", label="No second life, median"),
    ], loc="upper right")
    fig.tight_layout()
    return fig


# ── Figure 5: distributions of total mass and peak year ───────────────
def fig_distributions(metrics):
    """Total mass and peak year as distributions, for arisings and the mass
    collected under each policy. `metrics` is the run_metrics table."""
    cases = [
        ("No second life", "no_second_life_total_kt", "no_second_life_peak_year", ROSE),
        ("With second life", "total_kt", "peak_year", TEAL),
        ("Collected, ambitious policy", "collected_ambitious_kt",
         "collected_ambitious_peak_year", BLUE),
        ("Collected, announced policy", "collected_announced_kt",
         "collected_announced_peak_year", AMBER),
        ("Collected, business-as-usual", "collected_bau_kt",
         "collected_bau_peak_year", VIOLET),
    ]
    pos = np.arange(len(cases))[::-1]
    cols = [c[3] for c in cases]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    for ax, key, title, xlabel, fmt in (
            (axes[0], 1, "(a) How much?", "Total mass (kt)", "{:,.0f}"),
            (axes[1], 2, "(b) When?", "Peak year", "{:.0f}")):
        data = [metrics[c[key]].to_numpy(dtype=float) for c in cases]
        v = ax.violinplot(data, positions=pos, orientation="horizontal",
                          widths=0.8, showextrema=False)
        for body, c in zip(v["bodies"], cols):
            body.set_facecolor(c)
            body.set_edgecolor(c)
            body.set_alpha(0.55)
        for p_, d in zip(pos, data):
            lo, md, hi = np.percentile(d, [10, 50, 90])
            ax.plot([lo, hi], [p_, p_], c=INK, lw=1.2, zorder=4)
            ax.plot([md], [p_], marker="|", ms=14, mew=2, c=INK, zorder=5)
            ax.text(md, p_ + 0.38, fmt.format(md), ha="center", va="bottom",
                    fontsize=9.5, color=INK)
        ax.axhline(pos[1] - 0.5, color=MUTED, lw=0.8)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
    axes[0].set_yticks(pos)
    axes[0].set_yticklabels([textwrap.fill(c[0], 18) for c in cases])
    axes[0].set_xlim(left=0)
    axes[1].set_xlim(2030, 2090)
    axes[0].set_ylim(-0.7, len(cases) - 0.2)
    fig.tight_layout()
    return fig


# ── Figure 6: Sobol heat map ──────────────────────────────────────────
def fig_sobol_heatmap(sobol, st_floor=0.10, wrap=30):
    """S1 and ST for every input reaching ST >= st_floor on at least one output.

    `sobol` is a dict with keys arisings_2050, peak_year, collected, each a
    DataFrame with columns param, S1, S1_conf, ST, ST_conf.
    """
    a, b, c = sobol["arisings_2050"], sobol["peak_year"], sobol["collected"]
    Z = np.column_stack([a.S1, a.ST, b.S1, b.ST, c.S1, c.ST])
    STs = np.column_stack([a.ST, b.ST, c.ST])
    CONF = np.column_stack([a.ST_conf, b.ST_conf, c.ST_conf])
    names = a.param.to_numpy()
    keep = ((STs > CONF) & (STs >= st_floor)).any(axis=1)
    Z, names = Z[keep], names[keep]
    order = np.argsort(np.maximum.reduce([Z[:, 1], Z[:, 3], Z[:, 5]]))[::-1]
    Z, names = Z[order], names[order]
    Zc = np.clip(Z, 0.0, None)              # small negative S1 is estimator noise
    n = len(names)

    fig, ax = plt.subplots(figsize=(9.5, 0.62 * n + 2.4))
    im = ax.imshow(Zc, cmap=SEQUENTIAL, aspect="auto", vmin=0.0,
                   vmax=float(Zc.max()), interpolation="nearest")
    for i in range(n):
        for j in range(6):
            if Z[i, j] < 0.004:
                continue
            ax.text(j, i, f"{Z[i, j]:.2f}".lstrip("0"), ha="center", va="center",
                    fontsize=10,
                    color="white" if Zc[i, j] > Zc.max() * 0.5 else INK)
    for x in (1.5, 3.5):
        ax.axvline(x, color="white", lw=4)
    for y in np.arange(n) + 0.5:
        ax.axhline(y, color="white", lw=1)
    ax.grid(False)
    ax.set_yticks(range(n))
    ax.set_yticklabels([textwrap.fill(PARAM_LABELS.get(k, k), wrap) for k in names])
    ax.set_xticks(range(6))
    ax.set_xticklabels(["S1", "ST"] * 3)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    top = ax.secondary_xaxis("top")
    top.set_xticks([0.5, 2.5, 4.5])
    top.set_xticklabels(["Arisings to 2050\n(magnitude)", "Peak year\n(timing)",
                         "Collected mass\n(announced policy)"])
    top.tick_params(length=0)
    top.spines["top"].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("Sobol index")
    cb.outline.set_visible(False)
    fig.tight_layout()
    return fig
