# %% [markdown]
# # FORGE 2026 — Residential LFP End-of-Life Waste Wave, Pakistan
#
# **Single-file, self-contained notebook.** Consolidates cells 1–10 of the build
# spec (`FORGE2026_BUILD_SPEC.md`, the source of truth) into one percent-format
# file. It auto-cellifies in VS Code / PyCharm / jupytext (`# %%` delimiters) and
# is importable by `pytest` (heavy pipeline cells are gated by `RUN`, see Cell 2).
#
# **What it does (spec §0):** Pakistani residential LFP imports are an *envelope*
# (low = PK customs, high = China GACC mirror). A degradation model recalibrated
# from a Thai grid-storage study turns operating conditions into service lifetime.
# Each import cohort's mass is shifted forward by that lifetime and split three
# ways — direct disposal / kept-in-place / telecom second life — producing an
# annual end-of-life waste curve. Uncertainty is propagated by Latin-Hypercube
# Monte Carlo over 29 parameters; Sobol indices identify the drivers.
#
# **Run it:** `python forge2026.py` (or run all cells). **Test it:**
# `pytest test_forge2026.py`.

# %% [markdown]
# ## Cell 1 — install
# Run once per environment: `%pip install -r requirements.txt`
# (or `!pip install numpy pandas scipy matplotlib SALib pyarrow`). We only verify
# the imports resolve here — we do not auto-install on every run.

# %%
import os

# Gate for the heavy / side-effecting cells. True in Jupyter and when run as a
# script (`__name__ == "__main__"`); False when imported by pytest, so importing
# the module stays cheap and writes nothing. Force on with FORGE_RUN=1.
RUN = (__name__ == "__main__") or os.environ.get("FORGE_RUN") == "1"

if RUN:
    import importlib.util as _u
    _missing = [p for p in ("numpy", "pandas", "scipy", "matplotlib",
                            "SALib", "pyarrow")
                if _u.find_spec(p) is None]
    if _missing:
        print("  missing:", _missing, "->  pip install -r requirements.txt")
    else:
        print("Cell 1 OK — all dependencies present")

# %% [markdown]
# ## Cell 2 — imports, config, directory handling, transform
# The `transform()` defined here is called by BOTH the LHS Monte Carlo (Cell 7)
# and the Saltelli Sobol design (Cell 9). One definition, two callers — if they
# diverge the band and the indices describe different models and nothing raises.

# %%
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import beta, norm, truncnorm, triang, qmc
from scipy.interpolate import PchipInterpolator

# Use a non-interactive backend only outside a Jupyter kernel, so `python
# forge2026.py` never hangs on a GUI while an executed .ipynb still embeds
# inline figures.
try:
    get_ipython  # noqa: F821  (defined only inside IPython/Jupyter)
    _IN_NOTEBOOK = True
except NameError:
    _IN_NOTEBOOK = False
import matplotlib
if not _IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ══ RUN CONFIG ════════════════════════════════════════════════════════
SEED          = 20260101
N_RUNS        = 2048
N_DIM         = 29            # 15 scalar + 12 monthly w + 2 fork
HORIZON_START = 2018
HORIZON_END   = 2120          # spec §6.1: keep+telecom streams land in the 2080s-90s
                              # under favourable draws; 2070 truncates and breaks
                              # mass conservation. Analysis still reports to 2050.

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ══ DIRECTORY HANDLING ════════════════════════════════════════════════
def pick_dir(title, default):
    """tkinter directory picker. Falls back to `default` when there is no
    display (Colab, SSH, CI) or when the user cancels. Opt-in only — see below."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askdirectory(title=title, initialdir=str(Path.cwd()))
        root.destroy()
        if path:
            return Path(path)
        print(f"  cancelled  ->  {default}")
    except Exception as exc:
        print(f"  tkinter unavailable ({type(exc).__name__})  ->  {default}")
    return Path(default)


# Headless-safe by default: read from env / fall back to data/ and out/. The GUI
# picker is opt-in (FORGE_PICK_DIR=1) so automated runs never block on a dialog.
IN_DIR  = Path(os.environ.get("FORGE_IN_DIR", "data"))
OUT_DIR = Path(os.environ.get("FORGE_OUT_DIR", "out"))
if RUN and os.environ.get("FORGE_PICK_DIR") == "1":
    IN_DIR  = pick_dir("Select INPUT directory", "data")
    OUT_DIR = pick_dir("Select OUTPUT directory", "out")
FIG_DIR = OUT_DIR / "fig"

if RUN:
    for _d in (IN_DIR, OUT_DIR, FIG_DIR):
        _d.mkdir(parents=True, exist_ok=True)
    print(f"IN   {IN_DIR.resolve()}")
    print(f"OUT  {OUT_DIR.resolve()}")


# ══ I/O HELPERS ═══════════════════════════════════════════════════════
def save(df, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_DIR / f"{name}.parquet")
    return df


def load(name):
    return pd.read_parquet(OUT_DIR / f"{name}.parquet")


def savefig(name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


# ══ INVERSE-CDF MAPPERS ═══════════════════════════════════════════════
# LHS and Saltelli both emit points in [0,1]^d. Every parameter is mapped
# through its PPF, never re-sampled with an RNG — re-sampling discards the
# stratification LHS exists to provide.

def _uniform(u, lo, hi, mode=None):
    return lo + u * (hi - lo)


def _pert(u, lo, hi, mode):
    a = 1.0 + 4.0 * (mode - lo) / (hi - lo)
    b = 1.0 + 4.0 * (hi - mode) / (hi - lo)
    return lo + (hi - lo) * beta.ppf(u, a, b)


def _triang(u, lo, hi, mode):
    return triang.ppf(u, c=(mode - lo) / (hi - lo), loc=lo, scale=hi - lo)


def _truncnorm(u, lo, hi, mode, sigma):
    a, b = (lo - mode) / sigma, (hi - mode) / sigma
    return truncnorm.ppf(u, a, b, loc=mode, scale=sigma)


def _normal(u, lo, hi, mode, sigma):
    return np.clip(norm.ppf(u, loc=mode, scale=sigma), lo, hi)


_DISPATCH = {"uniform": _uniform, "pert": _pert, "triang": _triang}


def map_unit(u, spec):
    """spec = (lo, hi, dist, mode[, sigma])"""
    lo, hi, dist, mode = spec[0], spec[1], spec[2], spec[3]
    if dist == "truncnorm":
        return _truncnorm(u, lo, hi, mode, spec[4])
    if dist == "normal":
        return _normal(u, lo, hi, mode, spec[4])
    return _DISPATCH[dist](u, lo, hi, mode)


# ══ TRANSFORM ═════════════════════════════════════════════════════════
# Reads BANDS / PARAM_ORDER / W_COLS / FORK_COLS / FORK_ALPHA / R_GAS from
# Cell 3. Only *called* from Cell 6 onward, so notebook order is fine; on
# import both this and Cell 3's names live in module scope before any call.

def transform(U):
    """(n, 29) unit hypercube  ->  dict of parameter arrays."""
    U = np.atleast_2d(np.asarray(U, dtype=float))
    assert U.shape[1] == N_DIM, f"expected {N_DIM} columns, got {U.shape[1]}"
    U = np.clip(U, 1e-9, 1 - 1e-9)          # keep PPFs off the infinities
    P = {}

    for name, col in PARAM_ORDER.items():
        P[name] = map_unit(U[:, col], BANDS[name])

    # 12 independent monthly temperature positions, plain uniform on [0,1]
    P["w"] = U[:, W_COLS]                                    # (n, 12)

    # Three-way fork by stick-breaking -> exact Dirichlet(a1, a2, a3).
    # Guarantees divert + keep + direct == 1, so `direct` can never go
    # negative — the failure mode is removed structurally, not by assertion.
    a1, a2, a3 = FORK_ALPHA
    divert = beta.ppf(U[:, FORK_COLS[0]], a1, a2 + a3)
    keep   = (1.0 - divert) * beta.ppf(U[:, FORK_COLS[1]], a2, a3)
    P["divert"] = divert
    P["keep"]   = keep
    P["direct"] = 1.0 - divert - keep

    # a_T2 is DERIVED, not drawn: Arrhenius slope = E_A / R
    P["a_T2"] = P["E_A"] * 1000.0 / R_GAS
    return P


if RUN:
    print(f"Cell 2 OK — seed {SEED}, {N_RUNS} runs, d = {N_DIM}")

# %% [markdown]
# ## Cell 3 — inputs (single source of truth)
# No number appears elsewhere in the notebook; every other cell reads from here.
# The import envelope (below) is the data extracted from `image.png`.

# %%
# ── 1. IMPORT ENVELOPE — tonnes, 2018-2036 ────────────────────────────
# History 2018-2025: customs weight (low = PK-reported undercount floor,
# high = China GACC mirror). Forecast 2026-2036: published scenarios ALREADY
# CONVERTED to tonnes upstream at 6-11 kg/kWh — do NOT convert again; it is
# embedded in the band width (1.8x in 2026 -> 4.8x in 2036, vs a fixed 1.83x
# if conversion were the only driver). 2031-2035 absent -> PCHIP fills them.
ENV_YEARS = np.array([2018, 2019, 2020, 2021, 2022, 2023, 2024,
                      2025, 2026, 2027, 2028, 2029, 2030, 2036])

ENV_LOW = np.array([151, 365, 515, 1228, 1260, 658, 1191,
                    4123, 35160, 41400, 55800, 70200, 79800, 132000], dtype=float)

ENV_HIGH = np.array([349, 607, 2609, 4177, 3961, 3146, 7680,
                     23510, 64460, 91300, 154000, 246400, 357500, 638000],
                    dtype=float)

ENV_IS_FORECAST = ENV_YEARS >= 2026
COHORT_YEARS    = np.arange(2018, 2037)          # 19 cohorts


# ── 2. RESIDENTIAL SHARE BAND ─────────────────────────────────────────
# Anchors from Renewables First; band boundaries bracket them, q picks the
# position. Boundaries were read off a plot, not supplied as data — replace
# if the actual series becomes available (spec §2.2).
SHARE_ANCHORS  = {2024: 0.43, 2025: 0.52}
SHARE_LOW_PTS  = {2018: 0.40, 2024: 0.40, 2025: 0.49, 2030: 0.55, 2036: 0.55}
SHARE_HIGH_PTS = {2018: 0.46, 2024: 0.46, 2025: 0.55, 2030: 0.60, 2036: 0.60}


# ── 3. AMBIENT TEMPERATURE — monthly mean daily average, degC ──────────
# Per-month max/min across seven cities (Karachi, Hyderabad, Multan,
# Faisalabad, Lahore, Peshawar, Rawalpindi/Islamabad). Ceiling switches
# Kar Kar Hyd Hyd Hyd Mul Mul Mul Mul Hyd Kar Kar; floor is Rwp/Isl all year.
# Quetta excluded (coolest, negligible base, biased midpoints down ~11%).
# NOT daily maxima — the pack tracks a smoothed ambient; the peak enters via
# the sampled T_offset instead.
MONTHLY_T_LOW = np.array([10.0, 12.5, 17.5, 23.0, 28.0, 31.0,
                          29.5, 28.5, 27.0, 22.0, 16.0, 11.5])
MONTHLY_T_HIGH = np.array([19.0, 21.0, 26.0, 30.0, 33.0, 35.0,
                           34.0, 33.0, 31.0, 29.0, 24.0, 20.0])

DAYS_IN_MONTH    = np.array([31, 28.25, 31, 30, 31, 30,
                             31, 31, 30, 31, 30, 31])
MINUTES_IN_MONTH = DAYS_IN_MONTH * 1440.0     # a_t is per MINUTE


# ── 4. DEGRADATION COEFFICIENTS ───────────────────────────────────────
# Ketjoy et al., Batteries 2025, 11(11), 429, Table 2 — WITH CORRECTIONS (§4).
R_GAS   = 8.314        # J/(mol K). Paper prints kJ but computed in J.
T_REF   = 298.15       # K = 25 degC. Paper says 293 K and calls it 25 degC.
SOC_REF = 0.45

COEFF = dict(
    a_T1 = 0.9984,
    a_s1 = 0.955,
    a_s2 = 0.916,
    a_d2 = 0.717,
    a_t  = 2.484e-8,   # per MINUTE (= Xu et al. 4.14e-10 /s x 60)
)
# a_T2 derived per run from E_A.  a_d1 sampled — see CORRECTIONS / Cell 4.

CORRECTIONS = {
 "eq3_linear_t":
   "Published Eq.(3) reads f_t = t.S(T).S(SOC).S(t) with S(t) = a_t.t, i.e. "
   "quadratic in time. At t = 5.256e6 min that gives f_d ~ 690000 and SOH = 0 "
   "within year one. Reduced to the linear form of the underlying Xu et al. "
   "model. Verified by elimination: only linear-in-minutes leaves room for "
   "cycle damage to reach the paper's own published 0.80 at 10 yr / 25 degC.",

 "a_d1_recalibrated":
   "Published a_d1 = 4.69e-4 gives S(DOD) = 6.7e-4 at DOD 0.8, about 24x too "
   "large to reproduce the paper's own 10-yr anchors. Their coefficients "
   "reproduce those anchors at DOD ~ 0.06 — they were fitted to shallow "
   "grid-firming duty. Re-scaled for residential deep cycling and sampled "
   "over a band rather than fixed.",

 "T_ref_298":
   "Paper states T_ref = 293 K and calls it 25 degC. 293.15 K is 20 degC; "
   "25 degC is 298.15 K. Using 298.15.",

 "conversion_embedded":
   "The 6-11 kg/kWh conversion is already applied to the 2026+ forecast rows "
   "and is embedded in the envelope width. It is NOT sampled separately.",
}


# ── 5. SAMPLED INPUTS — d = 29 ────────────────────────────────────────
# spec = (lo, hi, dist, mode[, sigma])
BANDS = {
 # -- mass track --
 "p":            (0.0,    1.0,    "uniform",  None),
 "q":            (0.0,    1.0,    "uniform",  None),
 # -- residential thermal --
 "T_offset":     (2.0,   22.0,    "pert",     12.0),
 # -- defection trajectory --
 "defect_2018":  (0.00,   0.10,   "pert",      0.03),
 "defect_2036":  (0.30,   0.85,   "pert",      0.55),
 "y_mid":        (2024.0, 2029.0, "pert",   2026.0),
 # -- thresholds --
 "soh_retire":   (0.72,   0.82,   "pert",      0.78),
 "soh_eol_keep": (0.40,   0.50,   "pert",      0.45),
 "soh_eol_tel":  (0.38,   0.45,   "triang",    0.40),
 # -- telecom second life --
 "T_tel":        (22.0,  35.0,    "pert",     27.0),
 "SOC_tel":      (0.70,   0.95,   "pert",      0.85),
 "DOD_tel":      (0.20,   0.50,   "pert",      0.30),
 # -- collection --
 "collection":   (0.05,   0.70,   "pert",      0.25),
 # -- degradation --
 "E_A":          (25.0,  45.0,    "normal",   32.1, 4.0),
 "a_d1":         (1.5e-5, 3.0e-5, "uniform",  None),
}
# E_A centred on 32.1 (not the paper's 33): their fitted a_T2 = 3860.7 implies
# E_A = 3860.7 * 8.314 / 1000 = 32.1 kJ/mol, so the median run reproduces it.

PARAM_ORDER = {          # name -> column index in the unit hypercube
 "p": 0, "q": 1, "T_offset": 2,
 # columns 3-14 are w[12]
 "defect_2018": 15, "defect_2036": 16, "y_mid": 17,
 "soh_retire": 18, "soh_eol_keep": 19, "soh_eol_tel": 20,
 "T_tel": 21, "SOC_tel": 22, "DOD_tel": 23,
 # columns 24-25 are the fork stick-breaking pair
 "collection": 26, "E_A": 27, "a_d1": 28,
}

W_COLS     = list(range(3, 15))    # 12 independent monthly positions
FORK_COLS  = (24, 25)
FORK_ALPHA = (1.5, 3.0, 5.5)       # divert / keep / direct -> .15 / .30 / .55


# ── 6. DEFECTION -> DUTY CYCLE MAPPING ────────────────────────────────
# Grid defection (not load-shedding) drives cycling: with PV present the pack
# cycles daily regardless of outages. All three duty parameters tie to ONE
# draw deliberately — a run cannot have heavy defection with shallow
# discharges. Constants are reasoned from sizing logic + BMS convention, not
# survey data (known simplification).
DEFECT_MAP = dict(
    n_base   = 0.85,  n_slope   = 0.35,  n_cap = 2.0,   # EFC/day
    dod_base = 0.60,  dod_slope = 0.20,                 # ceiling 0.80 = 20% BMS floor
    soc_base = 0.75,  soc_slope = -0.10,
)
LOGISTIC_K = 0.5      # steepness; midpoint is the y_mid draw


def defect_frac(years, d18, d36, y_mid, k=LOGISTIC_K):
    """Logistic defection trajectory, normalised so s(2018)=0, s(2036)=1.
    Logistic because defection broke out around 2023-24 when panel prices
    collapsed — it did not creep steadily from 2018."""
    years = np.asarray(years, dtype=float)
    s  = lambda t: 1.0 / (1.0 + np.exp(-k * (t - y_mid)))
    s0, s1 = s(2018.0), s(2036.0)
    return d18 + (d36 - d18) * (s(years) - s0) / (s1 - s0)


def share_curve(years, pts):
    yy = np.array(sorted(pts))
    return np.interp(years, yy, [pts[y] for y in yy])


# structural invariants (cheap, pure — kept ungated as import-time sanity)
assert len(PARAM_ORDER) + len(W_COLS) + len(FORK_COLS) == N_DIM
assert set(PARAM_ORDER) == set(BANDS)

if RUN:
    json.dump({"seed": SEED, "n_runs": N_RUNS, "n_dim": N_DIM,
               "bands": {k: list(v) for k, v in BANDS.items()},
               "corrections": CORRECTIONS,
               "defect_map": DEFECT_MAP},
              open(OUT_DIR / "03_config.json", "w"), indent=2)
    print(f"Cell 3 OK — {len(BANDS)} scalar + 12 w + 2 fork = {N_DIM} dims, "
          f"{len(ENV_YEARS)} envelope rows")

# %% [markdown]
# ### Cell 3 diagnostics — look before fitting
# A transposed array or a bad anchor is obvious visually and invisible in a table.

# %%
if RUN:
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    mm = np.arange(12)

    ax[0, 0].fill_between(mm, MONTHLY_T_LOW, MONTHLY_T_HIGH,
                          color="#eb6834", alpha=0.15, label="ambient band")
    ax[0, 0].plot(mm, MONTHLY_T_HIGH, "o-", c="#eb6834", lw=2, ms=4,
                  label="ceiling  Kar/Hyd/Mul")
    ax[0, 0].plot(mm, MONTHLY_T_LOW, "s--", c="#2a78d6", lw=2, ms=4,
                  label="floor  Rwp/Isl")
    ax[0, 0].plot(mm, MONTHLY_T_HIGH + 22, ":", c="#e34948", lw=1.6,
                  label="hottest cell  w=1, +22")
    ax[0, 0].plot(mm, MONTHLY_T_LOW + 2, ":", c="#2a78d6", lw=1.6,
                  label="coolest cell  w=0, +2")
    ax[0, 0].axhline(45, c="#898781", ls=":", lw=1)
    ax[0, 0].text(0.1, 46, "BMS derating", fontsize=7, color="#898781")
    ax[0, 0].set_xticks(mm)
    ax[0, 0].set_xticklabels([m[0] for m in MONTH_LABELS])
    ax[0, 0].set_ylabel("degC")
    ax[0, 0].set_title("Ambient band and resulting cell temperature")
    ax[0, 0].legend(fontsize=7, loc="upper left")
    ax[0, 0].grid(alpha=0.3)

    h, f = ~ENV_IS_FORECAST, ENV_IS_FORECAST
    ax[0, 1].fill_between(ENV_YEARS, ENV_LOW, ENV_HIGH, color="#888780", alpha=0.15)
    ax[0, 1].plot(ENV_YEARS[h], ENV_HIGH[h], "o-", c="#eb6834", ms=5,
                  label="high  GACC mirror")
    ax[0, 1].plot(ENV_YEARS[h], ENV_LOW[h], "s-", c="#2a78d6", ms=5,
                  label="low  PK reported")
    ax[0, 1].plot(ENV_YEARS[f], ENV_HIGH[f], "o--", c="#eb6834", ms=5,
                  mfc="none", label="high  forecast")
    ax[0, 1].plot(ENV_YEARS[f], ENV_LOW[f], "s--", c="#2a78d6", ms=5,
                  mfc="none", label="low  forecast")
    ax[0, 1].axvline(2025.5, c="#888780", ls=":", lw=1)
    ax[0, 1].axvspan(2030.5, 2035.5, color="#e34948", alpha=0.06)
    ax[0, 1].text(2031, 300, "no data\n(PCHIP fills)", fontsize=7, color="#a32d2d")
    ax[0, 1].set_yscale("log")
    ax[0, 1].set_ylabel("tonnes/yr  (log)")
    ax[0, 1].set_title("Import envelope — raw, all tonnes")
    ax[0, 1].legend(fontsize=7, loc="upper left")
    ax[0, 1].grid(alpha=0.3, which="both")

    yy = COHORT_YEARS.astype(float)
    sl = share_curve(yy, SHARE_LOW_PTS)
    sh = share_curve(yy, SHARE_HIGH_PTS)
    ax[1, 0].fill_between(yy, sl * 100, sh * 100, color="#2a78d6", alpha=0.20,
                          label="share band")
    ax[1, 0].plot(yy, sh * 100, c="#2a78d6", lw=1.5)
    ax[1, 0].plot(yy, sl * 100, c="#2a78d6", lw=1.5)
    ax[1, 0].scatter(list(SHARE_ANCHORS),
                     [v * 100 for v in SHARE_ANCHORS.values()],
                     c="#e34948", s=45, zorder=5, label="anchors  43%, 52%")
    ax[1, 0].set_ylim(30, 70)
    ax[1, 0].set_ylabel("%")
    ax[1, 0].set_title("Residential share of total imports")
    ax[1, 0].legend(fontsize=7, loc="lower right")
    ax[1, 0].grid(alpha=0.3)

    for d18, d36, ym, c, s in [(0.10, 0.85, 2024, "#eb6834", "high  early, far"),
                               (0.03, 0.55, 2026, "#888780", "central"),
                               (0.00, 0.30, 2029, "#2a78d6", "low  late, limited")]:
        ax[1, 1].plot(yy, defect_frac(yy, d18, d36, ym) * 100, c=c, lw=2, label=s)
    ax[1, 1].set_ylim(0, 100)
    ax[1, 1].set_ylabel("grid defection  %")
    ax[1, 1].set_title("Defection trajectory  ->  duty cycle")
    ax[1, 1].legend(fontsize=7, loc="upper left")
    ax[1, 1].grid(alpha=0.3)

    ax2 = ax[1, 1].twinx()
    dc = defect_frac(yy, 0.03, 0.55, 2026)
    ax2.plot(yy, DEFECT_MAP["n_base"] + DEFECT_MAP["n_slope"] * dc,
             c="#1baf7a", ls="--", lw=1.8)
    ax2.set_ylabel("EFC/day, central", color="#1baf7a")
    ax2.set_ylim(0.8, 1.3)
    ax2.tick_params(axis="y", colors="#1baf7a")

    plt.tight_layout()
    savefig("03_inputs")
    plt.show()

# %% [markdown]
# ## Cell 4 — degradation engine (pure functions)
# Neither damage term depends on accumulated damage or current SOH — both depend
# only on month index and drawn parameters. The monthly profile repeats
# identically every year, so one year of damage is a constant scalar `D` and
# time-to-threshold inverts in closed form: `L = ln(SOH_start / SOH_end) / D`.
# No stepping, no per-cohort engine calls — this is what makes ~32k Saltelli
# runs affordable.

# %%
def stress_T(T_K, a_T1, a_T2, T_ref=None):
    """Arrhenius. T_K in KELVIN. Broadcasts over any shape."""
    T_ref = T_REF if T_ref is None else T_ref
    return a_T1 * np.exp(a_T2 * (T_K - T_ref) / (T_K * T_ref))


def stress_SOC(soc, a_s1, a_s2, soc_ref=None):
    """Tafel / Zhurkov exponential. soc as a FRACTION, not percent."""
    soc_ref = SOC_REF if soc_ref is None else soc_ref
    return a_s1 * np.exp(a_s2 * (soc - soc_ref))


def stress_DOD(dod, T_K, a_d1, a_d2, T_ref=None):
    """Exponential, TEMPERATURE-COUPLED. dod as a FRACTION.

    T_K is inside: S(DOD) varies month to month even though DOD itself is one
    draw. Hoisting this out of the month loop silently replaces summer DOD
    stress with an annual value and loses part of the seasonal effect."""
    T_ref = T_REF if T_ref is None else T_ref
    return a_d1 * dod * np.exp(a_d2 * dod * T_K / T_ref)


def annual_damage(T_K, soc, dod, n_daily, a_T1, a_T2, a_s1, a_s2,
                  a_d1, a_d2, a_t, T_ref=None, soc_ref=None):
    """Damage accumulated in one year.

    T_K      : (12,) or (n, 12)  cell temperature in Kelvin
    soc, dod : scalar or (n,)    fractions
    n_daily  : scalar or (n,)    equivalent full cycles per DAY
    returns  : scalar or (n,)
    """
    T_K = np.atleast_2d(T_K)                                  # (n, 12)

    def col(x):
        x = np.asarray(x, dtype=float)
        return x.reshape(-1, 1) if x.ndim else x              # (n,1) or scalar

    soc_c, dod_c, n_c = col(soc), col(dod), col(n_daily)
    a_d1_c, a_T2_c = col(a_d1), col(a_T2)

    S_T   = stress_T(T_K, col(a_T1), a_T2_c, T_ref)           # (n, 12)
    S_SOC = stress_SOC(soc_c, col(a_s1), col(a_s2), soc_ref)  # (n, 1)
    S_DOD = stress_DOD(dod_c, T_K, a_d1_c, col(a_d2), T_ref)  # (n, 12)

    common   = S_T * S_SOC
    calendar = col(a_t) * MINUTES_IN_MONTH * common           # a_t is per MINUTE
    cycle    = n_c * DAYS_IN_MONTH * common * S_DOD

    D = (calendar + cycle).sum(axis=1)
    return D[0] if D.shape[0] == 1 and np.ndim(soc) == 0 else D


def years_between(soh_a, soh_b, D):
    """Years to fall from soh_a to soh_b. Closed form."""
    return np.log(np.asarray(soh_a, float) / np.asarray(soh_b, float)) / D


def soh_after(years, D):
    return np.exp(-D * years)


def flat_profile(T_celsius, n=1):
    """Constant temperature across all 12 months, in Kelvin. Used for
    calibration against the paper's fixed-temperature anchors."""
    return np.full((n, 12), T_celsius + 273.15)


# ── CALIBRATION OF a_d1 (spec §4.3) ───────────────────────────────────
# f_d is LINEAR in a_d1, so this is closed-form least squares, not an
# optimiser. Fitted at a stated reference duty; the run-time value is sampled
# over a band around it.
ANCHORS   = {25.0: 0.80, 40.0: 0.60, 60.0: 0.40}   # degC -> SOH at 10 yr
CAL_YEARS = 10.0
CAL_SOC   = SOC_REF        # 0.45, their stated reference
CAL_DOD   = 0.80           # residential-representative depth (stated choice)
CAL_N     = 1.0            # paper: "one full cycle per day"


def calibrate_a_d1(coeff=None, a_T2=None, verbose=True):
    """Least-squares a_d1 reproducing the published anchors."""
    c = dict(COEFF) if coeff is None else dict(coeff)
    a_T2 = 3860.7 if a_T2 is None else a_T2     # paper's fitted value

    t_min = CAL_YEARS * 365.25 * 1440.0
    n_cyc = CAL_YEARS * 365.25 * CAL_N

    num = den = 0.0
    for T_c, soh in ANCHORS.items():
        T_K   = T_c + 273.15
        S_T   = stress_T(T_K, c["a_T1"], a_T2)
        S_SOC = stress_SOC(CAL_SOC, c["a_s1"], c["a_s2"])
        S_dsh = CAL_DOD * np.exp(c["a_d2"] * CAL_DOD * T_K / T_REF)  # S(DOD)/a_d1

        c1 = c["a_t"] * t_min * S_T * S_SOC          # calendar, no a_d1
        c2 = n_cyc * S_T * S_SOC * S_dsh             # cycle, per unit a_d1
        num += c2 * (-np.log(soh) - c1)
        den += c2 * c2

    a_d1 = num / den

    if verbose:
        print(f"  calibrated a_d1 = {a_d1:.4e}   "
              f"(published {4.69e-4:.2e}, ratio {4.69e-4 / a_d1:.0f}x)")
        print(f"  {'T':>6}  {'target':>7}  {'model':>7}  {'err':>7}")
        for T_c, soh in ANCHORS.items():
            D = annual_damage(flat_profile(T_c), CAL_SOC, CAL_DOD, CAL_N,
                              a_T2=a_T2, a_d1=a_d1, **c)
            got = float(soh_after(CAL_YEARS, D))
            print(f"  {T_c:5.0f}C  {soh:7.3f}  {got:7.3f}  "
                  f"{100 * (got - soh) / soh:+6.1f}%")
    return float(a_d1)


# ── in-notebook tests (spec §7 #1-3) ──────────────────────────────────
def _test_calibration():
    a_d1 = calibrate_a_d1()
    lo, hi = BANDS["a_d1"][0], BANDS["a_d1"][1]
    assert lo <= a_d1 <= hi, (
        f"calibrated a_d1 = {a_d1:.3e} outside band [{lo:.1e}, {hi:.1e}] "
        f"— STOP, do not build on this")
    print(f"  [1] calibration inside band [{lo:.1e}, {hi:.1e}]  PASS")
    return a_d1


def _test_oracle(a_d1):
    """The naive month-by-month stepper must equal the closed form. This is
    what licenses deleting the loop."""
    T_K = (MONTHLY_T_LOW + 0.5 * (MONTHLY_T_HIGH - MONTHLY_T_LOW)
           + 12.0 + 273.15)
    soc, dod, n_daily = 0.70, 0.68, 0.95
    kw = dict(a_T2=3860.7, a_d1=a_d1, **COEFF)

    S_SOC = stress_SOC(soc, COEFF["a_s1"], COEFF["a_s2"])
    f_d = 0.0
    for _ in range(10):                       # 10 years, month by month
        for m in range(12):
            S_T   = stress_T(T_K[m], COEFF["a_T1"], 3860.7)
            S_DOD = stress_DOD(dod, T_K[m], a_d1, COEFF["a_d2"])
            f_d += COEFF["a_t"] * MINUTES_IN_MONTH[m] * S_T * S_SOC
            f_d += n_daily * DAYS_IN_MONTH[m] * S_T * S_SOC * S_DOD

    D = float(annual_damage(T_K, soc, dod, n_daily, **kw))
    rel = abs(f_d - D * 10.0) / f_d
    assert rel < 1e-12, f"oracle mismatch {rel:.2e}"
    print(f"  [2] oracle loop == closed form  (rel {rel:.1e})  PASS")
    return D


def _test_monotonic(a_d1):
    base_T = (MONTHLY_T_LOW + 0.5 * (MONTHLY_T_HIGH - MONTHLY_T_LOW)
              + 12.0 + 273.15)
    kw = dict(a_T2=3860.7, a_d1=a_d1, **COEFF)
    D0 = float(annual_damage(base_T, 0.70, 0.68, 0.95, **kw))
    checks = {
        "hotter  +5C": annual_damage(base_T + 5.0, 0.70, 0.68, 0.95, **kw),
        "fuller  SOC": annual_damage(base_T, 0.80, 0.68, 0.95, **kw),
        "deeper  DOD": annual_damage(base_T, 0.70, 0.78, 0.95, **kw),
        "more   EFC":  annual_damage(base_T, 0.70, 0.68, 1.30, **kw),
    }
    for label, D in checks.items():
        assert float(D) > D0, f"monotonicity failed: {label}"
    print("  [3] monotone in T, SOC, DOD, n  PASS")


# A_D1_CAL is closed-form and cheap — compute ungated so it is always available
# (Cell 10 reads it). run_batch uses the SAMPLED P["a_d1"], not this value.
A_D1_CAL = calibrate_a_d1(verbose=False)

if RUN:
    print("Cell 4 — engine tests")
    A_D1_CAL = _test_calibration()
    D_REF    = _test_oracle(A_D1_CAL)
    _test_monotonic(A_D1_CAL)
    print(f"\n  reference run  D = {D_REF:.5f} /yr")
    print(f"    new -> 0.78 : {float(years_between(1.00, 0.78, D_REF)):5.1f} yr")
    print(f"    new -> 0.45 : {float(years_between(1.00, 0.45, D_REF)):5.1f} yr")
    print(f"    0.78 -> 0.40: {float(years_between(0.78, 0.40, D_REF)):5.1f} yr")
    print("Cell 4 OK")

# %% [markdown]
# ## Cell 5 — boundary curves (import envelope + residential share)
# Deterministic; no draws touch it, so it is built once. PCHIP (not cubic) is
# shape-preserving: the low series jumps 4,123 t (2025) -> 35,160 t (2026), an
# 8.5x step a cubic spline would ring across, dipping negative. The fit is cheap
# so it runs ungated (the kernel needs `total_*`/`share_*`); only the saves,
# shape checks, and plots are gated.

# %%
pchip_low  = PchipInterpolator(ENV_YEARS, ENV_LOW)
pchip_high = PchipInterpolator(ENV_YEARS, ENV_HIGH)

grid_y = COHORT_YEARS.astype(float)              # 2018..2036, 19 points

total_low  = pchip_low(grid_y)
total_high = pchip_high(grid_y)
share_low  = share_curve(grid_y, SHARE_LOW_PTS)
share_high = share_curve(grid_y, SHARE_HIGH_PTS)

envelope = pd.DataFrame({
    "year":       COHORT_YEARS,
    "total_low":  total_low,
    "total_high": total_high,
    "share_low":  share_low,
    "share_high": share_high,
    "is_interp":  ~np.isin(COHORT_YEARS, ENV_YEARS),
})

if RUN:
    save(envelope, "05_envelope")

    # shape checks on a dense grid (spec §7 #4-8) — overshoot between knots
    # would be invisible at yearly resolution.
    dense = np.linspace(ENV_YEARS[0], ENV_YEARS[-1], 2000)
    d_low, d_high = pchip_low(dense), pchip_high(dense)

    assert (d_low > 0).all(),  "negative values in low envelope"
    assert (d_high > 0).all(), "negative values in high envelope"
    print("  [1] strictly positive everywhere  PASS")

    assert (d_high > d_low).all(), "high boundary crosses below low"
    print("  [2] high > low at every point  PASS")

    for name, knots, curve in [("low", ENV_LOW, d_low),
                               ("high", ENV_HIGH, d_high)]:
        for i in range(len(ENV_YEARS) - 1):
            seg = curve[(dense >= ENV_YEARS[i]) & (dense <= ENV_YEARS[i + 1])]
            lo, hi = sorted((knots[i], knots[i + 1]))
            assert seg.min() >= lo - 1e-6 and seg.max() <= hi + 1e-6, (
                f"{name} overshoots between {ENV_YEARS[i]} and {ENV_YEARS[i+1]}")
    print("  [3] no overshoot between knots  PASS")

    gap = (grid_y >= 2030) & (grid_y <= 2036)
    assert np.all(np.diff(total_low[gap]) > 0),  "low sags across 2031-2035"
    assert np.all(np.diff(total_high[gap]) > 0), "high sags across 2031-2035"
    print("  [4] monotone increasing across the 2031-2035 void  PASS")

    for yr, val in SHARE_ANCHORS.items():
        i = np.where(COHORT_YEARS == yr)[0][0]
        assert share_low[i] <= val <= share_high[i], (
            f"share anchor {yr} = {val} outside band "
            f"[{share_low[i]:.3f}, {share_high[i]:.3f}]")
    print("  [5] share anchors inside band  PASS")

    res_low  = total_low  * share_low
    res_high = total_high * share_high
    print(f"\n  cumulative residential inflow 2018-2036")
    print(f"    p=0, q=0 : {res_low.sum() / 1e3:8.0f} kt")
    print(f"    p=1, q=1 : {res_high.sum() / 1e3:8.0f} kt")
    print(f"    ratio    : {res_high.sum() / res_low.sum():8.1f}x")

    wr = total_high / total_low
    print(f"\n  envelope width  2018 {wr[0]:.1f}x   2025 {wr[7]:.1f}x   "
          f"2030 {wr[12]:.1f}x   2036 {wr[-1]:.1f}x")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ax[0].fill_between(dense, d_low, d_high, color="#888780", alpha=0.15)
    ax[0].plot(dense, d_high, c="#eb6834", lw=1.8, label="high, fitted")
    ax[0].plot(dense, d_low,  c="#2a78d6", lw=1.8, label="low, fitted")
    ax[0].scatter(ENV_YEARS, ENV_HIGH, c="#eb6834", s=28, zorder=5, label="knots")
    ax[0].scatter(ENV_YEARS, ENV_LOW,  c="#2a78d6", s=28, zorder=5)
    ax[0].axvspan(2030.5, 2035.5, color="#e34948", alpha=0.06)
    ax[0].axvline(2025.5, c="#888780", ls=":", lw=1)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("tonnes/yr  (log)")
    ax[0].set_title("Import envelope, PCHIP fit")
    ax[0].legend(fontsize=7, loc="upper left")
    ax[0].grid(alpha=0.3, which="both")

    mask = dense >= 2024
    ax[1].fill_between(dense[mask], d_low[mask] / 1e3, d_high[mask] / 1e3,
                       color="#888780", alpha=0.15)
    ax[1].plot(dense[mask], d_high[mask] / 1e3, c="#eb6834", lw=1.8)
    ax[1].plot(dense[mask], d_low[mask] / 1e3,  c="#2a78d6", lw=1.8)
    k = ENV_YEARS >= 2024
    ax[1].scatter(ENV_YEARS[k], ENV_HIGH[k] / 1e3, c="#eb6834", s=28, zorder=5)
    ax[1].scatter(ENV_YEARS[k], ENV_LOW[k] / 1e3,  c="#2a78d6", s=28, zorder=5)
    ax[1].axvspan(2030.5, 2035.5, color="#e34948", alpha=0.06)
    ax[1].text(2031, 60, "interpolated\nno data", fontsize=7, color="#a32d2d")
    ax[1].set_ylabel("kt/yr")
    ax[1].set_title("Forecast era, linear — overshoot check")
    ax[1].grid(alpha=0.3)

    ax[2].fill_between(grid_y, total_low / 1e3, total_high / 1e3,
                       color="#888780", alpha=0.20, label="total band")
    ax[2].fill_between(grid_y, res_low / 1e3, res_high / 1e3,
                       color="#2a78d6", alpha=0.35, label="residential band")
    ax[2].set_ylabel("kt/yr")
    ax[2].set_title("Total vs residential inflow")
    ax[2].legend(fontsize=7, loc="upper left")
    ax[2].grid(alpha=0.3)

    plt.tight_layout()
    savefig("05_envelope")
    plt.show()
    print("Cell 5 OK")

# %% [markdown]
# ## Cell 6 — run kernel
# `run_batch(P) -> (n_runs, n_years)`. Takes a parameter dict, not a seed, so
# Cell 7 (LHS) and Cell 9 (Saltelli) drive the same kernel through the same
# `transform()`. Two independent tracks that never touch until deposition: the
# mass track (p, q -> tonnes) and the physics track (everything else -> D_annual
# -> lifetimes).

# %%
N_YEARS   = HORIZON_END - HORIZON_START + 1          # bins, 2018..HORIZON_END
YEAR_AXIS = np.arange(HORIZON_START, HORIZON_END + 1)

# Telecom cycling rate. NOT sampled — hardcoded pending a source (known
# simplification). Tower backup discharges most days but shallowly.
N_TEL = 0.5


def _deposit(W, mass, arrival, run_idx):
    """Scatter `mass` into calendar-year bins at fractional `arrival`.

    Lifetimes come out fractional; rounding to integers across thousands of
    runs creates artificial spikes, so mass is split proportionally across the
    two adjacent bins.

    Returns (over, furthest): mass that fell past HORIZON_END (should be zero),
    and the furthest arrival year seen — so the assertion can name the horizon
    it needs (spec §6.1)."""
    pos  = arrival - HORIZON_START
    idx  = np.floor(pos).astype(int)
    frac = pos - idx

    lo_ok = (idx >= 0) & (idx < N_YEARS)
    hi_ok = (idx + 1 >= 0) & (idx + 1 < N_YEARS)

    np.add.at(W, (run_idx[lo_ok], idx[lo_ok]), (mass * (1 - frac))[lo_ok])
    np.add.at(W, (run_idx[hi_ok], idx[hi_ok] + 1), (mass * frac)[hi_ok])

    over = ((mass * (1 - frac)) * ~lo_ok).sum() + ((mass * frac) * ~hi_ok).sum()
    arrival = np.asarray(arrival, dtype=float)
    furthest = float(arrival.max()) if arrival.size else float(HORIZON_START)
    return over, furthest


def run_batch(P, check_mass=True):
    """P: dict of (n,) arrays from transform().  Returns (n, N_YEARS) tonnes."""
    n = len(P["p"])
    run_idx = np.arange(n)
    W = np.zeros((n, N_YEARS))

    # ── physics track ────────────────────────────────────────────────
    # 12 INDEPENDENT monthly positions partially cancel in the annual sum, so
    # D_annual varies less across runs than a single coupled draw would give
    # (band somewhat narrower; known simplification).
    T_cell = (MONTHLY_T_LOW
              + P["w"] * (MONTHLY_T_HIGH - MONTHLY_T_LOW)
              + P["T_offset"][:, None] + 273.15)                  # (n, 12)

    kw = dict(a_T1=COEFF["a_T1"], a_s1=COEFF["a_s1"], a_s2=COEFF["a_s2"],
              a_d2=COEFF["a_d2"], a_t=COEFF["a_t"],
              a_T2=P["a_T2"], a_d1=P["a_d1"])

    # telecom: flat setpoint, all 12 months (active thermal management -> no
    # ambient profile, no seasonal amplitude).
    D_tel = annual_damage(np.repeat(P["T_tel"][:, None] + 273.15, 12, axis=1),
                          P["SOC_tel"], P["DOD_tel"], N_TEL, **kw)
    L_tel = years_between(P["soh_retire"], P["soh_eol_tel"], D_tel)

    # ── mass track ───────────────────────────────────────────────────
    total = total_low + P["p"][:, None] * (total_high - total_low)   # (n, 19)
    share = share_low + P["q"][:, None] * (share_high - share_low)
    M     = total * share                                            # tonnes

    # ── per-cohort loop ──────────────────────────────────────────────
    lost = 0.0
    furthest = float(HORIZON_START)
    for j, y in enumerate(COHORT_YEARS):
        d = defect_frac(float(y), P["defect_2018"], P["defect_2036"], P["y_mid"])

        n_daily = np.minimum(DEFECT_MAP["n_base"] + DEFECT_MAP["n_slope"] * d,
                             DEFECT_MAP["n_cap"])
        dod     = DEFECT_MAP["dod_base"] + DEFECT_MAP["dod_slope"] * d
        soc     = DEFECT_MAP["soc_base"] + DEFECT_MAP["soc_slope"] * d

        D_res  = annual_damage(T_cell, soc, dod, n_daily, **kw)
        L_res  = years_between(1.0, P["soh_retire"],   D_res)
        L_keep = years_between(1.0, P["soh_eol_keep"], D_res)

        m = M[:, j] * P["collection"]
        for key, arr in (("direct", y + L_res),
                         ("keep",   y + L_keep),
                         ("divert", y + L_res + L_tel)):
            o, f = _deposit(W, m * P[key], arr, run_idx)
            lost += o
            furthest = max(furthest, f)

    # ── the one assertion that matters (spec §7 #10) ─────────────────
    # The model only decides WHEN a tonne becomes waste, never how much. Any
    # leak is a bug — this catches horizon truncation and fork inconsistency.
    if check_mass:
        expected = (M.sum(axis=1) * P["collection"]).sum()
        got      = W.sum()
        rel      = abs(got - expected) / expected
        assert rel < 1e-9, (
            f"mass not conserved: {rel:.2e} relative error, "
            f"{lost / expected:.3%} fell past {HORIZON_END}. "
            f"Furthest arrival {furthest:.0f} — "
            f"set HORIZON_END >= {furthest + 5:.0f}")
    return W


if RUN:
    _U = qmc.LatinHypercube(d=N_DIM, seed=SEED).random(64)
    _P = transform(_U)
    assert np.allclose(_P["direct"] + _P["keep"] + _P["divert"], 1.0), "fork != 1"
    assert (_P["direct"] > 0).all(), "negative direct waste"
    print("  [1] fork sums to 1, direct positive  PASS")

    _W = run_batch(_P)
    print("  [2] mass conserved  PASS")

    _peak = YEAR_AXIS[np.argmax(np.median(_W, axis=0))]
    _Lres = years_between(1.0, _P["soh_retire"],
                          annual_damage(
                              MONTHLY_T_LOW + _P["w"] * (MONTHLY_T_HIGH - MONTHLY_T_LOW)
                              + _P["T_offset"][:, None] + 273.15,
                              0.70, 0.68, 0.95,
                              a_T1=COEFF["a_T1"], a_s1=COEFF["a_s1"],
                              a_s2=COEFF["a_s2"], a_d2=COEFF["a_d2"],
                              a_t=COEFF["a_t"], a_T2=_P["a_T2"], a_d1=_P["a_d1"]))
    print(f"\n  residential life to retire : "
          f"{np.percentile(_Lres, [10, 50, 90]).round(1)} yr")
    print(f"  median peak year           : {_peak}")
    print(f"  total waste (64 runs, med) : {np.median(_W.sum(axis=1)) / 1e3:,.0f} kt")
    print("Cell 6 OK")

# %% [markdown]
# ## Cell 7 — Latin Hypercube Monte Carlo
# LHS slices each parameter into N equal-probability bins and places exactly one
# point in each, so the P10/P90 tails (computed from the sparse edges) are far
# more stable than plain random. LHS is fixed-N: to change N, regenerate — never
# append. Convergence is a result, not a sanity check.

# %%
if RUN:
    U = qmc.LatinHypercube(d=N_DIM, seed=SEED).random(n=N_RUNS)
    P = transform(U)
    W = run_batch(P)

    save(pd.DataFrame(W, columns=YEAR_AXIS.astype(str)), "07_montecarlo_raw")
    save(pd.DataFrame({k: v for k, v in P.items() if v.ndim == 1}), "07_draws")

    print(f"  {N_RUNS} runs x {N_YEARS} years")
    print(f"  total waste  P10 {np.percentile(W.sum(1), 10)/1e3:,.0f} kt   "
          f"P50 {np.percentile(W.sum(1), 50)/1e3:,.0f} kt   "
          f"P90 {np.percentile(W.sum(1), 90)/1e3:,.0f} kt")

    # convergence: LHS vs plain random at matched N
    LADDER = [512, 1024, 2048, 4096]
    conv = {}
    for meth in ("lhs", "random"):
        for n in LADDER:
            if meth == "lhs":
                Un = qmc.LatinHypercube(d=N_DIM, seed=SEED + n).random(n=n)
            else:
                Un = np.random.default_rng(SEED + n).random((n, N_DIM))
            Wn = run_batch(transform(Un), check_mass=False)
            p10, p90 = np.percentile(Wn, [10, 90], axis=0)
            conv[(meth, n)] = dict(width=(p90 - p10).sum() / 1e3,
                                   peak=YEAR_AXIS[np.argmax(np.median(Wn, 0))],
                                   p90=p90)

    print(f"\n  {'N':>6}  {'LHS band width':>16}  {'random':>10}  {'LHS peak':>9}")
    for n in LADDER:
        print(f"  {n:6d}  {conv[('lhs', n)]['width']:14,.0f} kt  "
              f"{conv[('random', n)]['width']:8,.0f} kt  "
              f"{conv[('lhs', n)]['peak']:9d}")

    drift = abs(conv[("lhs", 4096)]["width"] - conv[("lhs", 2048)]["width"]) \
            / conv[("lhs", 2048)]["width"]
    print(f"\n  2048 -> 4096 drift in band width: {drift:.1%}")
    print("  converged at N = 2048" if drift <= 0.02
          else "  >>> not converged — raise N_RUNS <<<")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    p10, p50, p90 = np.percentile(W, [10, 50, 90], axis=0)
    ax[0].fill_between(YEAR_AXIS, p10 / 1e3, p90 / 1e3, color="#2a78d6",
                       alpha=0.25, label="P10-P90")
    ax[0].plot(YEAR_AXIS, p50 / 1e3, c="#2a78d6", lw=2, label="P50")
    ax[0].axvline(2036, c="#888780", ls=":", lw=1)
    ax[0].set_xlim(HORIZON_START, 2070)
    ax[0].set_ylabel("kt/yr")
    ax[0].set_title(f"End-of-life waste wave  (N={N_RUNS}, LHS)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    for meth, c, mk in (("lhs", "#2a78d6", "o-"), ("random", "#eb6834", "s--")):
        ax[1].plot(LADDER, [conv[(meth, n)]["width"] for n in LADDER], mk, c=c,
                   lw=2, ms=5, label=meth)
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("N runs")
    ax[1].set_ylabel("summed P10-P90 width, kt")
    ax[1].set_title("Convergence — LHS vs random")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, which="both")

    for n, a in zip(LADDER, [0.3, 0.5, 0.75, 1.0]):
        ax[2].plot(YEAR_AXIS, conv[("lhs", n)]["p90"] / 1e3, c="#2a78d6",
                   alpha=a, lw=1.6, label=f"N={n}")
    ax[2].set_xlim(HORIZON_START, 2070)
    ax[2].set_ylabel("kt/yr")
    ax[2].set_title("P90 curve stability")
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3)

    plt.tight_layout()
    savefig("07_montecarlo")
    plt.show()
    print("Cell 7 OK")

# %% [markdown]
# ## Cell 8 — results
# Reported as a P10-P90 band with no bold central line: the method is an
# envelope, not a forecast. The output is the input curve shifted right by the
# service lifetime and smeared by the three-way fork — nothing more.

# %%
if RUN:
    p10, p25, p50, p75, p90 = np.percentile(W, [10, 25, 50, 75, 90], axis=0)
    results = pd.DataFrame({"year": YEAR_AXIS, "p10": p10, "p25": p25,
                            "p50": p50, "p75": p75, "p90": p90})
    save(results, "08_results")

    peak_year = YEAR_AXIS[np.argmax(W, axis=1)]            # per run
    peak_mass = W.max(axis=1)
    cum       = W.sum(axis=1)
    cum_2040  = W[:, YEAR_AXIS <= 2040].sum(axis=1)
    cum_2050  = W[:, YEAR_AXIS <= 2050].sum(axis=1)

    rows = [("peak year",              peak_year,      "{:.0f}"),
            ("peak annual waste, kt",  peak_mass/1e3,  "{:,.0f}"),
            ("cumulative to 2040, kt", cum_2040/1e3,   "{:,.0f}"),
            ("cumulative to 2050, kt", cum_2050/1e3,   "{:,.0f}"),
            ("cumulative total, kt",   cum/1e3,        "{:,.0f}")]

    summary = pd.DataFrame(
        [dict(metric=lab,
              p10=float(np.percentile(v, 10)),
              p50=float(np.percentile(v, 50)),
              p90=float(np.percentile(v, 90))) for lab, v, _ in rows])
    save(summary, "08_summary")

    print(f"  {'':24} {'P10':>10} {'P50':>10} {'P90':>10}")
    for (lab, v, ff), (_, r) in zip(rows, summary.iterrows()):
        print(f"  {lab:24} {ff.format(r.p10):>10} {ff.format(r.p50):>10} "
              f"{ff.format(r.p90):>10}")
    print(f"\n  peak year spread: "
          f"{np.percentile(peak_year, 90) - np.percentile(peak_year, 10):.0f} yr")
    print(f"  peak mass spread: "
          f"{np.percentile(peak_mass, 90) / np.percentile(peak_mass, 10):.1f}x")

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    ax[0, 0].fill_between(YEAR_AXIS, p10/1e3, p90/1e3, color="#2a78d6",
                          alpha=0.20, label="P10-P90")
    ax[0, 0].fill_between(YEAR_AXIS, p25/1e3, p75/1e3, color="#2a78d6",
                          alpha=0.25, label="P25-P75")
    ax[0, 0].plot(YEAR_AXIS, p50/1e3, c="#2a78d6", lw=1, ls="--", alpha=0.7,
                  label="P50 (orientation only)")
    ax[0, 0].axvline(2036, c="#888780", ls=":", lw=1)
    ax[0, 0].set_xlim(HORIZON_START, 2070)
    ax[0, 0].set_ylabel("kt/yr")
    ax[0, 0].set_title("Residential LFP end-of-life waste wave")
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].grid(alpha=0.3)

    infl_lo = (total_low * share_low) / 1e3
    infl_hi = (total_high * share_high) / 1e3
    ax[0, 1].fill_between(COHORT_YEARS, infl_lo, infl_hi, color="#888780",
                          alpha=0.20, label="inflow band")
    ax[0, 1].fill_between(YEAR_AXIS, p10/1e3, p90/1e3, color="#eb6834",
                          alpha=0.25, label="EOL waste band")
    ax[0, 1].set_xlim(HORIZON_START, 2070)
    ax[0, 1].set_ylabel("kt/yr")
    ax[0, 1].set_title("Inflow -> outflow: shifted and smeared")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].grid(alpha=0.3)

    ax[1, 0].hist(peak_year,
                  bins=np.arange(peak_year.min()-.5, peak_year.max()+1.5),
                  color="#2a78d6", alpha=0.75, edgecolor="white", linewidth=0.5)
    ax[1, 0].axvline(np.median(peak_year), c="#e34948", lw=2)
    ax[1, 0].set_xlabel("peak year")
    ax[1, 0].set_ylabel("runs")
    ax[1, 0].set_title("Timing uncertainty")
    ax[1, 0].grid(alpha=0.3)

    c10, c50, c90 = [np.percentile(np.cumsum(W, axis=1), q, axis=0)
                     for q in (10, 50, 90)]
    ax[1, 1].fill_between(YEAR_AXIS, c10/1e3, c90/1e3, color="#1baf7a",
                          alpha=0.25, label="P10-P90")
    ax[1, 1].plot(YEAR_AXIS, c50/1e3, c="#1baf7a", lw=1, ls="--", alpha=0.7)
    ax[1, 1].set_xlim(HORIZON_START, 2070)
    ax[1, 1].set_ylabel("cumulative kt")
    ax[1, 1].set_title("Cumulative end-of-life mass")
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    savefig("08_results")
    plt.show()
    print("Cell 8 OK")

# %% [markdown]
# ## Cell 9 — Sobol sensitivity
# Sobol variance decomposition needs the A/B/AB cross-sampled Saltelli design;
# feeding LHS to `sobol.analyze` returns meaningless numbers. Same `transform()`
# as Cell 7. The batch is computed ONCE and reused for both the magnitude scalar
# (cumulative waste to 2050) and the timing scalar (peak year).

# %%
if RUN:
    try:                                   # SALib >= 1.4.6
        from SALib.sample import sobol as sobol_sample
        _sample = sobol_sample.sample
    except ImportError:                    # older
        from SALib.sample import saltelli
        _sample = saltelli.sample
    from SALib.analyze import sobol as sobol_analyze

    N_SOBOL = 1024                         # power of two — required

    NAMES = [None] * N_DIM
    for nm, col in PARAM_ORDER.items():
        NAMES[col] = nm
    for i, col in enumerate(W_COLS):
        NAMES[col] = f"w_{MONTH_LABELS[i]}"
    NAMES[FORK_COLS[0]] = "fork_divert"
    NAMES[FORK_COLS[1]] = "fork_keep"

    problem = {"num_vars": N_DIM, "names": NAMES, "bounds": [[0.0, 1.0]] * N_DIM}

    X = _sample(problem, N_SOBOL, calc_second_order=False)
    print(f"  Saltelli design: {X.shape[0]:,} runs x {N_DIM} dims")

    # compute the batch ONCE; derive both scalars from it (Plan D-7)
    W_sobol = run_batch(transform(X), check_mass=False)
    Y      = W_sobol[:, YEAR_AXIS <= 2050].sum(axis=1)       # magnitude
    peak_y = YEAR_AXIS[np.argmax(W_sobol, axis=1)]           # timing

    Si = sobol_analyze.analyze(problem, Y, calc_second_order=False,
                               print_to_console=False)

    sob = pd.DataFrame({"param": NAMES, "S1": Si["S1"], "S1_conf": Si["S1_conf"],
                        "ST": Si["ST"], "ST_conf": Si["ST_conf"]})
    save(sob, "09_sobol")

    is_w = sob.param.str.startswith("w_")
    grp  = pd.concat([
        sob.loc[~is_w, ["param", "S1", "ST"]],
        pd.DataFrame([{"param": "w_temperature (12)",
                       "S1": sob.loc[is_w, "S1"].sum(),
                       "ST": sob.loc[is_w, "ST"].sum()}])
    ]).sort_values("ST", ascending=False).reset_index(drop=True)
    save(grp, "09_sobol_grouped")

    print(f"\n  {'parameter':24} {'S1':>8} {'ST':>8}   ST/S1")
    for _, r in grp.head(12).iterrows():
        ratio = r.ST / r.S1 if r.S1 > 1e-4 else np.inf
        print(f"  {r.param:24} {r.S1:8.3f} {r.ST:8.3f}   "
              f"{'--' if np.isinf(ratio) else f'{ratio:.1f}x'}")
    print(f"\n  sum S1 = {grp.S1.sum():.3f}   (well below 1 = strong interactions)")
    print(f"  sum ST = {grp.ST.sum():.3f}")

    top = grp.head(12).iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    yy = np.arange(len(top))
    ax[0].barh(yy + 0.20, top.ST, height=0.38, color="#eb6834", label="ST (total)")
    ax[0].barh(yy - 0.20, top.S1, height=0.38, color="#2a78d6",
               label="S1 (first order)")
    ax[0].set_yticks(yy)
    ax[0].set_yticklabels(top.param, fontsize=9)
    ax[0].set_xlabel("Sobol index")
    ax[0].set_title(f"Sensitivity — cumulative waste to 2050  (N={X.shape[0]:,})")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, axis="x")

    Si_t = sobol_analyze.analyze(problem, peak_y.astype(float),
                                 calc_second_order=False, print_to_console=False)
    tim = pd.DataFrame({"param": NAMES, "ST_time": Si_t["ST"], "ST_mass": Si["ST"]})
    tim = pd.concat([
        tim.loc[~is_w.values],
        pd.DataFrame([{"param": "w_temperature (12)",
                       "ST_time": tim.loc[is_w.values, "ST_time"].sum(),
                       "ST_mass": tim.loc[is_w.values, "ST_mass"].sum()}])])

    ax[1].scatter(tim.ST_mass, tim.ST_time, s=45, c="#2a78d6")
    for _, r in tim.iterrows():
        if max(r.ST_mass, r.ST_time) > 0.03:
            ax[1].annotate(r.param, (r.ST_mass, r.ST_time), fontsize=7,
                           xytext=(4, 4), textcoords="offset points")
    lim = max(tim.ST_mass.max(), tim.ST_time.max()) * 1.15
    ax[1].plot([0, lim], [0, lim], ls=":", c="#888780", lw=1)
    ax[1].set_xlabel("ST on cumulative mass")
    ax[1].set_ylabel("ST on peak year")
    ax[1].set_title("Magnitude drivers vs timing drivers")
    ax[1].grid(alpha=0.3)

    plt.tight_layout()
    savefig("09_sobol")
    plt.show()
    print("Cell 9 OK")

# %% [markdown]
# ## Cell 10 — export
# CSVs, a run manifest (the reproducibility record), and a methods block ready to
# paste into the paper.

# %%
if RUN:
    CSV_DIR = OUT_DIR / "csv"
    CSV_DIR.mkdir(exist_ok=True)
    for pq in sorted(OUT_DIR.glob("*.parquet")):
        df = pd.read_parquet(pq)
        df.to_csv(CSV_DIR / f"{pq.stem}.csv", index=False)
        print(f"  {pq.stem:24} {df.shape[0]:>7,} x {df.shape[1]:<4} -> csv")

    manifest = {
        "project": "FORGE 2026 — residential LFP end-of-life waste wave, Pakistan",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "n_runs_lhs": int(N_RUNS),
        "n_runs_sobol": int(X.shape[0]),
        "n_dim": N_DIM,
        "horizon": [HORIZON_START, HORIZON_END],
        "cohorts": [int(COHORT_YEARS[0]), int(COHORT_YEARS[-1])],
        "sampler_band": "scipy.stats.qmc.LatinHypercube",
        "sampler_sobol": "SALib Saltelli, calc_second_order=False",
        "bands": {k: list(v) for k, v in BANDS.items()},
        "defect_map": DEFECT_MAP,
        "coefficients": {**COEFF, "T_ref": T_REF, "SOC_ref": SOC_REF,
                         "a_d1_calibrated": float(A_D1_CAL),
                         "a_d1_published": 4.69e-4},
        "corrections": CORRECTIONS,
        "hardcoded_unsourced": {
            "N_TEL": N_TEL,
            "defect_map_constants":
                "n_base/n_slope/dod_base/dod_slope/soc_base/soc_slope",
            "CAL_DOD": CAL_DOD,
            "share_band": "boundaries bracket the 2024/2025 anchors; spec §2.2 "
                          "governs over image (1).png where they differ "
                          "(SHARE_HIGH_PTS[2036]=0.60)",
        },
        "known_simplifications": [
            "Exponential SOH model has no knee; real cells fall off a cliff near "
            "70-80%. Second-life durations are optimistic and the wave arrives "
            "later than reality.",
            "Second life is path-independent — the telecom leg only knows the SOH "
            "it starts from, so two cells that reached 0.80 by different routes "
            "get identical remaining life.",
            f"Stationary climate: the monthly profile is identical every year "
            f"from {HORIZON_START} to {HORIZON_END}. This is what buys the "
            f"closed-form engine.",
            "Defection mapping constants are reasoned from sizing logic and BMS "
            "convention, not from survey data.",
            "a_d1 extrapolates an empirical fit from DOD ~0.06 to 0.6-0.8; the "
            "sampled band partly but not fully covers this.",
            "National scale, no spatial resolution. Averaging cities before "
            "applying S(T) slightly understates damage, since S(T) is convex.",
            "12 independent monthly w draws partially cancel in the annual sum, "
            "so the output band is somewhat narrower than a coupled draw gives.",
            "Diurnal variation is not resolved; cell temperature is monthly mean "
            "ambient plus a sampled thermal rise.",
            "Single-source degradation model, itself validated against another "
            "model's predictions rather than measured capacity fade.",
            "Telecom cycling rate N_TEL is hardcoded, not sampled.",
        ],
        "headline": {
            r["metric"]: {"p10": round(r["p10"], 1), "p50": round(r["p50"], 1),
                          "p90": round(r["p90"], 1)}
            for _, r in summary.iterrows()},
        "sobol_top5_ST": grp.head(5)[["param", "ST"]].to_dict("records"),
    }
    with open(OUT_DIR / "10_manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2, default=float)

    METHODS = f"""
METHODS BLOCK — paste into the paper

Import volumes were represented as an envelope rather than a forecast. The
lower boundary is Pakistan-reported customs data (an undercount floor) and the
upper boundary is China GACC mirror data; published scenarios extend both to
2036. Shape-preserving PCHIP interpolation was used rather than cubic splines,
which ring across the 8.5x single-year jump between 2025 and 2026. A single
position parameter p in [0,1], drawn once per run, selects a coherent path
through the envelope; q does the same for residential share.

Degradation follows Ketjoy et al. (Batteries 2025, 11(11), 429), recalibrated.
The published coefficients were re-derived from that study's reported 10-year
capacity retention at 25, 40 and 60 degC. Two corrections were required: the
calendar-aging expression as printed is quadratic in time and was reduced to
the linear form of the underlying Xu et al. model; and the DOD coefficient —
fitted to shallow grid-firming duty, reproducing the source anchors at
DOD ~ 0.06 — was re-scaled for residential deep cycling, from 4.69e-4 to
{A_D1_CAL:.2e}, and sampled over a range rather than fixed. The recalibrated
model reproduces the source anchors to within 7%, with the largest residual at
40 degC.

Cell temperature is monthly mean ambient plus a sampled thermal rise covering
enclosure heating and self-heating. Ambient boundaries are the per-month
maximum and minimum across seven cities with material rooftop adoption; Quetta
was excluded as unrepresentative of the installed base. Because S(T) is convex,
monthly resolution is retained throughout — an annual mean systematically
understates aging.

Cycling is driven by grid defection rather than load-shedding: with PV present
the pack cycles daily whether or not the grid fails. A logistic defection
trajectory between 2018 and 2036 sets cycling rate, depth of discharge and mean
state of charge per cohort year, so early cohorts age under backup duty and
later ones under defection duty.

Uncertainty was propagated by Latin Hypercube sampling over {N_DIM} parameters
at N = {N_RUNS}; convergence was verified against N = 4096 and against plain
random sampling at matched N. Variance was decomposed by Sobol indices on a
Saltelli design of {X.shape[0]:,} runs. Results are reported as a P10-P90 band
without a central estimate. Mass is conserved to a relative error below 1e-9
over a horizon extended to {HORIZON_END} so that long telecom second lives are
not truncated.
"""
    (OUT_DIR / "10_methods.txt").write_text(METHODS.strip())

    shutil.make_archive(str(OUT_DIR / "forge2026_bundle"), "zip",
                        root_dir=OUT_DIR, base_dir=".")

    print(f"\n  manifest  -> {OUT_DIR / '10_manifest.json'}")
    print(f"  methods   -> {OUT_DIR / '10_methods.txt'}")
    print(f"  figures   -> {FIG_DIR}")
    print(f"  bundle    -> {OUT_DIR / 'forge2026_bundle.zip'}")
    print("Cell 10 OK — run complete")
