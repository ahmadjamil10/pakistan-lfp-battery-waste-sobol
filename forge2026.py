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
# ways — discard / kept-in-place / telecom second life — producing an
# annual end-of-life waste curve. Uncertainty is propagated by Latin-Hypercube
# Monte Carlo over 32 parameters; Sobol indices identify the drivers.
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
N_DIM         = 32            # 30 scalar + 2 fork  (S11 collapsed w[12] -> 2)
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


FIG_DPI = 600            # publication raster; 150 was screen-only


def savefig(name, dpi=None):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / f"{name}.png", dpi=dpi or FIG_DPI,
                bbox_inches="tight")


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
# Reads BANDS / PARAM_ORDER / FORK_COLS / FORK_ALPHA / Q_BETA / R_GAS from
# Cell 3. Only *called* from Cell 6 onward, so notebook order is fine; on
# import both this and Cell 3's names live in module scope before any call.

def transform(U):
    """(n, 32) unit hypercube  ->  dict of parameter arrays."""
    U = np.atleast_2d(np.asarray(U, dtype=float))
    assert U.shape[1] == N_DIM, f"expected {N_DIM} columns, got {U.shape[1]}"
    U = np.clip(U, 1e-9, 1 - 1e-9)          # keep PPFs off the infinities
    P = {}

    for name, col in PARAM_ORDER.items():
        P[name] = map_unit(U[:, col], BANDS[name])

    # --- S8: q is DERIVED from p plus an independent residual (see Q_BETA)
    P["q"] = Q_BETA * P["p"] + (1.0 - Q_BETA) * P["q_resid"]

    # --- S11: one shared climate position, months deviate around it.
    # Twelve independent draws partially cancelled in the annual sum; a shared
    # draw with a spread term keeps the coupling and costs 2 dims, not 12.
    _dev = (np.arange(12) - 5.5) / 5.5                       # -1 .. +1 shape
    P["w"] = np.clip(P["w_shared"][:, None]
                     + P["w_spread"][:, None] * _dev[None, :], 0.0, 1.0)

    # --- fork (S10 coupling dropped: it only created a phantom Sobol index)
    a1, a2, a3 = FORK_ALPHA
    divert = beta.ppf(U[:, FORK_COLS[0]], a1, a2 + a3)
    keep   = (1.0 - divert) * beta.ppf(U[:, FORK_COLS[1]], a2, a3)
    P["divert"] = divert
    P["keep"]   = keep
    P["discard"] = 1.0 - divert - keep

    # a_T2 is DERIVED, not drawn: Arrhenius slope = E_A / R
    P["a_T2"] = P["E_A"] * 1000.0 / R_GAS
    return P


if RUN:
    print(f"Cell 2 OK — seed {SEED}, {N_RUNS} runs, d = {N_DIM}")

# %% [markdown]
# ## Cell 3 — inputs (single source of truth)
# No number appears elsewhere in the notebook; every other cell reads from here.
# The import envelope (below) is the data extracted from `data/import_envelope_table.png`.

# %%
# ── 1. IMPORT ENVELOPE — tonnes, 2018-2036 ────────────────────────────
# History 2018-2025: customs weight (low = PK-reported undercount floor,
# high = China GACC mirror), reported as mass, used as-is.
# Forecast 2026-2036: Shah (2026) Table 7 publishes ENERGY, not mass. Low =
# his Scenario 1 (Low), high = his Scenario 3 (High). The GWh -> tonnes
# conversion is applied HERE, explicitly, so it is visible and auditable.
# CONV_LO/CONV_HI are pack mass per unit energy, measured from the datasheets
# of the eight residential LFP products IEEFA Table 18 lists for Pakistan
# (8.33-11.25 kg/kWh across 13 readings; bounds widened slightly).
# 2031-2035 absent -> PCHIP fills them.
CONV_LO, CONV_HI = 8.0, 11.5           # kg/kWh, finished residential pack

ENV_YEARS = np.array([2018, 2019, 2020, 2021, 2022, 2023, 2024,
                      2025, 2026, 2027, 2028, 2029, 2030, 2036])

# Shah (2026) Table 7, GWh/yr. NaN where the year is historical.
FCST_GWH_LOW = np.array([np.nan] * 8 + [5.86, 6.9, 9.3, 11.7, 13.3, 22.0])
FCST_GWH_HIGH = np.array([np.nan] * 8 + [5.86, 8.3, 14.0, 22.4, 32.5, 58.0])

_HIST_LOW = np.array([151, 365, 515, 1228, 1260, 658, 1191, 4123], dtype=float)
_HIST_HIGH = np.array([349, 607, 2609, 4177, 3961, 3146, 7680, 23510], dtype=float)

ENV_LOW = np.concatenate([_HIST_LOW, FCST_GWH_LOW[8:] * 1e3 * CONV_LO])
ENV_HIGH = np.concatenate([_HIST_HIGH, FCST_GWH_HIGH[8:] * 1e3 * CONV_HI])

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
R_GAS   = 8.314        # J/(mol K)
BMS_T   = 45.0         # degC — S14: above this the BMS throttles current. Paper prints kJ but computed in J.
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

 "conversion_explicit":
   "Forecast years 2026-2036 are stored as energy (Shah 2026, Table 7, GWh) "
   "and converted to mass here at CONV_LO = 8.0 and CONV_HI = 11.5 kg/kWh "
   "(datasheets of the residential LFP products listed by IEEFA). The low "
   "forecast is paired with the light pack and the high forecast with the "
   "heavy pack; the conversion is not sampled separately.",
}


# ── 5. SAMPLED INPUTS — d = 32 ────────────────────────────────────────
# spec = (lo, hi, dist, mode[, sigma])
#
# S11: the 12 independent monthly positions collapsed to ONE shared position
# plus a spread term. Twelve independent draws partially cancelled in the
# annual sum, narrowing the band; they also cost 12 of 29 dimensions for a
# summed ST of ~0.002. This frees 10 dimensions for the structural terms.
BANDS = {
 # -- mass track --
 "p":            (0.0,    1.0,    "uniform",  None),
 "q_resid":      (0.0,    1.0,    "uniform",  None),   # S8 residual, q derived
 "m_jitter_sd":  (0.00,   0.12,   "pert",      0.05),   # S9 per-year tonnage noise
 # -- residential thermal --
 "T_offset":     (2.0,   22.0,    "pert",     12.0),
 "w_shared":     (0.0,    1.0,    "uniform",  None),    # S11 one climate draw
 "w_spread":     (0.0,    0.35,   "pert",      0.12),   # S11 month-to-month
 "warming_rate": (0.10,   0.60,   "normal",    0.30, 0.10),  # S5 degC/decade
 # -- defection trajectory --
 "defect_2018":  (0.00,   0.10,   "pert",      0.03),
 "defect_2036":  (0.30,   0.85,   "pert",      0.55),
 "y_mid":        (2024.0, 2029.0, "pert",   2026.0),
 # -- thresholds (S3: soh_retire now drifts across cohorts) --
 "soh_retire18": (0.70,   0.80,   "pert",      0.75),
 "soh_retire36": (0.62,   0.76,   "pert",      0.70),
 "soh_eol_keep": (0.40,   0.50,   "pert",      0.45),
 "soh_eol_tel":  (0.38,   0.45,   "triang",    0.40),
 # -- telecom second life (S4: duty now grows with network build-out) --
 "T_tel":        (22.0,  35.0,    "pert",     27.0),
 "SOC_tel":      (0.70,   0.95,   "pert",      0.85),
 "DOD_tel":      (0.20,   0.50,   "pert",      0.30),
 "N_tel_base":   (0.30,   0.90,   "pert",      0.50),   # S4 was hardcoded 0.5
 "N_tel_growth": (0.00,   0.60,   "pert",      0.25),   # S4 fractional rise
 "refurb_gain":  (0.00,   0.08,   "pert",      0.03),   # re-grade at transfer
 # -- fork timing (S2) --
 "divert_mid":   (2026.0, 2034.0, "pert",   2030.0),    # S2 ramp midpoint
 # -- collection (S12: per-stream recovery differs) --
 # S1 -- collection is a POLICY variable, not an uncertain physical one, so
 # it is not sampled over a single wide band. These two columns are plain
 # positions in [0,1]; each named scenario maps them through its OWN tight
 # PERT (see COLL_SCENARIOS), so one run carries a position within all three
 # scenarios at once and differences between scenarios are pure policy, not
 # sampling noise.
 "coll_u1":      (0.0,    1.0,    "uniform",  None),    # position: mature rate
 "coll_u2":      (0.0,    1.0,    "uniform",  None),    # position: ramp midpoint
 "coll_mult_keep":   (0.30, 0.90, "pert",      0.55),   # died in place
 "coll_mult_divert": (0.80, 1.30, "pert",      1.10),   # commercial channel
 # -- losses and derating --
 "early_loss":   (0.00,   0.08,   "pert",      0.03),   # S13 infant mortality
 "derate_frac":  (0.30,   0.90,   "pert",      0.60),   # S14 cycle throttling
 # -- fleet heterogeneity --
 "life_cv":      (0.08,   0.30,   "pert",      0.18),   # S6 lognormal CV
 # -- degradation --
 "E_A":          (25.0,  45.0,    "normal",   32.1, 4.0),
 "a_d1":         (1.5e-5, 3.0e-5, "uniform",  None),
}
# E_A centred on 32.1 (not the paper's 33): their fitted a_T2 = 3860.7 implies
# E_A = 3860.7 * 8.314 / 1000 = 32.1 kJ/mol, so the median run reproduces it.

PARAM_ORDER = {          # name -> column index in the unit hypercube
 "p": 0, "q_resid": 1, "m_jitter_sd": 2,
 "T_offset": 3, "w_shared": 4, "w_spread": 5, "warming_rate": 6,
 "defect_2018": 7, "defect_2036": 8, "y_mid": 9,
 "soh_retire18": 10, "soh_retire36": 11,
 "soh_eol_keep": 12, "soh_eol_tel": 13,
 "T_tel": 14, "SOC_tel": 15, "DOD_tel": 16,
 "N_tel_base": 17, "N_tel_growth": 18, "refurb_gain": 19,
 "divert_mid": 20,
 # columns 21-22 are the fork stick-breaking pair
 "coll_u1": 23, "coll_u2": 24,
 "coll_mult_keep": 25, "coll_mult_divert": 26,
 "early_loss": 27, "derate_frac": 28, "life_cv": 29,
 "E_A": 30, "a_d1": 31,
}

FORK_COLS  = (21, 22)
FORK_ALPHA = (1.5, 3.0, 5.5)       # divert / keep / discard -> .15 / .30 / .55

# ── S8 as REPARAMETERISATION, not correlation ─────────────────────────
# Sobol's variance decomposition is only orthogonal for INDEPENDENT inputs.
# Correlating q with p via a copula made `collection` score ST 0.34 on peak
# year despite never being read inside run_batch — the index was reporting the
# fork's influence under collection's name.
#
# So the dependence moves out of the input distribution and into the model:
#   q = Q_BETA * p + (1 - Q_BETA) * q_resid
# `p` and `q_resid` are independent, so Sobol is valid with no caveat, and
# p's index now legitimately includes its effect flowing THROUGH share —
# which is the causal claim ("an import boom is a residential boom").
# q_resid carries share uncertainty independent of volume.
#
# Q_BETA = 0.33 gives corr(p, q) ~= 0.45, the copula's old target.
Q_BETA = 0.33

# S10 (collection -> divert) is DROPPED. `collection` is applied at analysis
# time, outside the kernel, so that coupling's only effect on the decomposition
# was a phantom index.


# ── 6. DEFECTION -> DUTY CYCLE MAPPING ────────────────────────────────
# Grid defection (not load-shedding) drives cycling: with PV present the pack
# cycles daily regardless of outages. All three duty parameters tie to ONE
# draw deliberately — a run cannot have heavy defection with shallow
# discharges. Constants are reasoned from sizing logic + BMS convention, not
# survey data (known simplification).
# S15 — the solar cycle is one discharge per day, but multi-hour load shedding
# adds EVENING discharges on top of it, when PV is not generating. The old
# 0.85-1.20 EFC/day band admitted no shedding at all. Widened to 0.70-1.90 so
# the band spans "PV only, no shedding" through "PV plus heavy shedding".
# Still reasoned, not sourced: the shedding-hours data hunt is outstanding.
DEFECT_MAP = dict(
    n_base   = 0.70,  n_slope   = 1.20,  n_cap = 2.4,   # EFC/day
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
assert len(PARAM_ORDER) + len(FORK_COLS) == N_DIM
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
# No stepping, no per-cohort engine calls — this is what makes the 139,264
# Saltelli runs affordable.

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
                  a_d1, a_d2, a_t, T_ref=None, soc_ref=None,
                  derate_frac=None):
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

    # S14 — BMS derating. Throttling reduces CURRENT, not temperature: the cell
    # still sits hot and still ages on the shelf, it just cycles less while it
    # does. So the multiplier lands on the cycle term only. Clamping T_K here
    # instead would understate calendar damage and be wrong physics.
    if derate_frac is not None:
        hot   = T_K > (BMS_T + 273.15)
        cycle = cycle * np.where(hot, col(derate_frac), 1.0)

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


# S6 — fleet heterogeneity. Within one cohort, packs do NOT all die in the same
# year: installers, enclosures, siting and usage differ. Damage is smeared with
# a lognormal of median D and coefficient of variation `life_cv`, evaluated at
# N_SMEAR equal-weight midpoint quantiles. Weights sum to 1, so mass is
# conserved exactly and the closed form survives.
N_SMEAR = 7
_SMEAR_Q = (np.arange(N_SMEAR) + 0.5) / N_SMEAR
_SMEAR_Z = norm.ppf(_SMEAR_Q)                       # (N_SMEAR,)

# S9 — per-year roughness. Applied to TONNAGE, not to the envelope position.
# Position jitter had to be bounded to [0, 1], and clipping made it one-sided
# at the envelope edges, biasing M inward. Tonnage has no such bound, and
# reporting noise is what S9 actually represents: customs figures wobble
# year to year, the underlying envelope does not.
#
# The pattern is centred per run (mean exactly zero across the 19 cohorts), so
# a run's TOTAL mass is unchanged and only its distribution across years moves.
# Deterministic in p, so LHS stratification and the Saltelli design survive.
_JIT_PRIMES = np.array([7, 11, 13, 17, 19, 23, 29, 31, 37, 41,
                        43, 47, 53, 59, 61, 67, 71, 73, 79], dtype=float)

TEL_GATE_LO = 0.68      # S-gate: telecom rejects below this SOH
TEL_GATE_HI = 0.72      # ...and accepts fully above this (soft ramp between)


def cohort_mass(P):
    """Residential tonnes entering service, per run per cohort year -> (n, 19).

    THE single definition of cohort mass. `run_batch` and the mass-conservation
    test must both call this — recomputing it independently is how the S9
    jitter silently desynchronised the two (the test predated the jitter and
    rebuilt M from a flat `p`, so `expected` and the kernel disagreed by the
    jitter's non-zero sum over the 19 cohorts).

    S9: multiplicative, mean-zero per run reporting noise on tonnage. Applied
    to mass rather than to envelope position, so there is no [0, 1] bound to
    clip against and no edge bias; a run's total is preserved exactly.
    """
    jit   = 2.0 * (np.modf(P["p"][:, None] * _JIT_PRIMES[None, :])[0] - 0.5)
    total = total_low + P["p"][:, None] * (total_high - total_low)  # (n, 19)
    share = share_low + P["q"][:, None] * (share_high - share_low)
    M     = total * share
    # Centre MASS-WEIGHTED, not unweighted: cohort mass is concentrated in the
    # late years (2036 alone is ~14% of the total), so an unweighted mean-zero
    # pattern still shifts the run total. This makes sum(M*jit) exactly zero.
    jit -= (M * jit).sum(axis=1, keepdims=True) / M.sum(axis=1, keepdims=True)
    return M * (1.0 + P["m_jitter_sd"][:, None] * jit)              # tonnes


def run_batch(P, check_mass=True, by_stream=False):
    """P: dict of (n,) arrays from transform().  Returns (n, N_YEARS) tonnes."""
    n = len(P["p"])
    run_idx = np.arange(n)
    W = np.zeros((n, N_YEARS))
    # S12 needs arisings resolved BY STREAM: a pack that died in place is far
    # harder to recover than one actively swapped out, so the three streams
    # carry different collection multipliers at analysis time.
    WS = {k: np.zeros((n, N_YEARS)) for k in ("discard", "keep", "divert")}          if by_stream else None

    kw = dict(a_T1=COEFF["a_T1"], a_s1=COEFF["a_s1"], a_s2=COEFF["a_s2"],
              a_d2=COEFF["a_d2"], a_t=COEFF["a_t"],
              a_T2=P["a_T2"], a_d1=P["a_d1"])

    # base cell temperature from the shared climate position (S11)
    T_base = (MONTHLY_T_LOW
              + P["w"] * (MONTHLY_T_HIGH - MONTHLY_T_LOW)
              + P["T_offset"][:, None])                          # (n, 12) degC

    # ── mass track (S9 jitter lives in cohort_mass) ──────────────────
    M = cohort_mass(P)                                              # (n, 19)

    # lognormal smear parameters (S6)
    sig   = np.sqrt(np.log(1.0 + P["life_cv"] ** 2))                # (n,)
    _mult = np.exp(sig[:, None] * _SMEAR_Z[None, :])                # (n, K)

    lost = 0.0
    furthest = float(HORIZON_START)
    for j, y in enumerate(COHORT_YEARS):
        yf = float(y)
        d  = defect_frac(yf, P["defect_2018"], P["defect_2036"], P["y_mid"])

        n_daily = np.minimum(DEFECT_MAP["n_base"] + DEFECT_MAP["n_slope"] * d,
                             DEFECT_MAP["n_cap"])
        dod     = DEFECT_MAP["dod_base"] + DEFECT_MAP["dod_slope"] * d
        soc     = DEFECT_MAP["soc_base"] + DEFECT_MAP["soc_slope"] * d

        # S5 — warming applied at install year. Conservative: a pack also warms
        # during its service life, which this does not credit.
        dT     = P["warming_rate"] * (yf - HORIZON_START) / 10.0
        T_cell = T_base + dT[:, None] + 273.15

        D_res = annual_damage(T_cell, soc, dod, n_daily,
                              derate_frac=P["derate_frac"], **kw)

        # S3 — retirement threshold drifts across cohorts
        frac_y = (yf - 2018.0) / (2036.0 - 2018.0)
        soh_ret = P["soh_retire18"] + frac_y * (P["soh_retire36"]
                                                - P["soh_retire18"])

        # S4 — telecom duty grows as networks build out
        n_tel  = P["N_tel_base"] * (1.0 + P["N_tel_growth"] * frac_y)
        D_tel  = annual_damage(
            np.repeat(P["T_tel"][:, None] + 273.15, 12, axis=1),
            P["SOC_tel"], P["DOD_tel"], n_tel, **kw)

        # refurbishment re-grades the pack at transfer, and scraps the modules
        # it replaces — that mass leaves the divert stream immediately.
        soh_tel0 = np.minimum(soh_ret + P["refurb_gain"], 0.95)
        L_tel    = years_between(soh_tel0, P["soh_eol_tel"], D_tel)

        # S2 — diversion ramps in with the second-life market
        ramp = 1.0 / (1.0 + np.exp(-0.8 * (yf - P["divert_mid"])))
        # telecom feasibility gate, soft between TEL_GATE_LO and TEL_GATE_HI
        elig = np.clip((soh_tel0 - TEL_GATE_LO) / (TEL_GATE_HI - TEL_GATE_LO),
                       0.0, 1.0)

        div_ok   = P["divert"] * ramp * elig
        div_send = div_ok * (1.0 - P["refurb_gain"])
        div_drop = div_ok * P["refurb_gain"]            # scrapped at transfer
        keep_f   = P["keep"]
        discard_f = 1.0 - div_send - div_drop - keep_f   # absorbs rejected mass

        # S13 — infant mortality / theft / early failure, scrapped almost at once
        surv = 1.0 - P["early_loss"]
        m    = M[:, j]
        o, f = _deposit(W, m * P["early_loss"], np.full(n, yf + 1.0), run_idx)
        if by_stream:                       # early loss is scrapped, not reused
            _deposit(WS["discard"], m * P["early_loss"],
                     np.full(n, yf + 1.0), run_idx)
        lost += o
        furthest = max(furthest, f)

        # S6 — smear every residential-clock stream over the lognormal
        for k in range(N_SMEAR):
            Dk     = D_res * _mult[:, k]
            L_res  = years_between(1.0, soh_ret,            Dk)
            L_keep = years_between(1.0, P["soh_eol_keep"],  Dk)
            wk     = surv / N_SMEAR
            for _sk, frac_arr, arr in (("discard", discard_f + div_drop, y + L_res),
                                       ("keep",   keep_f,              y + L_keep),
                                       ("divert", div_send,            y + L_res + L_tel)):
                o, f = _deposit(W, m * frac_arr * wk, arr, run_idx)
                if by_stream:
                    _deposit(WS[_sk], m * frac_arr * wk, arr, run_idx)
                lost += o
                furthest = max(furthest, f)

    # ── the one assertion that matters (spec §7 #10) ─────────────────
    # The model only decides WHEN a tonne becomes waste, never how much. Any
    # leak is a bug — this catches horizon truncation and fork inconsistency.
    if check_mass:
        expected = M.sum(axis=1).sum()
        got      = W.sum()
        rel      = abs(got - expected) / expected
        assert rel < 1e-9, (
            f"mass not conserved: {rel:.2e} relative error, "
            f"{lost / expected:.3%} fell past {HORIZON_END}. "
            f"Furthest arrival {furthest:.0f} — "
            f"set HORIZON_END >= {furthest + 5:.0f}")
    return (W, WS) if by_stream else W


if RUN:
    _U = qmc.LatinHypercube(d=N_DIM, seed=SEED).random(64)
    _P = transform(_U)
    assert np.allclose(_P["discard"] + _P["keep"] + _P["divert"], 1.0), "fork != 1"
    assert (_P["discard"] > 0).all(), "negative discard waste"
    print("  [1] fork sums to 1, discard positive  PASS")

    _W = run_batch(_P)
    print("  [2] mass conserved  PASS")

    _peak = YEAR_AXIS[np.argmax(np.median(_W, axis=0))]
    _Lres = years_between(1.0, _P["soh_retire18"],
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
    print(f"  arisings (64 runs, med)    : {np.median(_W.sum(axis=1)) / 1e3:,.0f} kt")
    print("Cell 6 OK")

# S1 — collection is NOT a constant. Recovery infrastructure is near-absent
# today and improves over decades, so the rate that applies to a tonne depends
# on the year that tonne ARISES. `collection` is the asymptotic (mature) rate;
# the ramp runs from COLL_FLOOR x that rate, through the sampled midpoint.
# S12 — and it differs by stream: a pack that died in place is harder to
# recover than one actively swapped out through a dealer.
COLL_FLOOR = 0.15          # fraction of the mature rate in force in 2018
COLL_K     = 0.18          # logistic steepness, ~25 yr from floor to plateau

# Three named policy scenarios, each with its OWN uncertainty. Ranges barely
# touch so the bands stay distinct. c_inf is the mature recovery rate, t_mid
# the year the ramp is half way up. The ranges are anchored on instruments,
# not round numbers: Low is informal-sector-only recovery of a chemistry with
# poor scrap value; Medium is an EPR legislated in the mid-2030s maturing over
# a decade; High is an EU-Batteries-Regulation-like trajectory started now.
COLL_SCENARIOS = {
    "Low":    dict(c_inf=(0.04, 0.10, 0.18), t_mid=(2046.0, 2052.0, 2060.0),
                   colour="#e34948", note="business as usual, no EPR"),
    "Medium": dict(c_inf=(0.22, 0.35, 0.48), t_mid=(2038.0, 2042.0, 2048.0),
                   colour="#eb9c34", note="EPR legislated mid-2030s"),
    "High":   dict(c_inf=(0.50, 0.65, 0.78), t_mid=(2031.0, 2035.0, 2040.0),
                   colour="#1baf7a", note="ambitious EPR, started now"),
}
SOBOL_SCENARIO = "Medium"      # which scenario the collected-mass Sobol uses


def collection_curve(P, scenario):
    """(n, N_YEARS) collection rate by ARISING year, under one scenario."""
    sc    = COLL_SCENARIOS[scenario]
    c_inf = map_unit(P["coll_u1"], (*sc["c_inf"][::2], "pert", sc["c_inf"][1]))
    t_mid = map_unit(P["coll_u2"], (*sc["t_mid"][::2], "pert", sc["t_mid"][1]))
    ramp = 1.0 / (1.0 + np.exp(-COLL_K * (YEAR_AXIS[None, :] - t_mid[:, None])))
    r0   = 1.0 / (1.0 + np.exp(-COLL_K * (HORIZON_START - t_mid)))[:, None]
    ramp = (ramp - r0) / (1.0 - r0)                      # 0 at 2018, ->1 late
    return c_inf[:, None] * (COLL_FLOOR + (1.0 - COLL_FLOOR) * ramp)


def collected_by_stream(WS, P, scenario):
    """Time ramp (S1, scenario-specific) x per-stream multipliers (S12)."""
    base = collection_curve(P, scenario)
    mult = {"discard": 1.0,
            "keep":   P["coll_mult_keep"][:, None],
            "divert": P["coll_mult_divert"][:, None]}
    return {k: WS[k] * np.clip(base * mult[k], 0.0, 1.0) for k in WS}


def collected_total(WS, P, scenario):
    return sum(collected_by_stream(WS, P, scenario).values())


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

    # W_arisings is every tonne reaching end of life. Collection is a policy
    # lever applied here, not inside the kernel, so the uncollected stream
    # (the burden the thesis is about) stays visible.
    W_arisings, WS = run_batch(P, by_stream=True)

    # Arisings are IDENTICAL across collection scenarios — collection is a
    # multiplier applied afterwards, it cannot move when a tonne arises. What
    # differs is how much is captured, and WHEN: a late ramp under-collects the
    # early wave, so the collected stream peaks years after arisings do.
    COLL = {k: collected_total(WS, P, k) for k in COLL_SCENARIOS}
    W_collected   = COLL[SOBOL_SCENARIO]
    W_uncollected = W_arisings - W_collected

    # Plot horizon follows the data: last year holding >0.1% of peak P90 flow,
    # so a stream that runs to the 2090s is actually visible instead of being
    # cut off at a hardcoded 2070.
    _p90a = np.percentile(W_arisings, 90, axis=0)
    _live = YEAR_AXIS[_p90a > _p90a.max() * 1e-3]
    PLOT_END = int(min(HORIZON_END, (_live.max() if _live.size else 2070) + 5))
    print(f"  plot horizon -> {PLOT_END}  (streams still active to {_live.max()})")

    save(pd.DataFrame(W_arisings, columns=YEAR_AXIS.astype(str)), "07_montecarlo_raw")
    save(pd.DataFrame({k: v for k, v in P.items() if v.ndim == 1}), "07_draws")

    print(f"  {N_RUNS} runs x {N_YEARS} years")
    print(f"  arisings     P10 {np.percentile(W_arisings.sum(1), 10)/1e3:,.0f} kt"
          f"   P50 {np.percentile(W_arisings.sum(1), 50)/1e3:,.0f} kt"
          f"   P90 {np.percentile(W_arisings.sum(1), 90)/1e3:,.0f} kt")
    print()
    print("  collection scenario          collected kt (P10-P90)"
          "   uncollected   collected peak")
    for _k, _sc in COLL_SCENARIOS.items():
        _c = COLL[_k]
        _u = 100.0 * (1.0 - _c.sum() / W_arisings.sum())
        _pk = np.median(YEAR_AXIS[np.argmax(_c, axis=1)])
        print(f"  {_k + ' (' + _sc['note'] + ')':22} "
              f"{np.percentile(_c.sum(1), 10)/1e3:6,.0f} -"
              f"{np.percentile(_c.sum(1), 90)/1e3:6,.0f}"
              f"  (P50 {np.percentile(_c.sum(1), 50)/1e3:5,.0f})"
              f" {_u:10.0f} % {_pk:14.0f}")
    print(f"  arisings peak (all scenarios share it): "
          f"{np.median(YEAR_AXIS[np.argmax(W_arisings, axis=1)]):.0f}")

    # convergence: LHS vs plain random at matched N.
    # spec §14 #4 — each ladder point is REPEATED over N_REP independent seeds.
    # One seed per point gives independent designs, not a nested sequence, so
    # the point-to-point wobble is seed scatter and reads as false drift.
    # LHS's advantage shows as a SMALLER SPREAD across seeds at fixed N, not a
    # lower mean — so the spread is what gets plotted and tested.
    LADDER = [512, 1024, 2048, 4096]
    N_REP  = 5
    conv = {}
    for meth in ("lhs", "random"):
        for n in LADDER:
            widths, p90s = [], []
            for rep_i in range(N_REP):
                sd = SEED + 1000 * rep_i
                if meth == "lhs":
                    Un = qmc.LatinHypercube(d=N_DIM, seed=sd).random(n=n)
                else:
                    Un = np.random.default_rng(sd).random((n, N_DIM))
                Wn = run_batch(transform(Un), check_mass=False)
                q10, q90 = np.percentile(Wn, [10, 90], axis=0)
                widths.append((q90 - q10).sum() / 1e3)
                p90s.append(q90)
            conv[(meth, n)] = dict(mean=float(np.mean(widths)),
                                   sd=float(np.std(widths)),
                                   peak=YEAR_AXIS[np.argmax(np.median(Wn, 0))],
                                   p90=np.mean(p90s, axis=0))

    print(f"\n  {'N':>6}  {'LHS mean +/- sd':>24}  {'random mean +/- sd':>24}")
    for n in LADDER:
        _l, _r = conv[("lhs", n)], conv[("random", n)]
        print(f"  {n:6d}  {_l['mean']:>14,.0f} +/-{_l['sd']:>6,.1f} kt  "
              f"{_r['mean']:>14,.0f} +/-{_r['sd']:>6,.1f} kt")

    drift = abs(conv[("lhs", 4096)]["mean"] - conv[("lhs", 2048)]["mean"]) \
            / conv[("lhs", 2048)]["mean"]
    noise = conv[("lhs", 2048)]["sd"] / conv[("lhs", 2048)]["mean"]
    print(f"\n  2048 -> 4096 drift in mean band width: {drift:.1%}")
    print(f"  seed scatter at N=2048 (1 sd)        : {noise:.1%}")
    if drift <= noise:
        print("  drift sits inside seed scatter — consistent with convergence")
    elif drift <= 0.02:
        print("  converged at N = 2048")
    else:
        print("  >>> not converged — raise N_RUNS <<<")
    _lhs_sd = float(np.mean([conv[("lhs", n)]["sd"] for n in LADDER]))
    _rnd_sd = float(np.mean([conv[("random", n)]["sd"] for n in LADDER]))
    print(f"  mean seed scatter: LHS {_lhs_sd:,.1f} kt vs random {_rnd_sd:,.1f} kt"
          f"  ({_rnd_sd / _lhs_sd:.1f}x)")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    p10, p50, p90 = np.percentile(W_arisings, [10, 50, 90], axis=0)
    ax[0].fill_between(YEAR_AXIS, p10 / 1e3, p90 / 1e3, color="#2a78d6",
                       alpha=0.25, label="P10-P90")
    ax[0].plot(YEAR_AXIS, p50 / 1e3, c="#2a78d6", lw=2, label="P50")
    ax[0].axvline(2036, c="#888780", ls=":", lw=1)
    ax[0].axvspan(2060, PLOT_END, color="#888780", alpha=0.12, zorder=0)
    ax[0].set_xlim(HORIZON_START, PLOT_END)
    ax[0].set_ylabel("kt/yr")
    ax[0].set_title(f"EOL arisings, 2018-2036 cohorts  (N={N_RUNS}, LHS)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    for meth, c, mk in (("lhs", "#2a78d6", "o-"), ("random", "#eb6834", "s--")):
        _m = np.array([conv[(meth, n)]["mean"] for n in LADDER])
        _sd = np.array([conv[(meth, n)]["sd"] for n in LADDER])
        ax[1].plot(LADDER, _m, mk, c=c, lw=2, ms=5,
                   label=f"{meth} (mean of {N_REP})")
        ax[1].fill_between(LADDER, _m - _sd, _m + _sd, color=c, alpha=0.18)
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("N runs")
    ax[1].set_ylabel("summed P10-P90 width, kt")
    ax[1].set_title(f"Convergence — mean +/- 1 sd over {N_REP} seeds")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, which="both")

    for n, a in zip(LADDER, [0.3, 0.5, 0.75, 1.0]):
        ax[2].plot(YEAR_AXIS, conv[("lhs", n)]["p90"] / 1e3, c="#2a78d6",
                   alpha=a, lw=1.6, label=f"N={n}")
    ax[2].set_xlim(HORIZON_START, PLOT_END)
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
    p10, p25, p50, p75, p90 = np.percentile(W_arisings, [10, 25, 50, 75, 90], axis=0)
    results = pd.DataFrame({"year": YEAR_AXIS, "p10": p10, "p25": p25,
                            "p50": p50, "p75": p75, "p90": p90})
    save(results, "08_results")

    peak_year = YEAR_AXIS[np.argmax(W_arisings, axis=1)]            # per run
    peak_mass = W_arisings.max(axis=1)
    cum       = W_arisings.sum(axis=1)
    cum_2040  = W_arisings[:, YEAR_AXIS <= 2040].sum(axis=1)
    cum_2050  = W_arisings[:, YEAR_AXIS <= 2050].sum(axis=1)

    # the uncollected stream IS the burden — report it alongside arisings
    cum_coll = W_collected.sum(axis=1)
    cum_unco = W_uncollected.sum(axis=1)

    rows = [("peak year",                peak_year,     "{:.0f}"),
            ("peak annual arisings, kt", peak_mass/1e3, "{:,.0f}"),
            ("arisings to 2040, kt",     cum_2040/1e3,  "{:,.0f}"),
            ("arisings to 2050, kt",     cum_2050/1e3,  "{:,.0f}"),
            ("arisings total, kt",       cum/1e3,       "{:,.0f}"),
            ("collected total, kt",      cum_coll/1e3,  "{:,.0f}"),
            ("uncollected total, kt",    cum_unco/1e3,  "{:,.0f}")]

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
                          alpha=0.20, label="P10-P90 (model belief)")
    ax[0, 0].fill_between(YEAR_AXIS, p25/1e3, p75/1e3, color="#2a78d6",
                          alpha=0.25, label="P25-P75")
    ax[0, 0].plot(YEAR_AXIS, p50/1e3, c="#2a78d6", lw=1, ls="--", alpha=0.7,
                  label="P50 (orientation only)")
    ax[0, 0].axvline(2036, c="#888780", ls=":", lw=1)
    ax[0, 0].text(2036.4, 0.97, "last import cohort", fontsize=7,
                  color="#888780", rotation=90, va="top",
                  transform=ax[0, 0].get_xaxis_transform())
    # the decay to zero is where the INPUT DATA ends, not where waste ends
    ax[0, 0].axvspan(2060, PLOT_END, color="#888780", alpha=0.12, zorder=0)
    ax[0, 0].text((2060 + PLOT_END) / 2, 0.55, "tail is a data-horizon artifact,"
                  " not a forecast",
                  fontsize=6.5, color="#6a6862", ha="center", va="center",
                  transform=ax[0, 0].get_xaxis_transform())
    ax[0, 0].set_xlim(HORIZON_START, PLOT_END)
    ax[0, 0].set_ylabel("kt/yr")
    ax[0, 0].set_title("Residential LFP EOL arisings - 2018-2036 cohorts"
                       " | band = parameter uncertainty, NOT fleet spread",
                       fontsize=10)
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].grid(alpha=0.3)

    infl_lo = (total_low * share_low) / 1e3
    infl_hi = (total_high * share_high) / 1e3
    ax[0, 1].fill_between(COHORT_YEARS, infl_lo, infl_hi, color="#888780",
                          alpha=0.20, label="inflow band")
    ax[0, 1].fill_between(YEAR_AXIS, p10/1e3, p90/1e3, color="#eb6834",
                          alpha=0.25, label="EOL waste band")
    ax[0, 1].set_xlim(HORIZON_START, PLOT_END)
    ax[0, 1].set_ylabel("kt/yr")
    ax[0, 1].set_title("Inflow -> outflow: shifted and smeared")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].grid(alpha=0.3)

    # S7 — the bands above are percentiles ACROSS RUNS: they describe how
    # uncertain the model is, not how the fleet is distributed. This panel
    # shows the quantity itself, in tonnes, with no percentile framing.
    _tot = np.sort(W_arisings.sum(axis=1)) / 1e3
    ax[1, 0].plot(np.linspace(0, 100, _tot.size), _tot, c="#1baf7a", lw=2)
    for _q, _c in ((10, "#888780"), (50, "#e34948"), (90, "#888780")):
        ax[1, 0].axvline(_q, c=_c, ls=":", lw=1)
        ax[1, 0].annotate(f"P{_q}  {np.percentile(_tot, _q):,.0f} kt",
                          (_q, np.percentile(_tot, _q)), fontsize=7,
                          xytext=(4, -10), textcoords="offset points")
    ax[1, 0].set_xlabel("percentile of runs")
    ax[1, 0].set_ylabel("total EOL arisings, kt")
    ax[1, 0].set_title("Total mass by run — the actual quantity, not a band")
    ax[1, 0].grid(alpha=0.3)

    c10, c50, c90 = [np.percentile(np.cumsum(W_arisings, axis=1), q, axis=0)
                     for q in (10, 50, 90)]
    k10, k50, k90 = [np.percentile(np.cumsum(W_collected, axis=1), q, axis=0)
                     for q in (10, 50, 90)]
    ax[1, 1].fill_between(YEAR_AXIS, c10/1e3, c90/1e3, color="#1baf7a",
                          alpha=0.25, label="arisings P10-P90")
    ax[1, 1].plot(YEAR_AXIS, c50/1e3, c="#1baf7a", lw=1.4, ls="--", alpha=0.85)
    ax[1, 1].fill_between(YEAR_AXIS, k10/1e3, k90/1e3, color="#eb6834",
                          alpha=0.30, label="collected P10-P90")
    ax[1, 1].plot(YEAR_AXIS, k50/1e3, c="#eb6834", lw=1.4, ls="--", alpha=0.85)
    ax[1, 1].set_xlim(HORIZON_START, PLOT_END)
    ax[1, 1].set_ylabel("cumulative kt")
    ax[1, 1].set_title("Cumulative EOL mass — the gap is uncollected")
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    savefig("08_results")
    plt.show()

    # ── timing uncertainty, magnitude removed ────────────────────────
    # The waste-wave band conflates two things: a wide band can mean "we do
    # not know how much" or "we do not know when". Dividing each run by its
    # OWN total removes magnitude entirely, so what is left is pure timing.
    _cum   = np.cumsum(W_arisings, axis=1)
    _share = _cum / _cum[:, -1][:, None]                  # each run -> 0..1

    def _year_at(f):                                      # first year past f
        return YEAR_AXIS[np.argmax(_share >= f, axis=1)]

    t25, t50, t75 = _year_at(0.25), _year_at(0.50), _year_at(0.75)

    figt, axt = plt.subplots(1, 3, figsize=(18, 5))

    s10, s50, s90 = np.percentile(_share, [10, 50, 90], axis=0)
    axt[0].fill_between(YEAR_AXIS, s10 * 100, s90 * 100, color="#7a4fd6",
                        alpha=0.25, label="P10-P90 across runs")
    axt[0].plot(YEAR_AXIS, s50 * 100, c="#7a4fd6", lw=2, label="P50")
    for _f, _lab in ((25, "25%"), (50, "50%"), (75, "75%")):
        axt[0].axhline(_f, c="#888780", ls=":", lw=1)
        axt[0].annotate(_lab, (HORIZON_START + 1, _f + 1.5), fontsize=7,
                        color="#888780")
    axt[0].set_xlim(HORIZON_START, PLOT_END)
    axt[0].set_ylim(0, 100)
    axt[0].set_xlabel("year")
    axt[0].set_ylabel("% of that run's total arisings, cumulative")
    axt[0].set_title("Timing only — each run normalised by its own total")
    axt[0].legend(fontsize=8, loc="lower right")
    axt[0].grid(alpha=0.3)

    axt[1].hist(peak_year,
                bins=np.arange(peak_year.min() - .5, peak_year.max() + 1.5),
                color="#7a4fd6", alpha=0.8, edgecolor="white", linewidth=0.5)
    axt[1].axvline(np.median(peak_year), c="#e34948", lw=2,
                   label=f"P50 {np.median(peak_year):.0f}")
    axt[1].axvspan(np.percentile(peak_year, 10), np.percentile(peak_year, 90),
                   color="#7a4fd6", alpha=0.12,
                   label=f"P10-P90 {np.percentile(peak_year, 90) - np.percentile(peak_year, 10):.0f} yr")
    axt[1].set_xlabel("peak year")
    axt[1].set_ylabel("runs")
    axt[1].set_title("When the wave peaks")
    axt[1].legend(fontsize=8)
    axt[1].grid(alpha=0.3)

    _pos, _dat = [1, 2, 3], [t25, t50, t75]
    axt[2].violinplot(_dat, positions=_pos, showextrema=False, widths=0.8)
    bx = axt[2].boxplot(_dat, positions=_pos, widths=0.18, showfliers=False,
                        patch_artist=True)
    for _b in bx["boxes"]:
        _b.set_facecolor("#7a4fd6"); _b.set_alpha(0.75)
    for i, (_p, _d) in enumerate(zip(_pos, _dat)):
        axt[2].annotate(f"{np.percentile(_d, 10):.0f}-{np.percentile(_d, 90):.0f}",
                        (_p, np.percentile(_d, 90)), fontsize=7, ha="center",
                        xytext=(0, 6), textcoords="offset points")
    axt[2].set_xticks(_pos)
    axt[2].set_xticklabels(["first 25%", "half", "first 75%"])
    axt[2].set_ylabel("calendar year")
    axt[2].set_title("Year by which a given share has arrived")
    axt[2].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    savefig("08_timing")
    plt.show()

    print(f"\n  TIMING (magnitude removed)      P10    P50    P90")
    for _lab, _d in (("first 25% arrives by", t25), ("half arrives by", t50),
                     ("first 75% arrives by", t75)):
        print(f"  {_lab:24} {np.percentile(_d, 10):6.0f} "
              f"{np.percentile(_d, 50):6.0f} {np.percentile(_d, 90):6.0f}")

    # ── timing x magnitude, one run = one point ──────────────────────
    # The wave band superimposes the two uncertainties. Plotting each run's
    # peak year against its own total separates them, and the SHAPE of the
    # cloud answers whether they are coupled: a blob means independent, a
    # tilted ellipse would mean one predicts the other.
    from matplotlib.gridspec import GridSpec

    _tot_kt = W_arisings.sum(axis=1) / 1e3
    _r      = float(np.corrcoef(peak_year, _tot_kt)[0, 1])

    figj = plt.figure(figsize=(11, 8.5))
    _gs  = GridSpec(2, 2, width_ratios=[4, 1.1], height_ratios=[1.1, 4],
                    hspace=0.04, wspace=0.04)
    axj  = figj.add_subplot(_gs[1, 0])
    axjt = figj.add_subplot(_gs[0, 0], sharex=axj)
    axjr = figj.add_subplot(_gs[1, 1], sharey=axj)

    _hb = axj.hexbin(peak_year, _tot_kt, gridsize=26, cmap="Purples",
                     mincnt=1, linewidths=0)
    for _q, _ls in ((10, ":"), (50, "-"), (90, ":")):
        axj.axhline(np.percentile(_tot_kt, _q),   c="#e34948", ls=_ls, lw=1.1, alpha=.8)
        axj.axvline(np.percentile(peak_year, _q), c="#2a78d6", ls=_ls, lw=1.1, alpha=.8)
    axj.annotate(f"mass P10-P90\n{np.percentile(_tot_kt,10):,.0f} - "
                 f"{np.percentile(_tot_kt,90):,.0f} kt",
                 (0.985, 0.055), xycoords="axes fraction", ha="right",
                 fontsize=8, color="#e34948")
    axj.annotate(f"timing P10-P90\n{np.percentile(peak_year,10):.0f} - "
                 f"{np.percentile(peak_year,90):.0f}  "
                 f"({np.percentile(peak_year,90)-np.percentile(peak_year,10):.0f} yr)",
                 (0.015, 0.94), xycoords="axes fraction", fontsize=8,
                 color="#2a78d6")
    axj.annotate(f"corr(timing, mass) = {_r:+.3f}\nnearly independent - the two\n"
                 "uncertainties do not trade off",
                 (0.985, 0.94), xycoords="axes fraction", ha="right", va="top",
                 fontsize=8.5, color="#3a3833",
                 bbox=dict(boxstyle="round,pad=0.45", fc="white",
                           ec="#c8c6c0", alpha=.9))
    axj.set_xlabel("peak year   ->   TIMING uncertainty")
    axj.set_ylabel("total EOL arisings, kt   ->   MAGNITUDE uncertainty")
    axj.grid(alpha=0.25)

    axjt.hist(peak_year, bins=np.arange(peak_year.min()-.5, peak_year.max()+1.5),
              color="#2a78d6", alpha=.8, edgecolor="white", linewidth=.4)
    axjt.set_ylabel("runs", fontsize=8)
    axjt.tick_params(labelbottom=False)
    axjt.set_title("Timing and magnitude uncertainty, one run = one point  "
                   f"(N={len(_tot_kt):,})", fontsize=12, pad=10)
    axjt.grid(alpha=0.25)

    axjr.hist(_tot_kt, bins=40, orientation="horizontal", color="#e34948",
              alpha=.8, edgecolor="white", linewidth=.4)
    axjr.set_xlabel("runs", fontsize=8)
    axjr.tick_params(labelleft=False)
    axjr.grid(alpha=0.25)

    _cbj = figj.colorbar(_hb, ax=axjr, fraction=.09, pad=.35)
    _cbj.set_label("runs per cell", fontsize=8)
    savefig("08_joint_timing_mass")
    plt.show()
    print(f"\n  corr(peak year, total mass) = {_r:+.4f}  "
          "(~0 => timing and magnitude are independent)")

    # ── counterfactual: no telecom diversion ─────────────────────────
    # The thesis is that diversion does not change the waste BURDEN, only
    # WHEN it lands. That is a claim about a comparison, so it needs the
    # comparison run. Same draws, same seed, divert forced to zero: the
    # kernel derives discard_f residually, so zeroing P["divert"] sends all
    # non-kept mass straight to disposal with no other change.
    P_cf = {**P, "divert": np.zeros_like(P["divert"])}
    W_cf = run_batch(P_cf)

    _rel = abs(W_arisings.sum() - W_cf.sum()) / W_arisings.sum()
    assert _rel < 1e-9, f"counterfactual changed total mass by {_rel:.2e}"

    _c, _c0 = np.cumsum(W_arisings, axis=1), np.cumsum(W_cf, axis=1)
    _t50    = YEAR_AXIS[np.argmax(_c  / _c [:, -1][:, None] >= 0.5, axis=1)]
    _t50cf  = YEAR_AXIS[np.argmax(_c0 / _c0[:, -1][:, None] >= 0.5, axis=1)]
    _delay  = _t50 - _t50cf

    figc, axc = plt.subplots(1, 3, figsize=(18, 5))

    for _A, _c_, _lab in ((W_cf, "#e34948", "no diversion (counterfactual)"),
                          (W_arisings, "#2a78d6", "with diversion")):
        _q10, _q50, _q90 = np.percentile(_A, [10, 50, 90], axis=0)
        axc[0].fill_between(YEAR_AXIS, _q10/1e3, _q90/1e3, color=_c_, alpha=.16)
        axc[0].plot(YEAR_AXIS, _q50/1e3, c=_c_, lw=2, label=_lab)
    axc[0].set_xlim(HORIZON_START, PLOT_END)
    axc[0].set_xlabel("year"); axc[0].set_ylabel("kt/yr")
    axc[0].set_title("Same mass, later arrival")
    axc[0].legend(fontsize=8); axc[0].grid(alpha=.3)

    _d50   = np.percentile(_c0 - _c, 50, axis=0) / 1e3
    axc[1].fill_between(YEAR_AXIS, 0, _d50, color="#7a4fd6", alpha=.30)
    axc[1].plot(YEAR_AXIS, _d50, c="#7a4fd6", lw=2)
    axc[1].axhline(0, c="#888780", lw=.8)
    axc[1].annotate(f"peak deferral {_d50.max():,.0f} kt", (YEAR_AXIS[_d50.argmax()], _d50.max()),
                    fontsize=8, xytext=(6, -12), textcoords="offset points")
    axc[1].set_xlim(HORIZON_START, PLOT_END)
    axc[1].set_xlabel("year"); axc[1].set_ylabel("kt deferred (median)")
    axc[1].set_title("Mass held out of the waste stream by reuse")
    axc[1].grid(alpha=.3)

    axc[2].hist(_delay, bins=np.arange(_delay.min()-.5, _delay.max()+1.5),
                color="#7a4fd6", alpha=.8, edgecolor="white", linewidth=.4)
    axc[2].axvline(np.median(_delay), c="#e34948", lw=2,
                   label=f"median {np.median(_delay):+.0f} yr")
    axc[2].set_xlabel("postponement of the half-mass year, yr")
    axc[2].set_ylabel("runs")
    axc[2].set_title("How much later, per run")
    axc[2].legend(fontsize=8); axc[2].grid(alpha=.3)

    plt.tight_layout()
    save(pd.DataFrame(W_cf, columns=YEAR_AXIS.astype(str)),
         "08_counterfactual_raw")
    savefig("08_counterfactual")
    plt.show()

    print("\n  COUNTERFACTUAL — no telecom diversion")
    print(f"    total mass identical to {_rel:.1e} relative "
          "(diversion delays, never removes)")
    for _lab, _a, _b in (("half-mass year", _t50, _t50cf),
                         ("peak year", YEAR_AXIS[np.argmax(W_arisings, 1)],
                          YEAR_AXIS[np.argmax(W_cf, 1)])):
        print(f"    {_lab:16} with {np.median(_a):.0f}   without "
              f"{np.median(_b):.0f}   postponed {np.median(_a - _b):+.0f} yr")
    for _yr in (2040, 2050):
        _x = np.median(W_cf[:, YEAR_AXIS <= _yr].sum(1)
                       - W_arisings[:, YEAR_AXIS <= _yr].sum(1)) / 1e3
        print(f"    mass deferred past {_yr}: {_x:,.0f} kt")

    # ── scenarios: same arisings, three collection policies ──────────
    # Collection cannot move the arisings curve; it is a multiplier applied
    # afterwards. What the scenarios change is how much is captured and WHEN,
    # because a late ramp under-collects the early wave.
    figs, axs = plt.subplots(1, 2, figsize=(17, 5.6))

    _q10, _q50, _q90 = np.percentile(W_arisings, [10, 50, 90], axis=0)
    _c10, _c50, _c90 = np.percentile(W_cf, [10, 50, 90], axis=0)
    # Both bands are drawn: they overlap almost completely, which IS the
    # result - diversion redistributes mass in time without changing it, so
    # the two envelopes differ only by a small shift, not in area.
    axs[0].fill_between(YEAR_AXIS, _c10/1e3, _c90/1e3, facecolor="none",
                        edgecolor="#e34948", hatch="///", linewidth=0.0,
                        alpha=.55, label="counterfactual P10-P90")
    axs[0].fill_between(YEAR_AXIS, _q10/1e3, _q90/1e3, color="#2a78d6",
                        alpha=.20, label="arisings P10-P90")
    axs[0].plot(YEAR_AXIS, _q50/1e3, c="#2a78d6", lw=2.2,
                label="arisings P50, with diversion")
    axs[0].plot(YEAR_AXIS, _c50/1e3, c="#e34948", lw=2.0, ls="--",
                label="counterfactual P50, no diversion")
    axs[0].axvline(np.median(YEAR_AXIS[np.argmax(W_arisings, 1)]),
                   c="#888780", ls=":", lw=1)
    axs[0].annotate(f"reuse postpones the half-mass year by "
                    f"{np.median(_delay):+.0f} yr",
                    (0.97, 0.90), xycoords="axes fraction", ha="right",
                    fontsize=9, color="#3a3833",
                    bbox=dict(boxstyle="round,pad=0.4", fc="white",
                              ec="#c8c6c0", alpha=.9))
    axs[0].set_xlim(HORIZON_START, PLOT_END)
    axs[0].set_xlabel("year")
    axs[0].set_ylabel("kt/yr")
    axs[0].set_title("Arisings — reuse shifts timing, not mass")
    axs[0].legend(fontsize=8.5)
    axs[0].grid(alpha=.3)

    axs[1].fill_between(YEAR_AXIS, _q10/1e3, _q90/1e3, color="#888780",
                        alpha=.15, label="arisings envelope")
    axs[1].plot(YEAR_AXIS, _q50/1e3, c="#888780", lw=1.6, ls="--")
    for _k, _sc in COLL_SCENARIOS.items():
        _a, _b, _m = np.percentile(COLL[_k], [10, 90, 50], axis=0)
        axs[1].fill_between(YEAR_AXIS, _a/1e3, _b/1e3, color=_sc["colour"],
                            alpha=.28)
        axs[1].plot(YEAR_AXIS, _m/1e3, c=_sc["colour"], lw=2.2,
                    label=f"{_k} — {_sc['note']}")
    axs[1].set_xlim(HORIZON_START, PLOT_END)
    axs[1].set_xlabel("year")
    axs[1].set_ylabel("kt/yr collected")
    axs[1].set_title("Collected under three policies — the gap to the grey "
                     "envelope is lost mass")
    axs[1].legend(fontsize=8.5)
    axs[1].grid(alpha=.3)

    plt.tight_layout()
    savefig("08_scenarios")
    plt.show()

    # ── timing of the COLLECTED stream, one distribution per scenario ─
    figt2, axt2 = plt.subplots(1, 2, figsize=(15, 5))

    _apk = YEAR_AXIS[np.argmax(W_arisings, axis=1)]
    axt2[0].hist(_apk, bins=np.arange(_apk.min()-.5, _apk.max()+1.5),
                 color="#888780", alpha=.55, edgecolor="white", linewidth=.4,
                 label=f"arisings (P50 {np.median(_apk):.0f})")
    for _k, _sc in COLL_SCENARIOS.items():
        _pk = YEAR_AXIS[np.argmax(COLL[_k], axis=1)]
        axt2[0].hist(_pk, bins=np.arange(_pk.min()-.5, _pk.max()+1.5),
                     color=_sc["colour"], alpha=.55, edgecolor="white",
                     linewidth=.4, label=f"{_k} (P50 {np.median(_pk):.0f})")
    axt2[0].set_xlabel("peak year of the collected stream")
    axt2[0].set_ylabel("runs")
    axt2[0].set_title("Collection timing follows policy, not the waste")
    axt2[0].legend(fontsize=8)
    axt2[0].grid(alpha=.3)

    _pos, _dat, _col = [], [], []
    for _i, (_k, _sc) in enumerate(COLL_SCENARIOS.items(), start=1):
        _cc = np.cumsum(COLL[_k], axis=1)
        _t50 = YEAR_AXIS[np.argmax(_cc / _cc[:, -1][:, None] >= 0.5, axis=1)]
        _pos.append(_i); _dat.append(_t50); _col.append(_sc["colour"])
    _ca = np.cumsum(W_arisings, axis=1)
    _t50a = YEAR_AXIS[np.argmax(_ca / _ca[:, -1][:, None] >= 0.5, axis=1)]
    _pos.append(0); _dat.append(_t50a); _col.append("#888780")

    _bx = axt2[1].boxplot(_dat, positions=_pos, widths=.55, showfliers=False,
                          patch_artist=True)
    for _b, _c in zip(_bx["boxes"], _col):
        _b.set_facecolor(_c); _b.set_alpha(.75)
    axt2[1].axhline(np.median(_t50a), c="#888780", ls=":", lw=1.2)
    axt2[1].set_xticks([0] + list(range(1, len(COLL_SCENARIOS) + 1)))
    axt2[1].set_xticklabels(["arisings"] + list(COLL_SCENARIOS))
    axt2[1].set_ylabel("year half the mass has been collected")
    axt2[1].set_title("Half-mass year: arisings vs each policy")
    axt2[1].grid(alpha=.3, axis="y")

    plt.tight_layout()
    savefig("08_scenario_timing")
    plt.show()

    print()
    print("  COLLECTED-STREAM TIMING        peak   half-mass   lag vs arisings")
    for _k, _sc in COLL_SCENARIOS.items():
        _cc = np.cumsum(COLL[_k], axis=1)
        _t = np.median(YEAR_AXIS[np.argmax(_cc / _cc[:, -1][:, None] >= .5,
                                           axis=1)])
        _pk = np.median(YEAR_AXIS[np.argmax(COLL[_k], axis=1)])
        print(f"  {_k:28} {_pk:6.0f} {_t:11.0f} {_t - np.median(_t50a):15.0f} yr")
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

    N_SOBOL = 4096                         # power of two — required

    NAMES = [None] * N_DIM
    for nm, col in PARAM_ORDER.items():
        NAMES[col] = nm
    NAMES[FORK_COLS[0]] = "fork_divert"
    NAMES[FORK_COLS[1]] = "fork_keep"

    problem = {"num_vars": N_DIM, "names": NAMES, "bounds": [[0.0, 1.0]] * N_DIM}

    # reproducibility: SALib randomly scrambles the Sobol sequence unless
    # seeded, which made this the only non-reproducible cell in an
    # otherwise fixed-seed pipeline.
    X = _sample(problem, N_SOBOL, calc_second_order=False, seed=SEED)
    print(f"  Saltelli design: {X.shape[0]:,} runs x {N_DIM} dims")

    # compute the batch ONCE; derive both scalars from it (Plan D-7)
    # spec §14 #3 — run_batch now returns ARISINGS, so `collection` no longer
    # multiplies the output and cannot rank as a tautological top driver. It
    # stays in the design as a null control: its S1/ST should read ~0.
    P_sob = transform(X)
    W_sobol, WS_sob = run_batch(P_sob, check_mass=False, by_stream=True)
    # Third output: cumulative COLLECTED mass. Against arisings the collection
    # parameters read exactly zero (they are applied after the kernel), so this
    # is the only output that can attribute variance to policy.
    Y_coll = collected_total(WS_sob, P_sob, SOBOL_SCENARIO).sum(axis=1)
    Y      = W_sobol[:, YEAR_AXIS <= 2050].sum(axis=1)       # magnitude
    peak_y = YEAR_AXIS[np.argmax(W_sobol, axis=1)]           # timing

    # seed the bootstrap too — otherwise S1/ST are reproducible but the
    # confidence intervals reported beside them are not.
    Si = sobol_analyze.analyze(problem, Y, calc_second_order=False,
                               print_to_console=False, seed=SEED)

    sob = pd.DataFrame({"param": NAMES, "S1": Si["S1"], "S1_conf": Si["S1_conf"],
                        "ST": Si["ST"], "ST_conf": Si["ST_conf"]})
    save(sob, "09_sobol")

    grp  = pd.concat([
        sob[["param", "S1", "ST"]],
    ]).sort_values("ST", ascending=False).reset_index(drop=True)
    save(grp, "09_sobol_grouped")

    print(f"\n  {'parameter':24} {'S1':>8} {'ST':>8}   ST/S1")
    for _, r in grp.head(12).iterrows():
        ratio = r.ST / r.S1 if r.S1 > 1e-4 else np.inf
        print(f"  {r.param:24} {r.S1:8.3f} {r.ST:8.3f}   "
              f"{'--' if np.isinf(ratio) else f'{ratio:.1f}x'}")
    print(f"\n  sum S1 = {grp.S1.sum():.3f}   (gap from 1 = interaction share)")
    print(f"  sum ST = {grp.ST.sum():.3f}")

    top = grp.head(12).iloc[::-1]
    # timing scalar gets its own full S1/ST decomposition, same as magnitude
    Si_t = sobol_analyze.analyze(problem, peak_y.astype(float),
                                 calc_second_order=False, print_to_console=False,
                                 seed=SEED)
    Si_c = sobol_analyze.analyze(problem, Y_coll, calc_second_order=False,
                                 print_to_console=False, seed=SEED)
    sob_c = pd.DataFrame({"param": NAMES, "S1": Si_c["S1"],
                          "S1_conf": Si_c["S1_conf"], "ST": Si_c["ST"],
                          "ST_conf": Si_c["ST_conf"]})
    save(sob_c, "09_sobol_collected")

    grp_c = sob_c.sort_values("ST", ascending=False).reset_index(drop=True)
    print()
    print(f"  COLLECTED MASS ({SOBOL_SCENARIO} scenario)")
    print(f"  {'parameter':24} {'S1':>8} {'ST':>8}")
    for _, r in grp_c.head(8).iterrows():
        print(f"  {r.param:24} {r.S1:8.3f} {r.ST:8.3f}")

    sob_t = pd.DataFrame({"param": NAMES, "S1": Si_t["S1"],
                          "S1_conf": Si_t["S1_conf"], "ST": Si_t["ST"],
                          "ST_conf": Si_t["ST_conf"]})
    save(sob_t, "09_sobol_timing")

    grp_t = pd.concat([
        sob_t[["param", "S1", "ST"]],
    ]).sort_values("ST", ascending=False).reset_index(drop=True)

    print(chr(10) + "  TIMING - peak year")
    print(f"  {'parameter':24} {'S1':>8} {'ST':>8}")
    for _, r in grp_t.head(8).iterrows():
        print(f"  {r.param:24} {r.S1:8.3f} {r.ST:8.3f}")
    print(f"  sum S1 = {grp_t.S1.sum():.3f}   sum ST = {grp_t.ST.sum():.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(19, 5.5))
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

    top_t = grp_t.head(12).iloc[::-1]
    yy_t = np.arange(len(top_t))
    ax[1].barh(yy_t + 0.20, top_t.ST, height=0.38, color="#eb6834",
               label="ST (total)")
    ax[1].barh(yy_t - 0.20, top_t.S1, height=0.38, color="#2a78d6",
               label="S1 (first order)")
    ax[1].set_yticks(yy_t)
    ax[1].set_yticklabels(top_t.param, fontsize=9)
    ax[1].set_xlabel("Sobol index")
    ax[1].set_title(f"Sensitivity — peak year  (N={X.shape[0]:,})")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, axis="x")

    tim = pd.DataFrame({"param": NAMES, "ST_time": Si_t["ST"], "ST_mass": Si["ST"]})
    tim = pd.concat([
        tim,
    ])

    # Only label drivers that clear the noise floor on at least one axis —
    # the rest pile up at the origin and made the panel unreadable.
    CUT = 0.05
    big = tim[(tim.ST_mass > CUT) | (tim.ST_time > CUT)]
    small = tim[~tim.index.isin(big.index)]
    ax[2].scatter(small.ST_mass, small.ST_time, s=28, c="#b8b6b0",
                  label=f"{len(small)} params below {CUT} on both")
    ax[2].scatter(big.ST_mass, big.ST_time, s=70, c="#2a78d6", zorder=3)
    for _, r in big.iterrows():
        _dx, _dy = (-8, 8) if r.ST_mass > 0.4 else (7, 5)
        ax[2].annotate(r.param, (r.ST_mass, r.ST_time), fontsize=8,
                       xytext=(_dx, _dy), textcoords="offset points",
                       ha="right" if r.ST_mass > 0.4 else "left")
    lim = max(tim.ST_mass.max(), tim.ST_time.max()) * 1.18
    ax[2].plot([0, lim], [0, lim], ls=":", c="#888780", lw=1)
    ax[2].text(lim*0.60, lim*0.66, "equal influence", fontsize=7,
               color="#888780", rotation=45, ha="center")
    ax[2].set_xlim(-0.03, lim)
    ax[2].set_ylim(-0.03, lim)
    ax[2].set_xlabel("ST on cumulative mass")
    ax[2].set_ylabel("ST on peak year")
    ax[2].set_title("Magnitude drivers vs timing drivers")
    ax[2].legend(fontsize=7, loc="upper center")
    ax[2].grid(alpha=0.3)

    plt.tight_layout()
    savefig("09_sobol")
    plt.show()

    # ── Sobol heat map: every input against both outputs ─────────────
    # One row per input, one column-pair per output, each cell split
    # S1 | ST on a shared scale. The S1->ST gap within a cell reads as
    # interaction strength; a row dark on one output and blank on the
    # other is the magnitude/timing separation stated as a table.
    _Z  = np.column_stack([sob.S1, sob.ST, sob_t.S1, sob_t.ST,
                           sob_c.S1, sob_c.ST])
    _CONF = np.column_stack([sob.ST_conf, sob_t.ST_conf, sob_c.ST_conf])
    _STs  = np.column_stack([sob.ST, sob_t.ST, sob_c.ST])
    # Keep only parameters that MATTER. Statistical resolution is not enough:
    # at N_SOBOL = 4096 the CIs are tight enough that 32 of 32 parameters clear
    # their own CI, including ones with ST ~ 0.001. So require practical
    # magnitude as well - at least 10 % of the variance in at least one output.
    ST_FLOOR = 0.10
    _keep = ((_STs > _CONF) & (_STs >= ST_FLOOR)).any(axis=1)
    _nm = sob.param.to_numpy()
    print()
    print(f"  heat map: {_keep.sum()} of {len(_nm)} parameters reach "
          f"ST >= {ST_FLOOR} on at least one output")
    print("  omitted as immaterial: " + ", ".join(sorted(_nm[~_keep])))
    _Z, _nm = _Z[_keep], _nm[_keep]
    _o  = np.argsort(np.maximum.reduce([_Z[:, 1], _Z[:, 3], _Z[:, 5]]))
    _Z, _nm = _Z[_o], _nm[_o]
    _Zc = np.clip(_Z, 0.0, None)          # negative S1 is estimator noise
    _n  = len(_nm)

    figh, axh = plt.subplots(figsize=(9.6, 0.34 * _n + 2.2))
    _imh = axh.imshow(_Zc, cmap="magma_r", aspect="auto", vmin=0.0,
                      vmax=float(_Zc.max()), interpolation="nearest")
    for _i in range(_n):
        for _j in range(6):
            if _Z[_i, _j] < 0.004:
                continue
            axh.text(_j, _i, f"{_Z[_i, _j]:.2f}".lstrip("0"), ha="center",
                     va="center", fontsize=6.4,
                     color="white" if _Zc[_i, _j] > _Zc.max() * 0.55 else "#2a2824")
    for _x in (1.5, 3.5):
        axh.axvline(_x, color="white", lw=3)
    for _x in (0.5, 2.5, 4.5):
        axh.axvline(_x, color="white", lw=0.8, alpha=0.65)
    for _y in np.arange(_n) + 0.5:
        axh.axhline(_y, color="white", lw=0.45, alpha=0.5)
    axh.set_yticks(range(_n))
    axh.set_yticklabels(_nm, fontsize=7.5)
    axh.set_xticks([0, 1, 2, 3, 4, 5])
    axh.set_xticklabels(["S1", "ST", "S1", "ST", "S1", "ST"], fontsize=8.5)
    axh.tick_params(axis="x", length=0)
    _sec = axh.secondary_xaxis("top")
    _sec.set_xticks([0.5, 2.5, 4.5])
    _sec.set_xticklabels(["arisings to 2050\n(MAGNITUDE)",
                          "peak year\n(TIMING)",
                          f"collected mass\n({SOBOL_SCENARIO} POLICY)"],
                         fontsize=9)
    axh.set_title("Sobol indices - resolved inputs against all three outputs\n"
                  "S1 = acting alone   .   ST = including interactions",
                  fontsize=10.5, pad=34)
    _cbh = figh.colorbar(_imh, ax=axh, fraction=0.035, pad=0.02)
    _cbh.set_label("Sobol index (shared scale)", fontsize=8.5)
    _cbh.ax.tick_params(labelsize=7.5)
    plt.tight_layout()
    savefig("09_sobol_heatmap")
    plt.show()
    print("Cell 9 OK")

# %% [markdown]
# ## Cell 10 — export
# Parquet only, plus the run manifest — the reproducibility record naming the seed,
# bands and corrections behind a given set of parquets.

# %%
if RUN:
    for pq in sorted(OUT_DIR.glob("*.parquet")):
        df = pd.read_parquet(pq)
        print(f"  {pq.stem:24} {df.shape[0]:>7,} x {df.shape[1]:<4}")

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
            "defect_map_constants":
                "n_base/n_slope/dod_base/dod_slope/soc_base/soc_slope",
            "CAL_DOD": CAL_DOD,
            "share_band": "boundaries bracket the 2024/2025 anchors; spec §2.2 "
                          "governs over data/reference_output_figure.png where they differ "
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
            "Cohort-limited horizon: imports stop at 2036 in the model, not in reality. The wave decaying to zero by 2080 is an artifact of where the input data ends, and the peak year is set by the terminal cohort retiring, not by market saturation.",
        ],
        "headline": {
            r["metric"]: {"p10": round(r["p10"], 1), "p50": round(r["p50"], 1),
                          "p90": round(r["p90"], 1)}
            for _, r in summary.iterrows()},
        "sobol_top5_ST": grp.head(5)[["param", "ST"]].to_dict("records"),
    }
    with open(OUT_DIR / "10_manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2, default=float)


    print(f"\n  manifest  -> {OUT_DIR / '10_manifest.json'}")
    print(f"  figures   -> {FIG_DIR}")
    print("Cell 10 OK — run complete")
