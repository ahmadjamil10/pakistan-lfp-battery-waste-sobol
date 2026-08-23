"""
FORGE 2026 — Cell 3: inputs (single source of truth) + input diagnostics

No number appears anywhere else in the notebook. Every other cell reads
from here.

Ends with four diagnostic plots. Look at them before running anything —
a transposed array or a bad anchor is obvious visually and invisible in
a table.
"""

# ══════════════════════════════════════════════════════════════════════
# 1. IMPORT ENVELOPE  —  tonnes, 2018-2036
# ══════════════════════════════════════════════════════════════════════
# History 2018-2025 : customs weight, already tonnes
#     low  = Pakistan-reported          (undercount floor)
#     high = China GACC mirror          (more reliable series)
# Forecast 2026-2036 : published scenarios, ALREADY CONVERTED to tonnes
#     upstream at 6-11 kg/kWh. Do NOT apply the conversion again — it is
#     embedded in the width of this band, together with scenario spread.
#     (Evidence: the band widens from 1.8x in 2026 to 4.8x in 2036, where
#     conversion alone would be a fixed 1.83x at every year.)
#
# 2031-2035 are absent and get filled by the PCHIP fit in Cell 5.

import numpy as np
import json

ENV_YEARS = np.array([2018, 2019, 2020, 2021, 2022, 2023, 2024,
                      2025, 2026, 2027, 2028, 2029, 2030, 2036])

ENV_LOW = np.array([151, 365, 515, 1228, 1260, 658, 1191,
                    4123, 35160, 41400, 55800, 70200, 79800, 132000], dtype=float)

ENV_HIGH = np.array([349, 607, 2609, 4177, 3961, 3146, 7680,
                     23510, 64460, 91300, 154000, 246400, 357500, 638000], dtype=float)

ENV_IS_FORECAST = ENV_YEARS >= 2026

COHORT_YEARS = np.arange(2018, 2037)          # 19 cohorts


# ══════════════════════════════════════════════════════════════════════
# 2. RESIDENTIAL SHARE BAND
# ══════════════════════════════════════════════════════════════════════
# Anchors from Renewables First. Band boundaries bracket them; `q` picks
# the position. Flat before 2024 (little segmentation data), step at
# 2024-25 as residential rooftop took off, capped ceiling from 2030.

SHARE_ANCHORS  = {2024: 0.43, 2025: 0.52}
SHARE_LOW_PTS  = {2018: 0.40, 2024: 0.40, 2025: 0.49, 2030: 0.55, 2036: 0.55}
SHARE_HIGH_PTS = {2018: 0.46, 2024: 0.46, 2025: 0.55, 2030: 0.60, 2036: 0.60}


# ══════════════════════════════════════════════════════════════════════
# 3. AMBIENT TEMPERATURE
# ══════════════════════════════════════════════════════════════════════
# Monthly MEAN DAILY AVERAGE, degC. Per-month max and min across seven
# cities: Karachi, Hyderabad, Multan, Faisalabad, Lahore, Peshawar,
# Rawalpindi/Islamabad.
#
# Ceiling switches: Kar Kar Hyd Hyd Hyd Mul Mul Mul Mul Hyd Kar Kar
# Floor is Rawalpindi/Islamabad in all twelve months.
#
# Quetta EXCLUDED. It is the coolest city year-round, but Balochistan has
# negligible installed base, and as the floor it dragged every midpoint
# down by ~11% in annual damage — a bias in the central estimate, not
# just a wider band.
#
# NOT daily maxima. A pack has thermal mass and tracks a smoothed
# ambient; it never holds the 3 pm peak. The peak enters through
# T_offset instead.

MONTHLY_T_LOW = np.array([10.0, 12.5, 17.5, 23.0, 28.0, 31.0,
                          29.5, 28.5, 27.0, 22.0, 16.0, 11.5])

MONTHLY_T_HIGH = np.array([19.0, 21.0, 26.0, 30.0, 33.0, 35.0,
                           34.0, 33.0, 31.0, 29.0, 24.0, 20.0])

DAYS_IN_MONTH    = np.array([31, 28.25, 31, 30, 31, 30,
                             31, 31, 30, 31, 30, 31])
MINUTES_IN_MONTH = DAYS_IN_MONTH * 1440.0     # a_t is per MINUTE


# ══════════════════════════════════════════════════════════════════════
# 4. DEGRADATION COEFFICIENTS
# ══════════════════════════════════════════════════════════════════════
# Ketjoy et al., Batteries 2025, 11(11), 429, Table 2 — WITH CORRECTIONS.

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
# a_T2 derived per run from E_A.  a_d1 sampled — see CORRECTIONS below.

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


# ══════════════════════════════════════════════════════════════════════
# 5. SAMPLED INPUTS  —  d = 29
# ══════════════════════════════════════════════════════════════════════
# spec = (lo, hi, dist, mode[, sigma])

BANDS = {
 # -- mass track ------------------------------------------------------
 "p":            (0.0,    1.0,    "uniform",  None),
 "q":            (0.0,    1.0,    "uniform",  None),

 # -- residential thermal ---------------------------------------------
 "T_offset":     (2.0,   22.0,    "pert",     12.0),

 # -- defection trajectory --------------------------------------------
 "defect_2018":  (0.00,   0.10,   "pert",      0.03),
 "defect_2036":  (0.30,   0.85,   "pert",      0.55),
 "y_mid":        (2024.0, 2029.0, "pert",   2026.0),

 # -- thresholds ------------------------------------------------------
 "soh_retire":   (0.72,   0.82,   "pert",      0.78),
 "soh_eol_keep": (0.40,   0.50,   "pert",      0.45),
 "soh_eol_tel":  (0.38,   0.45,   "triang",    0.40),

 # -- telecom second life ---------------------------------------------
 "T_tel":        (22.0,  35.0,    "pert",     27.0),
 "SOC_tel":      (0.70,   0.95,   "pert",      0.85),
 "DOD_tel":      (0.20,   0.50,   "pert",      0.30),

 # -- collection ------------------------------------------------------
 "collection":   (0.05,   0.70,   "pert",      0.25),

 # -- degradation -----------------------------------------------------
 "E_A":          (25.0,  45.0,    "normal",   32.1, 4.0),
 "a_d1":         (1.5e-5, 3.0e-5, "uniform",  None),
}

# E_A centred on 32.1, not the 33 the paper states: their fitted
# a_T2 = 3860.7 implies E_A = 3860.7 * 8.314 / 1000 = 32.1 kJ/mol, so
# centring here makes the median run reproduce their own coefficient.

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


# ══════════════════════════════════════════════════════════════════════
# 6. DEFECTION -> DUTY CYCLE MAPPING
# ══════════════════════════════════════════════════════════════════════
# Grid defection, not load-shedding, drives cycling: with PV present the
# pack cycles daily whether or not the grid fails. Defectors cycle
# deeper and rest lower than backup users.
#
# All three tied to ONE draw deliberately — a run cannot have heavy
# defection with shallow discharges.
#
# These constants are reasoned from sizing logic and BMS convention,
# NOT from survey data. Listed in known_simplifications.

DEFECT_MAP = dict(
    n_base   = 0.85,  n_slope   = 0.35,  n_cap = 2.0,   # EFC/day
    dod_base = 0.60,  dod_slope = 0.20,                 # ceiling 0.80 = 20% BMS floor
    soc_base = 0.75,  soc_slope = -0.10,
)
LOGISTIC_K = 0.5      # steepness; midpoint is the y_mid draw


def defect_frac(years, d18, d36, y_mid, k=LOGISTIC_K):
    """Logistic defection trajectory, normalised so s(2018)=0, s(2036)=1.
    Logistic, not linear: defection broke out around 2023-24 when panel
    prices collapsed, it did not creep steadily from 2018."""
    years = np.asarray(years, dtype=float)
    s  = lambda t: 1.0 / (1.0 + np.exp(-k * (t - y_mid)))
    s0, s1 = s(2018.0), s(2036.0)
    return d18 + (d36 - d18) * (s(years) - s0) / (s1 - s0)


def share_curve(years, pts):
    yy = np.array(sorted(pts))
    return np.interp(years, yy, [pts[y] for y in yy])


json.dump({"seed": SEED, "n_runs": N_RUNS, "n_dim": N_DIM,
           "bands": {k: list(v) for k, v in BANDS.items()},
           "corrections": CORRECTIONS,
           "defect_map": DEFECT_MAP},
          open(OUT_DIR / "03_config.json", "w"), indent=2)

assert len(PARAM_ORDER) + len(W_COLS) + len(FORK_COLS) == N_DIM
assert set(PARAM_ORDER) == set(BANDS)
print(f"Cell 3 OK — {len(BANDS)} scalar + 12 w + 2 fork = {N_DIM} dims, "
      f"{len(ENV_YEARS)} envelope rows")


# ══════════════════════════════════════════════════════════════════════
# 7. INPUT DIAGNOSTICS  —  look before fitting
# ══════════════════════════════════════════════════════════════════════
import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
mm = np.arange(12)

# -- ambient band and the cell extremes it produces ---------------------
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

# -- import envelope, raw, before any spline ---------------------------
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

# -- residential share band --------------------------------------------
yy = COHORT_YEARS.astype(float)
sl = share_curve(yy, SHARE_LOW_PTS)
sh = share_curve(yy, SHARE_HIGH_PTS)
ax[1, 0].fill_between(yy, sl * 100, sh * 100, color="#2a78d6", alpha=0.20,
                      label="share band")
ax[1, 0].plot(yy, sh * 100, c="#2a78d6", lw=1.5)
ax[1, 0].plot(yy, sl * 100, c="#2a78d6", lw=1.5)
ax[1, 0].scatter(list(SHARE_ANCHORS), [v * 100 for v in SHARE_ANCHORS.values()],
                 c="#e34948", s=45, zorder=5, label="anchors  43%, 52%")
ax[1, 0].set_ylim(30, 70)
ax[1, 0].set_ylabel("%")
ax[1, 0].set_title("Residential share of total imports")
ax[1, 0].legend(fontsize=7, loc="lower right")
ax[1, 0].grid(alpha=0.3)

# -- defection trajectory and the duty cycle it implies -----------------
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
