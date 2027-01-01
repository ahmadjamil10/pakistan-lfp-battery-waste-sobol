"""Every input number in the model, with its source.

No other module hard-codes a value; they all read from here.
"""

import numpy as np

from .config import N_DIM

# ── 1. Import envelope ────────────────────────────────────────────────
# 2018-2025, measured, tonnes per year:
#   low  = Pakistan-reported customs imports (an undercount floor)
#   high = China's reported exports to Pakistan (GACC mirror data)
# 2026-2036, forecast, published as ENERGY (Shah 2026, Table 7, GWh/yr):
#   low  = Scenario 1 (Low), high = Scenario 3 (High)
# The forecast energy is converted to mass here, explicitly, at CONV_LO and
# CONV_HI kg/kWh: pack mass per unit energy measured from the datasheets of the
# residential LFP products listed for Pakistan by IEEFA (Table 18; 8.33-11.25
# kg/kWh across 13 readings, bounds widened slightly). The light pack goes with
# the low forecast and the heavy pack with the high forecast.
# No data exist for 2031-2035; the curves are interpolated across the gap.
CONV_LO, CONV_HI = 8.0, 11.5                       # kg/kWh

ENV_YEARS = np.array([2018, 2019, 2020, 2021, 2022, 2023, 2024,
                      2025, 2026, 2027, 2028, 2029, 2030, 2036])

HIST_LOW_T = np.array([151, 365, 515, 1228, 1260, 658, 1191, 4123], dtype=float)
HIST_HIGH_T = np.array([349, 607, 2609, 4177, 3961, 3146, 7680, 23510], dtype=float)

FCST_GWH_LOW = np.array([np.nan] * 8 + [5.86, 6.9, 9.3, 11.7, 13.3, 22.0])
FCST_GWH_HIGH = np.array([np.nan] * 8 + [5.86, 8.3, 14.0, 22.4, 32.5, 58.0])

ENV_LOW = np.concatenate([HIST_LOW_T, FCST_GWH_LOW[8:] * 1e3 * CONV_LO])
ENV_HIGH = np.concatenate([HIST_HIGH_T, FCST_GWH_HIGH[8:] * 1e3 * CONV_HI])
ENV_IS_FORECAST = ENV_YEARS >= 2026


# ── 2. Residential share of imports ───────────────────────────────────
# Reported residential shares for 2024 and 2025 (Renewables First), with a band
# bracketing them. The band boundaries were read off a published chart.
SHARE_ANCHORS = {2024: 0.43, 2025: 0.52}
SHARE_LOW_PTS = {2018: 0.40, 2024: 0.40, 2025: 0.49, 2030: 0.55, 2036: 0.55}
SHARE_HIGH_PTS = {2018: 0.46, 2024: 0.46, 2025: 0.55, 2030: 0.60, 2036: 0.60}


# ── 3. Ambient temperature ────────────────────────────────────────────
# Monthly mean daily temperature, degC: the warmest and coolest of seven cities
# (Karachi, Hyderabad, Multan, Faisalabad, Lahore, Peshawar, Rawalpindi/
# Islamabad) in each month. Quetta is excluded: it is the coolest city and has
# few installations, and including it pulled the band down by about 11 %.
# Daily peaks are not used; the extra heat inside an enclosure enters through
# the sampled T_offset instead.
MONTHLY_T_LOW = np.array([10.0, 12.5, 17.5, 23.0, 28.0, 31.0,
                          29.5, 28.5, 27.0, 22.0, 16.0, 11.5])
MONTHLY_T_HIGH = np.array([19.0, 21.0, 26.0, 30.0, 33.0, 35.0,
                           34.0, 33.0, 31.0, 29.0, 24.0, 20.0])

DAYS_IN_MONTH = np.array([31, 28.25, 31, 30, 31, 30,
                          31, 31, 30, 31, 30, 31])
MINUTES_IN_MONTH = DAYS_IN_MONTH * 1440.0          # calendar ageing rate is per minute


# ── 4. Degradation model coefficients ─────────────────────────────────
# Ketjoy et al., Batteries 2025, 11(11), 429, Table 2, after Xu et al. (2018),
# with the corrections listed in CORRECTIONS.
R_GAS = 8.314            # J/(mol K)
BMS_T = 45.0             # degC; above this the battery management system limits current
T_REF = 298.15           # K (25 degC)
SOC_REF = 0.45

COEFF = dict(
    a_T1=0.9984,
    a_s1=0.955,
    a_s2=0.916,
    a_d2=0.717,
    a_t=2.484e-8,        # per minute (Xu et al. 4.14e-10 per second x 60)
)
# a_T2 is derived per run from the sampled activation energy E_A;
# a_d1 is sampled (its calibrated value is computed in degradation.py).

CORRECTIONS = {
    "calendar_ageing_linear_in_time":
        "The published calendar-ageing equation is quadratic in time and drives "
        "state of health to zero within the first year. It is reduced to the "
        "linear form of the underlying Xu et al. model, the only form that lets "
        "the published 10-year anchors be reproduced.",
    "a_d1_recalibrated":
        "The published depth-of-discharge coefficient (4.69e-4) reproduces the "
        "paper's own 10-year anchors only at a depth of discharge of about 0.06 "
        "(shallow grid-support cycling). It is recalibrated for residential deep "
        "cycling (2.23e-5 at DoD 0.8) and sampled over a band around that value.",
    "reference_temperature":
        "The paper gives T_ref = 293 K and calls it 25 degC; 25 degC is 298.15 K.",
    "forecast_energy_to_mass":
        "Forecast years 2026-2036 are published as energy and converted to mass "
        "at 8.0 kg/kWh (low forecast) and 11.5 kg/kWh (high forecast), measured "
        "from residential LFP product datasheets. The conversion is not sampled "
        "separately.",
}


# ── 5. Sampled inputs (32 dimensions) ─────────────────────────────────
# Each entry: (low, high, distribution, mode[, sigma]).
BANDS = {
    # import mass
    "p":            (0.0,    1.0,    "uniform",  None),
    "q_resid":      (0.0,    1.0,    "uniform",  None),
    "m_jitter_sd":  (0.00,   0.12,   "pert",      0.05),
    # residential battery temperature
    "T_offset":     (2.0,   22.0,    "pert",     12.0),
    "w_shared":     (0.0,    1.0,    "uniform",  None),
    "w_spread":     (0.0,    0.35,   "pert",      0.12),
    "warming_rate": (0.10,   0.60,   "normal",    0.30, 0.10),   # degC per decade
    # grid defection, which sets the daily cycling duty
    "defect_2018":  (0.00,   0.10,   "pert",      0.03),
    "defect_2036":  (0.30,   0.85,   "pert",      0.55),
    "y_mid":        (2024.0, 2029.0, "pert",   2026.0),
    # state-of-health thresholds
    "soh_retire18": (0.70,   0.80,   "pert",      0.75),
    "soh_retire36": (0.62,   0.76,   "pert",      0.70),
    "soh_eol_keep": (0.40,   0.50,   "pert",      0.45),
    "soh_eol_tel":  (0.38,   0.45,   "triang",    0.40),
    # telecom second life
    "T_tel":        (22.0,  35.0,    "pert",     27.0),
    "SOC_tel":      (0.70,   0.95,   "pert",      0.85),
    "DOD_tel":      (0.20,   0.50,   "pert",      0.30),
    "N_tel_base":   (0.30,   0.90,   "pert",      0.50),
    "N_tel_growth": (0.00,   0.60,   "pert",      0.25),
    "refurb_gain":  (0.00,   0.08,   "pert",      0.03),
    "divert_mid":   (2026.0, 2034.0, "pert",   2030.0),
    # collection: positions within each policy scenario's own band (see
    # COLL_SCENARIOS), so one run sits at the same relative place in all three
    "coll_u1":      (0.0,    1.0,    "uniform",  None),
    "coll_u2":      (0.0,    1.0,    "uniform",  None),
    "coll_mult_keep":   (0.30, 0.90, "pert",      0.55),
    "coll_mult_divert": (0.80, 1.30, "pert",      1.10),
    # losses and heat derating
    "early_loss":   (0.00,   0.08,   "pert",      0.03),
    "derate_frac":  (0.30,   0.90,   "pert",      0.60),
    # spread of service life within a cohort
    "life_cv":      (0.08,   0.30,   "pert",      0.18),
    # degradation
    "E_A":          (25.0,  45.0,    "normal",   32.1, 4.0),
    "a_d1":         (1.5e-5, 3.0e-5, "uniform",  None),
}
# E_A is centred on 32.1 kJ/mol: the paper's fitted a_T2 = 3860.7 implies
# E_A = 3860.7 x 8.314 / 1000 = 32.1, so the median run reproduces it.

PARAM_ORDER = {          # parameter -> column in the unit hypercube
    "p": 0, "q_resid": 1, "m_jitter_sd": 2,
    "T_offset": 3, "w_shared": 4, "w_spread": 5, "warming_rate": 6,
    "defect_2018": 7, "defect_2036": 8, "y_mid": 9,
    "soh_retire18": 10, "soh_retire36": 11,
    "soh_eol_keep": 12, "soh_eol_tel": 13,
    "T_tel": 14, "SOC_tel": 15, "DOD_tel": 16,
    "N_tel_base": 17, "N_tel_growth": 18, "refurb_gain": 19,
    "divert_mid": 20,
    # columns 21-22: the end-of-life fork (see FORK_COLS)
    "coll_u1": 23, "coll_u2": 24,
    "coll_mult_keep": 25, "coll_mult_divert": 26,
    "early_loss": 27, "derate_frac": 28, "life_cv": 29,
    "E_A": 30, "a_d1": 31,
}

# The end-of-life split (second life / kept at home / discarded) is a Dirichlet
# draw built from two independent columns by stick-breaking.
FORK_COLS = (21, 22)
FORK_ALPHA = (1.5, 3.0, 5.5)          # mean fractions 0.15 / 0.30 / 0.55

# Residential share depends on import volume. Sobol indices need independent
# inputs, so instead of correlating the two, the share position q is built
# from the import position p and an independent residual:
#     q = Q_BETA * p + (1 - Q_BETA) * q_resid
# Q_BETA = 0.33 gives corr(p, q) of about 0.41.
Q_BETA = 0.33

# Plain-language names, used in tables and figures.
PARAM_LABELS = {
    "p": "Position in the import envelope",
    "q_resid": "Residential share, part not tied to import volume",
    "m_jitter_sd": "Year-to-year noise in the import records",
    "T_offset": "Extra heat inside the battery enclosure",
    "w_shared": "Position in the seven-city temperature band",
    "w_spread": "Month-to-month wander within that band",
    "warming_rate": "Warming trend",
    "defect_2018": "Share of homes mostly off-grid in 2018",
    "defect_2036": "Share of homes mostly off-grid in 2036",
    "y_mid": "Year the move off-grid is half complete",
    "soh_retire18": "Health at retirement, 2018 import year",
    "soh_retire36": "Health at retirement, 2036 import year",
    "soh_eol_keep": "Health at which a kept-at-home battery is discarded",
    "soh_eol_tel": "Health at which a second-life battery is discarded",
    "T_tel": "Battery temperature at telecom sites",
    "SOC_tel": "Charge level in telecom use",
    "DOD_tel": "Depth of discharge in telecom use",
    "N_tel_base": "Telecom cycling rate in 2018",
    "N_tel_growth": "Growth in telecom cycling to 2036",
    "refurb_gain": "Health gained by refurbishment for second life",
    "divert_mid": "Year the second-life market is half developed",
    "coll_u1": "Eventual collection rate (position in policy range)",
    "coll_u2": "Collection ramp-up year (position in policy range)",
    "coll_mult_keep": "Collection multiplier, kept-at-home batteries",
    "coll_mult_divert": "Collection multiplier, second-life batteries",
    "early_loss": "Share lost in the first year (failure or theft)",
    "derate_frac": "Cycle-ageing reduction above 45 °C",
    "life_cv": "Spread of service life within one import year",
    "E_A": "Activation energy (how much heat speeds up ageing)",
    "a_d1": "Depth-of-discharge ageing coefficient",
    "fork_divert": "Share of retired batteries sent to second life",
    "fork_keep": "Share of retired batteries kept at home",
}


# ── 6. Grid defection -> daily duty ───────────────────────────────────
# With solar panels, a home battery cycles every day; evening load-shedding adds
# extra discharges on top. One defection draw sets cycles per day, depth of
# discharge and state of charge together, so a run cannot combine heavy
# defection with shallow cycling. These constants are reasoned from system
# sizing and battery-management practice, not measured.
DEFECT_MAP = dict(
    n_base=0.70, n_slope=1.20, n_cap=2.4,     # equivalent full cycles per day
    dod_base=0.60, dod_slope=0.20,            # 0.80 ceiling = 20 % reserve
    soc_base=0.75, soc_slope=-0.10,
)
LOGISTIC_K = 0.5          # steepness of the defection curve


def defect_frac(years, d18, d36, y_mid, k=LOGISTIC_K):
    """Logistic grid-defection trajectory, scaled to d18 in 2018 and d36 in 2036.

    Logistic because defection took off around 2023-24 when panel prices fell,
    rather than rising steadily from 2018.
    """
    years = np.asarray(years, dtype=float)
    s = lambda t: 1.0 / (1.0 + np.exp(-k * (t - y_mid)))   # noqa: E731
    s0, s1 = s(2018.0), s(2036.0)
    return d18 + (d36 - d18) * (s(years) - s0) / (s1 - s0)


# ── 7. Collection policy scenarios ────────────────────────────────────
# Collection is a policy lever applied after the model has decided when each
# tonne reaches end of life, so it changes how much is recovered, never how
# much arises. The rate ramps up over time from COLL_FLOOR x its mature value.
# Each scenario has its own PERT band (low, mode, high) for the mature rate
# c_inf and the ramp midpoint year t_mid.
COLL_FLOOR = 0.15        # share of the mature rate already in place in 2018
COLL_K = 0.18            # ramp steepness (about 25 years from floor to plateau)

COLL_SCENARIOS = {
    "bau": dict(label="Business-as-usual",
                c_inf=(0.04, 0.10, 0.18), t_mid=(2046.0, 2052.0, 2060.0),
                note="informal recovery only, no producer responsibility"),
    "announced": dict(label="Announced policy",
                      c_inf=(0.22, 0.35, 0.48), t_mid=(2038.0, 2042.0, 2048.0),
                      note="extended producer responsibility from the mid-2030s"),
    "ambitious": dict(label="Ambitious policy",
                      c_inf=(0.50, 0.65, 0.78), t_mid=(2031.0, 2035.0, 2040.0),
                      note="EU Batteries Regulation-like trajectory, started now"),
}
SOBOL_SCENARIO = "announced"   # scenario used for the collected-mass Sobol analysis


# ── Consistency checks ────────────────────────────────────────────────
assert len(PARAM_ORDER) + len(FORK_COLS) == N_DIM
assert set(PARAM_ORDER) == set(BANDS)
