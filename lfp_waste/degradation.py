"""Battery ageing: stress factors, annual damage and service life.

Neither the calendar nor the cycle damage term depends on damage already
accumulated, only on the month and the operating conditions. The monthly
profile repeats every year, so one year of damage is a constant D and the
time between two states of health follows in closed form:

    L = ln(SOH_start / SOH_end) / D

There is no month-by-month stepping; this is what makes 139,264 Saltelli runs
affordable. The tests check the closed form against an explicit monthly loop.
"""

import numpy as np

from .inputs import (COEFF, DAYS_IN_MONTH, MINUTES_IN_MONTH, BMS_T, SOC_REF,
                     T_REF)


# ── stress factors ────────────────────────────────────────────────────
def stress_T(T_K, a_T1, a_T2, T_ref=None):
    """Arrhenius temperature stress. T_K in kelvin."""
    T_ref = T_REF if T_ref is None else T_ref
    return a_T1 * np.exp(a_T2 * (T_K - T_ref) / (T_K * T_ref))


def stress_SOC(soc, a_s1, a_s2, soc_ref=None):
    """State-of-charge stress (exponential). soc as a fraction."""
    soc_ref = SOC_REF if soc_ref is None else soc_ref
    return a_s1 * np.exp(a_s2 * (soc - soc_ref))


def stress_DOD(dod, T_K, a_d1, a_d2, T_ref=None):
    """Depth-of-discharge stress, coupled to temperature. dod as a fraction.

    Temperature sits inside this term, so the stress differs month by month
    even though the depth of discharge itself is one value per run.
    """
    T_ref = T_REF if T_ref is None else T_ref
    return a_d1 * dod * np.exp(a_d2 * dod * T_K / T_ref)


# ── annual damage ─────────────────────────────────────────────────────
def annual_damage(T_K, soc, dod, n_daily, a_T1, a_T2, a_s1, a_s2,
                  a_d1, a_d2, a_t, T_ref=None, soc_ref=None,
                  derate_frac=None):
    """Damage accumulated in one year.

    T_K      : (12,) or (n, 12)  cell temperature in kelvin
    soc, dod : scalar or (n,)    fractions
    n_daily  : scalar or (n,)    equivalent full cycles per day
    returns  : scalar or (n,)
    """
    T_K = np.atleast_2d(T_K)                                  # (n, 12)

    def col(x):
        x = np.asarray(x, dtype=float)
        return x.reshape(-1, 1) if x.ndim else x              # (n, 1) or scalar

    soc_c, dod_c, n_c = col(soc), col(dod), col(n_daily)
    a_d1_c, a_T2_c = col(a_d1), col(a_T2)

    S_T = stress_T(T_K, col(a_T1), a_T2_c, T_ref)             # (n, 12)
    S_SOC = stress_SOC(soc_c, col(a_s1), col(a_s2), soc_ref)  # (n, 1)
    S_DOD = stress_DOD(dod_c, T_K, a_d1_c, col(a_d2), T_ref)  # (n, 12)

    common = S_T * S_SOC
    calendar = col(a_t) * MINUTES_IN_MONTH * common
    cycle = n_c * DAYS_IN_MONTH * common * S_DOD

    # Above the battery-management threshold the current is limited: the cell
    # cycles less but still sits hot, so only the cycle term is reduced.
    if derate_frac is not None:
        hot = T_K > (BMS_T + 273.15)
        cycle = cycle * np.where(hot, col(derate_frac), 1.0)

    D = (calendar + cycle).sum(axis=1)
    return D[0] if D.shape[0] == 1 and np.ndim(soc) == 0 else D


def years_between(soh_a, soh_b, D):
    """Years to fall from state of health soh_a to soh_b at annual damage D."""
    return np.log(np.asarray(soh_a, float) / np.asarray(soh_b, float)) / D


def soh_after(years, D):
    """State of health after `years` at annual damage D, starting from 1."""
    return np.exp(-D * years)


def flat_profile(T_celsius, n=1):
    """The same temperature in all 12 months, in kelvin."""
    return np.full((n, 12), T_celsius + 273.15)


# ── calibration of the depth-of-discharge coefficient ─────────────────
# The published coefficients reproduce the paper's 10-year anchors only under
# shallow cycling. a_d1 is refitted so the anchors hold at a residential depth
# of discharge. Damage is linear in a_d1, so this is closed-form least squares.
ANCHORS = {25.0: 0.80, 40.0: 0.60, 60.0: 0.40}     # degC -> SOH after 10 years
CAL_YEARS = 10.0
CAL_SOC = SOC_REF        # 0.45, the paper's reference
CAL_DOD = 0.80           # residential-representative depth of discharge
CAL_N = 1.0              # one full cycle per day, as in the paper
A_D1_PUBLISHED = 4.69e-4
A_T2_PAPER = 3860.7      # the paper's fitted Arrhenius slope


def calibrate_a_d1(coeff=None, a_T2=None):
    """Least-squares a_d1 that reproduces the published 10-year anchors."""
    c = dict(COEFF) if coeff is None else dict(coeff)
    a_T2 = A_T2_PAPER if a_T2 is None else a_T2

    t_min = CAL_YEARS * 365.25 * 1440.0
    n_cyc = CAL_YEARS * 365.25 * CAL_N

    num = den = 0.0
    for T_c, soh in ANCHORS.items():
        T_K = T_c + 273.15
        S_T = stress_T(T_K, c["a_T1"], a_T2)
        S_SOC = stress_SOC(CAL_SOC, c["a_s1"], c["a_s2"])
        S_dod_per_a = CAL_DOD * np.exp(c["a_d2"] * CAL_DOD * T_K / T_REF)

        c1 = c["a_t"] * t_min * S_T * S_SOC        # calendar damage
        c2 = n_cyc * S_T * S_SOC * S_dod_per_a     # cycle damage per unit a_d1
        num += c2 * (-np.log(soh) - c1)
        den += c2 * c2
    return float(num / den)


def calibration_table(a_d1=None):
    """Target vs modelled state of health at the anchors, for a given a_d1."""
    a_d1 = calibrate_a_d1() if a_d1 is None else a_d1
    rows = []
    for T_c, soh in ANCHORS.items():
        D = annual_damage(flat_profile(T_c), CAL_SOC, CAL_DOD, CAL_N,
                          a_T2=A_T2_PAPER, a_d1=a_d1, **COEFF)
        got = float(soh_after(CAL_YEARS, D))
        rows.append(dict(temperature_C=T_c, target_soh=soh, model_soh=got,
                         error_pct=100 * (got - soh) / soh))
    return rows


A_D1_CAL = calibrate_a_d1()
