"""
FORGE 2026 — Cell 4: degradation engine

Pure functions. No I/O, no state, no globals mutated. Built before the
data cells because it is the only component that can fail in a way that
invalidates everything downstream.

THE CENTRAL FACT
----------------
Neither damage term depends on accumulated damage or on current SOH.
Both depend only on the month index and the run's drawn parameters. The
monthly profile repeats identically every year, so one year of damage is
a constant scalar:

    D = sum(m=1..12) [ a_t.dt_m.S(T_m).S(SOC) + n_m.S(T_m).S(SOC).S(DOD_m) ]

and since SOH = exp(-f_d) with f_d = D.t, time-to-threshold inverts:

    L = ln(SOH_start / SOH_end) / D

No stepping, no per-cohort engine calls. This is what makes ~30k
Saltelli runs affordable.

BREAKS IF: SOH ever feeds back into stress (faded capacity -> deeper DOD
to serve the same load), or the seasonal profile stops being stationary
(warming trend). Neither is in the current model.
"""

import numpy as np


# ══════════════════════════════════════════════════════════════════════
# 1. STRESS FACTORS
# ══════════════════════════════════════════════════════════════════════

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

    Note T_K inside: S(DOD) varies month to month even though DOD itself
    is one draw. Hoisting this out of the month loop silently replaces
    summer DOD stress with an annual value and loses part of the
    seasonal effect the whole design exists to capture."""
    T_ref = T_REF if T_ref is None else T_ref
    return a_d1 * dod * np.exp(a_d2 * dod * T_K / T_ref)


# ══════════════════════════════════════════════════════════════════════
# 2. ANNUAL DAMAGE  —  the 12-term sum
# ══════════════════════════════════════════════════════════════════════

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


# ══════════════════════════════════════════════════════════════════════
# 3. CALIBRATION OF a_d1
# ══════════════════════════════════════════════════════════════════════
# The published a_d1 = 4.69e-4 cannot reproduce the source paper's own
# 10-year anchors: it gives S(DOD) = 6.7e-4 at DOD 0.8, about 24x too
# large. Solving backwards, their coefficients reproduce the anchors at
# DOD ~ 0.06 — they were fitted to shallow grid-firming duty, not
# residential deep cycling.
#
# f_d is LINEAR in a_d1, so this is a closed-form least-squares fit, not
# an optimiser. Fitted at a stated reference duty; the run-time value is
# then sampled over a band around it.

ANCHORS   = {25.0: 0.80, 40.0: 0.60, 60.0: 0.40}   # degC -> SOH at 10 yr
CAL_YEARS = 10.0
CAL_SOC   = SOC_REF        # 0.45, their stated reference
CAL_DOD   = 0.80           # residential-representative depth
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


# ══════════════════════════════════════════════════════════════════════
# 4. TESTS
# ══════════════════════════════════════════════════════════════════════

def _test_calibration():
    a_d1 = calibrate_a_d1()
    lo, hi = BANDS["a_d1"][0], BANDS["a_d1"][1]
    assert lo <= a_d1 <= hi, (
        f"calibrated a_d1 = {a_d1:.3e} outside band [{lo:.1e}, {hi:.1e}] "
        f"— STOP, do not build on this")
    print(f"  [1] calibration inside band [{lo:.1e}, {hi:.1e}]  PASS")
    return a_d1


def _test_oracle(a_d1):
    """The naive month-by-month stepper must equal the closed form.
    This is what licenses deleting the loop."""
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


# ══════════════════════════════════════════════════════════════════════
print("Cell 4 — engine tests")
A_D1_CAL = _test_calibration()
D_REF    = _test_oracle(A_D1_CAL)
_test_monotonic(A_D1_CAL)

print(f"\n  reference run  D = {D_REF:.5f} /yr")
print(f"    new -> 0.78 : {float(years_between(1.00, 0.78, D_REF)):5.1f} yr")
print(f"    new -> 0.45 : {float(years_between(1.00, 0.45, D_REF)):5.1f} yr")
print(f"    0.78 -> 0.40: {float(years_between(0.78, 0.40, D_REF)):5.1f} yr")
print("\nCell 4 OK")
