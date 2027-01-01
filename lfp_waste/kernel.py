"""The run kernel: cohorts -> service life -> end-of-life fork -> waste by year.

`run_batch(P)` takes a dict of parameter arrays (from `sampling.transform`) and
returns the end-of-life mass booked into each calendar year, for every run.
The Latin hypercube and the Saltelli design drive the same kernel.

Two tracks stay separate until the fork:
  mass track    import position, share position -> tonnes entering service
  physics track climate, duty, ageing parameters -> service lifetimes
The kernel only decides WHEN a tonne becomes waste, never how much; every run
is checked for mass conservation.
"""

import numpy as np
from scipy.stats import norm

from .config import COHORT_YEARS, HORIZON_END, HORIZON_START, N_YEARS, YEAR_AXIS
from .degradation import annual_damage, years_between
from .envelope import share_high, share_low, total_high, total_low
from .inputs import (COEFF, COLL_FLOOR, COLL_K, COLL_SCENARIOS, DEFECT_MAP,
                     MONTHLY_T_HIGH, MONTHLY_T_LOW, defect_frac)
from .sampling import map_unit

# Packs in one cohort do not all fail in the same year. Annual damage is spread
# over a lognormal with median D and coefficient of variation `life_cv`,
# evaluated at N_SMEAR equal-weight quantiles; the weights sum to one, so mass
# is conserved exactly and the closed form still applies.
N_SMEAR = 7
_SMEAR_Q = (np.arange(N_SMEAR) + 0.5) / N_SMEAR
_SMEAR_Z = norm.ppf(_SMEAR_Q)

# Year-to-year reporting noise on tonnage: a deterministic pattern per run
# (a function of p, so the sampling designs stay intact), centred so that a
# run's total mass is unchanged and only its spread across years moves.
_JIT_PRIMES = np.array([7, 11, 13, 17, 19, 23, 29, 31, 37, 41,
                        43, 47, 53, 59, 61, 67, 71, 73, 79], dtype=float)

# Telecom operators accept packs only above a minimum state of health,
# with a soft ramp between these two values.
TEL_GATE_LO = 0.68
TEL_GATE_HI = 0.72


def _deposit(W, mass, arrival, run_idx):
    """Book `mass` into calendar-year bins at fractional arrival years.

    Mass is split between the two neighbouring years in proportion, because
    rounding fractional lifetimes would create artificial spikes.

    Returns (over, furthest): mass that fell past HORIZON_END (should be zero)
    and the latest arrival year seen.
    """
    pos = arrival - HORIZON_START
    idx = np.floor(pos).astype(int)
    frac = pos - idx

    lo_ok = (idx >= 0) & (idx < N_YEARS)
    hi_ok = (idx + 1 >= 0) & (idx + 1 < N_YEARS)

    np.add.at(W, (run_idx[lo_ok], idx[lo_ok]), (mass * (1 - frac))[lo_ok])
    np.add.at(W, (run_idx[hi_ok], idx[hi_ok] + 1), (mass * frac)[hi_ok])

    over = ((mass * (1 - frac)) * ~lo_ok).sum() + ((mass * frac) * ~hi_ok).sum()
    arrival = np.asarray(arrival, dtype=float)
    furthest = float(arrival.max()) if arrival.size else float(HORIZON_START)
    return over, furthest


def cohort_mass(P):
    """Residential tonnes entering service, per run and cohort year -> (n, 19).

    The single definition of cohort mass: the kernel and the mass-conservation
    test both call it.
    """
    jit = 2.0 * (np.modf(P["p"][:, None] * _JIT_PRIMES[None, :])[0] - 0.5)
    total = total_low + P["p"][:, None] * (total_high - total_low)   # (n, 19)
    share = share_low + P["q"][:, None] * (share_high - share_low)
    M = total * share
    # centre the noise mass-weighted, so that sum(M * jit) is exactly zero
    jit -= (M * jit).sum(axis=1, keepdims=True) / M.sum(axis=1, keepdims=True)
    return M * (1.0 + P["m_jitter_sd"][:, None] * jit)


def run_batch(P, check_mass=True, by_stream=False):
    """End-of-life arisings for every run.

    P          : dict of (n,) arrays from `sampling.transform`
    by_stream  : also return arisings split into discard / keep / divert
    returns    : W, tonnes, shape (n, N_YEARS)   [and WS, dict of the same shape]
    """
    n = len(P["p"])
    run_idx = np.arange(n)
    W = np.zeros((n, N_YEARS))
    WS = ({k: np.zeros((n, N_YEARS)) for k in ("discard", "keep", "divert")}
          if by_stream else None)

    kw = dict(a_T1=COEFF["a_T1"], a_s1=COEFF["a_s1"], a_s2=COEFF["a_s2"],
              a_d2=COEFF["a_d2"], a_t=COEFF["a_t"],
              a_T2=P["a_T2"], a_d1=P["a_d1"])

    # cell temperature from the run's climate position plus enclosure heating
    T_base = (MONTHLY_T_LOW
              + P["w"] * (MONTHLY_T_HIGH - MONTHLY_T_LOW)
              + P["T_offset"][:, None])                          # (n, 12) degC

    M = cohort_mass(P)                                           # (n, 19)

    sig = np.sqrt(np.log(1.0 + P["life_cv"] ** 2))
    smear = np.exp(sig[:, None] * _SMEAR_Z[None, :])             # (n, N_SMEAR)

    lost = 0.0
    furthest = float(HORIZON_START)
    for j, y in enumerate(COHORT_YEARS):
        yf = float(y)
        d = defect_frac(yf, P["defect_2018"], P["defect_2036"], P["y_mid"])

        n_daily = np.minimum(DEFECT_MAP["n_base"] + DEFECT_MAP["n_slope"] * d,
                             DEFECT_MAP["n_cap"])
        dod = DEFECT_MAP["dod_base"] + DEFECT_MAP["dod_slope"] * d
        soc = DEFECT_MAP["soc_base"] + DEFECT_MAP["soc_slope"] * d

        # warming applied at the installation year (it does not accumulate
        # over service life, which is conservative)
        dT = P["warming_rate"] * (yf - HORIZON_START) / 10.0
        T_cell = T_base + dT[:, None] + 273.15

        D_res = annual_damage(T_cell, soc, dod, n_daily,
                              derate_frac=P["derate_frac"], **kw)

        # retirement threshold drifts linearly from the 2018 to the 2036 cohort
        frac_y = (yf - 2018.0) / (2036.0 - 2018.0)
        soh_ret = P["soh_retire18"] + frac_y * (P["soh_retire36"]
                                                - P["soh_retire18"])

        # telecom duty grows as networks build out
        n_tel = P["N_tel_base"] * (1.0 + P["N_tel_growth"] * frac_y)
        D_tel = annual_damage(
            np.repeat(P["T_tel"][:, None] + 273.15, 12, axis=1),
            P["SOC_tel"], P["DOD_tel"], n_tel, **kw)

        # refurbishment re-grades the pack at transfer; the replaced modules
        # are scrapped at once
        soh_tel0 = np.minimum(soh_ret + P["refurb_gain"], 0.95)
        L_tel = years_between(soh_tel0, P["soh_eol_tel"], D_tel)

        # diversion grows with the second-life market, and only packs healthy
        # enough for telecom are accepted
        ramp = 1.0 / (1.0 + np.exp(-0.8 * (yf - P["divert_mid"])))
        elig = np.clip((soh_tel0 - TEL_GATE_LO) / (TEL_GATE_HI - TEL_GATE_LO),
                       0.0, 1.0)

        div_ok = P["divert"] * ramp * elig
        div_send = div_ok * (1.0 - P["refurb_gain"])
        div_drop = div_ok * P["refurb_gain"]            # scrapped at transfer
        keep_f = P["keep"]
        discard_f = 1.0 - div_send - div_drop - keep_f  # absorbs rejected packs

        # early failure or theft: scrapped within a year of installation
        surv = 1.0 - P["early_loss"]
        m = M[:, j]
        o, f = _deposit(W, m * P["early_loss"], np.full(n, yf + 1.0), run_idx)
        if by_stream:
            _deposit(WS["discard"], m * P["early_loss"],
                     np.full(n, yf + 1.0), run_idx)
        lost += o
        furthest = max(furthest, f)

        for k in range(N_SMEAR):
            Dk = D_res * smear[:, k]
            L_res = years_between(1.0, soh_ret, Dk)
            L_keep = years_between(1.0, P["soh_eol_keep"], Dk)
            wk = surv / N_SMEAR
            for stream, frac_arr, arr in (("discard", discard_f + div_drop, y + L_res),
                                          ("keep", keep_f, y + L_keep),
                                          ("divert", div_send, y + L_res + L_tel)):
                o, f = _deposit(W, m * frac_arr * wk, arr, run_idx)
                if by_stream:
                    _deposit(WS[stream], m * frac_arr * wk, arr, run_idx)
                lost += o
                furthest = max(furthest, f)

    if check_mass:
        expected = M.sum(axis=1).sum()
        got = W.sum()
        rel = abs(got - expected) / expected
        assert rel < 1e-9, (
            f"mass not conserved: {rel:.2e} relative error, "
            f"{lost / expected:.3%} fell past {HORIZON_END}. "
            f"Furthest arrival {furthest:.0f}; "
            f"set HORIZON_END >= {furthest + 5:.0f}")
    return (W, WS) if by_stream else W


# ── collection ────────────────────────────────────────────────────────
def collection_curve(P, scenario):
    """Collection rate by arising year under one scenario -> (n, N_YEARS)."""
    sc = COLL_SCENARIOS[scenario]
    c_inf = map_unit(P["coll_u1"], (*sc["c_inf"][::2], "pert", sc["c_inf"][1]))
    t_mid = map_unit(P["coll_u2"], (*sc["t_mid"][::2], "pert", sc["t_mid"][1]))
    ramp = 1.0 / (1.0 + np.exp(-COLL_K * (YEAR_AXIS[None, :] - t_mid[:, None])))
    r0 = 1.0 / (1.0 + np.exp(-COLL_K * (HORIZON_START - t_mid)))[:, None]
    ramp = (ramp - r0) / (1.0 - r0)                  # 0 in 2018, rising to 1
    return c_inf[:, None] * (COLL_FLOOR + (1.0 - COLL_FLOOR) * ramp)


def collected_by_stream(WS, P, scenario):
    """Collected mass per stream. Packs that died at home are harder to
    recover than packs swapped out through a dealer."""
    base = collection_curve(P, scenario)
    mult = {"discard": 1.0,
            "keep": P["coll_mult_keep"][:, None],
            "divert": P["coll_mult_divert"][:, None]}
    return {k: WS[k] * np.clip(base * mult[k], 0.0, 1.0) for k in WS}


def collected_total(WS, P, scenario):
    """Total collected mass by year under one scenario -> (n, N_YEARS)."""
    return sum(collected_by_stream(WS, P, scenario).values())
