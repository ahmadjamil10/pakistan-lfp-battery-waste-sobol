"""
FORGE 2026 — Cell 6: run kernel

    run_batch(P) -> (n_runs, n_years)

TAKES A PARAMETER DICT, NOT A SEED. This is the most important interface
decision in the codebase: Cell 7 (LHS) and Cell 9 (Saltelli) drive the
same kernel through the same transform(). If they ever diverge, the
uncertainty band and the sensitivity indices describe two different
models and nothing raises an error.

STRUCTURE
---------
Two independent tracks that never touch until deposition:

  mass track (yearly)      p, q  ->  total(y) x share(y)  ->  M_y
  physics track (monthly)  everything else  ->  D_annual  ->  lifetimes

The engine runs 19 times per batch (once per cohort year) because
defection makes duty cycle cohort-dependent — a 2019 pack ages as backup
duty, a 2033 pack as defection duty. It does NOT run once per cohort per
run; all draws are held constant across cohorts within a run.
"""

import numpy as np


N_YEARS   = HORIZON_END - HORIZON_START + 1          # 53 bins, 2018..2070
YEAR_AXIS = np.arange(HORIZON_START, HORIZON_END + 1)

# Telecom cycling rate. NOT a sampled band — hardcoded pending a source.
# Tower backup in Pakistan discharges most days but shallowly (DOD_tel
# is drawn at 0.20-0.50), so EFC/day is well under one.
# >>> KNOWN SIMPLIFICATION: reasoned, not sourced. <<<
N_TEL = 0.5


def _deposit(W, mass, arrival, run_idx):
    """Scatter `mass` into calendar-year bins at fractional `arrival`.

    Lifetimes come out fractional (e.g. 7.3 yr). Rounding to integers
    across thousands of runs creates artificial spikes in the median
    curve, so mass is split proportionally across the two adjacent bins.

    Returns mass that fell past HORIZON_END (should be zero)."""
    pos  = arrival - HORIZON_START
    idx  = np.floor(pos).astype(int)
    frac = pos - idx

    lo_ok = (idx >= 0) & (idx < N_YEARS)
    hi_ok = (idx + 1 >= 0) & (idx + 1 < N_YEARS)

    np.add.at(W, (run_idx[lo_ok], idx[lo_ok]), (mass * (1 - frac))[lo_ok])
    np.add.at(W, (run_idx[hi_ok], idx[hi_ok] + 1), (mass * frac)[hi_ok])

    return ((mass * (1 - frac)) * ~lo_ok).sum() + ((mass * frac) * ~hi_ok).sum()


def run_batch(P, check_mass=True):
    """P: dict of (n,) arrays from transform().  Returns (n, N_YEARS) tonnes."""
    n = len(P["p"])
    run_idx = np.arange(n)
    W = np.zeros((n, N_YEARS))

    # ── physics track ────────────────────────────────────────────────
    # 12 INDEPENDENT monthly positions. A run therefore mixes months near
    # the top of their band with months near the bottom, which partially
    # cancel in the annual sum — D_annual varies less across runs than a
    # single coupled draw would give, so the output band is somewhat
    # narrower. Stated in known_simplifications.
    T_cell = (MONTHLY_T_LOW
              + P["w"] * (MONTHLY_T_HIGH - MONTHLY_T_LOW)
              + P["T_offset"][:, None] + 273.15)                  # (n, 12)

    kw = dict(a_T1=COEFF["a_T1"], a_s1=COEFF["a_s1"], a_s2=COEFF["a_s2"],
              a_d2=COEFF["a_d2"], a_t=COEFF["a_t"],
              a_T2=P["a_T2"], a_d1=P["a_d1"])

    # telecom: flat setpoint, all 12 months. Active thermal management
    # means the pack sits near setpoint year-round, so no ambient profile
    # and no seasonal amplitude.
    D_tel = annual_damage(np.repeat(P["T_tel"][:, None] + 273.15, 12, axis=1),
                          P["SOC_tel"], P["DOD_tel"], N_TEL, **kw)
    L_tel = years_between(P["soh_retire"], P["soh_eol_tel"], D_tel)

    # ── mass track ───────────────────────────────────────────────────
    total = total_low  + P["p"][:, None] * (total_high - total_low)   # (n, 19)
    share = share_low  + P["q"][:, None] * (share_high - share_low)
    M     = total * share                                             # tonnes

    # ── per-cohort loop ──────────────────────────────────────────────
    lost = 0.0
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
        lost += _deposit(W, m * P["direct"], y + L_res,          run_idx)
        lost += _deposit(W, m * P["keep"],   y + L_keep,         run_idx)
        lost += _deposit(W, m * P["divert"], y + L_res + L_tel,  run_idx)

    # ── the one assertion that matters ───────────────────────────────
    # The model only decides WHEN a tonne becomes waste, never how much.
    # Any leak is a bug. This catches horizon truncation and any fork
    # inconsistency at once.
    if check_mass:
        expected = (M.sum(axis=1) * P["collection"]).sum()
        got      = W.sum()
        rel      = abs(got - expected) / expected
        assert rel < 1e-9, (
            f"mass not conserved: {rel:.2e} relative error, "
            f"{lost / expected:.3%} fell past {HORIZON_END} — "
            f"raise HORIZON_END")
    return W


# ══════════════════════════════════════════════════════════════════════
# smoke test — 64 runs
# ══════════════════════════════════════════════════════════════════════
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

print(f"\n  residential life to retire : {np.percentile(_Lres, [10, 50, 90]).round(1)} yr")
print(f"  median peak year           : {_peak}")
print(f"  total waste (64 runs, med) : {np.median(_W.sum(axis=1)) / 1e3:,.0f} kt")
print("\nCell 6 OK")
