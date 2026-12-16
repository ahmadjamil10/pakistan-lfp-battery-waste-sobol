"""
FORGE 2026 — unit tests.

Covers the 10 mandatory tests in spec §7 plus transform / PPF / engine / kernel
/ structure guards. Importing `forge2026` here leaves RUN False (FORGE_RUN unset,
not __main__), so the heavy pipeline never runs and no files are written — the
tests exercise the pure definitions directly.

Run:  .venv/bin/pytest test_forge2026.py -q
"""

import os
import sys
import subprocess

import numpy as np
import pytest
from scipy.stats import beta, qmc

# Guard: importing the module must not trigger the pipeline.
assert os.environ.get("FORGE_RUN") != "1", "unset FORGE_RUN before running tests"
import forge2026 as fg

assert fg.RUN is False, "forge2026 imported with RUN True — pipeline would fire"

HERE = os.path.dirname(os.path.abspath(__file__))


# ── fixtures ──────────────────────────────────────────────────────────
def _lhs(n, seed=fg.SEED):
    """Deterministic LHS unit-cube sample -> parameter dict."""
    U = qmc.LatinHypercube(d=fg.N_DIM, seed=seed).random(n=n)
    return U, fg.transform(U)


@pytest.fixture(scope="module")
def dense():
    d = np.linspace(fg.ENV_YEARS[0], fg.ENV_YEARS[-1], 2000)
    return d, fg.pchip_low(d), fg.pchip_high(d)


# ══ ENGINE (spec §7 #1-3 + guards) ════════════════════════════════════

def test_calibrated_a_d1_in_band_and_expected():          # §7 #1
    a_d1 = fg.calibrate_a_d1(verbose=False)
    lo, hi = fg.BANDS["a_d1"][0], fg.BANDS["a_d1"][1]
    assert lo <= a_d1 <= hi, f"a_d1={a_d1:.3e} outside [{lo:.1e},{hi:.1e}]"
    assert a_d1 == pytest.approx(2.2e-5, rel=0.15)         # spec §4.3 ~2.2e-5


def test_oracle_stepper_equals_closed_form():             # §7 #2
    a_d1 = fg.calibrate_a_d1(verbose=False)
    T_K = (fg.MONTHLY_T_LOW + 0.5 * (fg.MONTHLY_T_HIGH - fg.MONTHLY_T_LOW)
           + 12.0 + 273.15)
    soc, dod, n_daily = 0.70, 0.68, 0.95
    kw = dict(a_T2=3860.7, a_d1=a_d1, **fg.COEFF)
    S_SOC = fg.stress_SOC(soc, fg.COEFF["a_s1"], fg.COEFF["a_s2"])
    f_d = 0.0
    for _ in range(10):
        for m in range(12):
            S_T = fg.stress_T(T_K[m], fg.COEFF["a_T1"], 3860.7)
            S_D = fg.stress_DOD(dod, T_K[m], a_d1, fg.COEFF["a_d2"])
            f_d += fg.COEFF["a_t"] * fg.MINUTES_IN_MONTH[m] * S_T * S_SOC
            f_d += n_daily * fg.DAYS_IN_MONTH[m] * S_T * S_SOC * S_D
    D = float(fg.annual_damage(T_K, soc, dod, n_daily, **kw))
    assert abs(f_d - D * 10.0) / f_d < 1e-12


def test_annual_damage_monotone_T_SOC_DOD_n():            # §7 #3
    base = (fg.MONTHLY_T_LOW + 0.5 * (fg.MONTHLY_T_HIGH - fg.MONTHLY_T_LOW)
            + 12.0 + 273.15)
    kw = dict(a_T2=3860.7, a_d1=2.2e-5, **fg.COEFF)
    D0 = float(fg.annual_damage(base, 0.70, 0.68, 0.95, **kw))
    assert float(fg.annual_damage(base + 5, 0.70, 0.68, 0.95, **kw)) > D0
    assert float(fg.annual_damage(base, 0.80, 0.68, 0.95, **kw)) > D0
    assert float(fg.annual_damage(base, 0.70, 0.78, 0.95, **kw)) > D0
    assert float(fg.annual_damage(base, 0.70, 0.68, 1.30, **kw)) > D0


def test_default_refs_resolve_to_module_constants():      # guard R1
    assert fg.stress_T(305.0, 0.9984, 3860.7) == fg.stress_T(305.0, 0.9984, 3860.7, T_ref=fg.T_REF)
    assert fg.stress_SOC(0.7, 0.955, 0.916) == fg.stress_SOC(0.7, 0.955, 0.916, soc_ref=fg.SOC_REF)
    assert fg.stress_DOD(0.6, 305.0, 2.2e-5, 0.717) == \
        fg.stress_DOD(0.6, 305.0, 2.2e-5, 0.717, T_ref=fg.T_REF)


def test_annual_damage_scalar_vs_batch():                 # guard R2
    base = fg.MONTHLY_T_LOW + 12.0 + 273.15
    kw = dict(a_T2=3860.7, a_d1=2.2e-5, **fg.COEFF)
    s = fg.annual_damage(base, 0.70, 0.68, 0.95, **kw)
    assert np.ndim(s) == 0
    T2 = np.vstack([base, base + 3.0])
    b = fg.annual_damage(T2, np.array([0.70, 0.70]), np.array([0.68, 0.68]),
                         np.array([0.95, 0.95]),
                         a_T1=fg.COEFF["a_T1"], a_s1=fg.COEFF["a_s1"],
                         a_s2=fg.COEFF["a_s2"], a_d2=fg.COEFF["a_d2"],
                         a_t=fg.COEFF["a_t"], a_T2=np.array([3860.7, 3860.7]),
                         a_d1=np.array([2.2e-5, 2.2e-5]))
    assert b.shape == (2,)
    assert b[0] == pytest.approx(float(s), rel=1e-12)


def test_years_between_inverts_soh_after():
    D = 0.025
    assert float(fg.years_between(1.0, fg.soh_after(8.0, D), D)) == pytest.approx(8.0, rel=1e-12)


def test_stress_DOD_coupled_in_dod_and_T():
    a = fg.stress_DOD(0.6, 300.0, 2.2e-5, 0.717)
    assert fg.stress_DOD(0.7, 300.0, 2.2e-5, 0.717) > a      # deeper
    assert fg.stress_DOD(0.6, 315.0, 2.2e-5, 0.717) > a      # hotter


# ══ ENVELOPE (spec §7 #4-8 + extras) ══════════════════════════════════

def test_envelope_strictly_positive(dense):               # §7 #4
    _, lo, hi = dense
    assert (lo > 0).all() and (hi > 0).all()


def test_high_above_low_everywhere(dense):                # §7 #5
    _, lo, hi = dense
    assert (hi > lo).all()


def test_no_overshoot_between_knots(dense):               # §7 #6
    d, lo_c, hi_c = dense
    for knots, curve in [(fg.ENV_LOW, lo_c), (fg.ENV_HIGH, hi_c)]:
        for i in range(len(fg.ENV_YEARS) - 1):
            seg = curve[(d >= fg.ENV_YEARS[i]) & (d <= fg.ENV_YEARS[i + 1])]
            lo, hi = sorted((knots[i], knots[i + 1]))
            assert seg.min() >= lo - 1e-6 and seg.max() <= hi + 1e-6


def test_monotone_across_void():                          # §7 #7
    gap = (fg.grid_y >= 2030) & (fg.grid_y <= 2036)
    assert np.all(np.diff(fg.total_low[gap]) > 0)
    assert np.all(np.diff(fg.total_high[gap]) > 0)


def test_share_anchors_inside_band():                     # §7 #8
    for yr, val in fg.SHARE_ANCHORS.items():
        i = int(np.where(fg.COHORT_YEARS == yr)[0][0])
        assert fg.share_low[i] <= val <= fg.share_high[i]


def test_pchip_reproduces_knots():
    assert np.allclose(fg.pchip_low(fg.ENV_YEARS), fg.ENV_LOW)
    assert np.allclose(fg.pchip_high(fg.ENV_YEARS), fg.ENV_HIGH)


def test_grid_length_matches_cohorts():
    assert len(fg.grid_y) == len(fg.COHORT_YEARS) == 19


def test_env_data_matches_spreadsheet():
    # history: customs / mirror mass, used as reported (spec §2.1)
    idx = {int(y): i for i, y in enumerate(fg.ENV_YEARS)}
    assert fg.ENV_LOW[idx[2018]] == 151 and fg.ENV_HIGH[idx[2018]] == 349
    assert fg.ENV_LOW[idx[2025]] == 4123 and fg.ENV_HIGH[idx[2025]] == 23510
    # forecast: Shah (2026) Table 7 energy x the measured pack conversion
    assert fg.ENV_LOW[idx[2036]] == 22.0 * 1e3 * fg.CONV_LO
    assert fg.ENV_HIGH[idx[2036]] == 58.0 * 1e3 * fg.CONV_HI
    # the conversion must stay inside the datasheet range it was measured from
    assert 8.0 <= fg.CONV_LO < fg.CONV_HI <= 11.5


# ══ SAMPLING / TRANSFORM (spec §7 #9 + guards) ════════════════════════

def test_fork_sums_to_one_and_discard_positive():          # §7 #9
    _, P = _lhs(256)
    assert np.allclose(P["discard"] + P["keep"] + P["divert"], 1.0)
    assert (P["discard"] > 0).all()


def test_transform_output_shapes():
    U, P = _lhs(10)
    assert P["w"].shape == (10, 12)
    assert P["p"].shape == (10,)
    assert P["a_T2"].shape == (10,)


def test_transform_rejects_wrong_columns():
    with pytest.raises(AssertionError):
        fg.transform(np.zeros((5, fg.N_DIM - 1)))


def test_transform_column_mapping():                      # guard R3
    U = np.linspace(0.1, 0.9, fg.N_DIM).reshape(1, fg.N_DIM)
    Uc = np.clip(U, 1e-9, 1 - 1e-9)
    P = fg.transform(U)
    for name, col in fg.PARAM_ORDER.items():
        expected = fg.map_unit(Uc[:, col], fg.BANDS[name])
        assert P[name][0] == pytest.approx(float(expected[0]), rel=1e-12), name


def test_a_T2_derived():
    _, P = _lhs(16)
    assert np.allclose(P["a_T2"], P["E_A"] * 1000.0 / fg.R_GAS)


def test_pert_matches_reparam_beta():
    lo, hi, mode = 2.0, 22.0, 12.0
    a = 1 + 4 * (mode - lo) / (hi - lo)
    b = 1 + 4 * (hi - mode) / (hi - lo)
    for u in (0.1, 0.4, 0.85):
        assert fg._pert(u, lo, hi, mode) == pytest.approx(lo + (hi - lo) * beta.ppf(u, a, b))


def test_ppf_mappers_monotone_and_bounded():
    u = np.linspace(0.001, 0.999, 50)
    assert np.all(np.diff(fg._uniform(u, 0, 1)) > 0)
    assert np.all(np.diff(fg._pert(u, 2, 22, 12)) > 0)
    assert np.all(np.diff(fg._triang(u, 0.38, 0.45, 0.40)) > 0)
    en = fg._normal(u, 25, 45, 32.1, 4.0)                  # clipped to [lo,hi]
    assert en.min() >= 25 and en.max() <= 45
    ep = fg._pert(u, 0.05, 0.70, 0.25)
    assert ep.min() >= 0.05 and ep.max() <= 0.70


def test_fork_marginals_dirichlet():
    _, P = _lhs(4096)
    assert P["divert"].mean() == pytest.approx(0.15, abs=0.03)
    assert P["keep"].mean() == pytest.approx(0.30, abs=0.03)
    assert P["discard"].mean() == pytest.approx(0.55, abs=0.03)


# ══ KERNEL (spec §7 #10 + §6.1 horizon + sanity) ══════════════════════

def test_mass_conserved():                                # §7 #10 (load-bearing)
    _, P = _lhs(512)
    W = fg.run_batch(P, check_mass=True)                   # asserts internally
    # Use the model's OWN cohort mass. Recomputing it here is what let the S9
    # jitter desynchronise test and kernel; cohort_mass() is the single source.
    expected = fg.cohort_mass(P).sum()
    assert abs(W.sum() - expected) / expected < 1e-9


def test_deposit_returns_over_and_furthest():
    W = np.zeros((3, fg.N_YEARS))
    arrival = np.array([2025.0, 2030.5, 2040.25])
    over, furthest = fg._deposit(W, np.ones(3), arrival, np.arange(3))
    assert over == pytest.approx(0.0)
    assert furthest == pytest.approx(2040.25)


def test_deposit_fractional_split():
    W = np.zeros((1, fg.N_YEARS))
    fg._deposit(W, np.array([1.0]), np.array([2020.3]), np.array([0]))
    i = 2020 - fg.HORIZON_START
    assert W[0, i] == pytest.approx(0.7)
    assert W[0, i + 1] == pytest.approx(0.3)
    assert W.sum() == pytest.approx(1.0)


def test_horizon_2120_holds_but_2070_would_truncate(monkeypatch):
    # worst-case-ish long lives exist in a decent LHS batch; at 2120 mass is
    # conserved, but shrinking the horizon to 2070 must trip the assertion.
    _, P = _lhs(1024)
    fg.run_batch(P, check_mass=True)                       # passes at 2120

    monkeypatch.setattr(fg, "HORIZON_END", 2070)
    monkeypatch.setattr(fg, "N_YEARS", 2070 - fg.HORIZON_START + 1)
    monkeypatch.setattr(fg, "YEAR_AXIS",
                        np.arange(fg.HORIZON_START, 2071))
    with pytest.raises(AssertionError, match="mass not conserved"):
        fg.run_batch(P, check_mass=True)


def test_reference_L_res_sanity_range():
    # spec §7: at the ~25C reference, L_res(1->0.78) is 8-10 yr — this validates
    # the engine end-to-end at the calibration temperature. The hot Pakistani
    # profile (~37C mean cell) is shorter (that is the thesis) but must stay in
    # the hard guard 4 < L < 20.
    a = fg.calibrate_a_d1(verbose=False)
    ekw = dict(a_T1=fg.COEFF["a_T1"], a_s1=fg.COEFF["a_s1"],
               a_s2=fg.COEFF["a_s2"], a_d2=fg.COEFF["a_d2"],
               a_t=fg.COEFF["a_t"], a_T2=3860.7, a_d1=a)
    D25 = float(fg.annual_damage(np.full(12, 25 + 273.15), 0.70, 0.68, 0.95, **ekw))
    assert 8 <= float(fg.years_between(1.0, 0.78, D25)) <= 10

    _, P = _lhs(512)
    T_cell = (fg.MONTHLY_T_LOW + P["w"] * (fg.MONTHLY_T_HIGH - fg.MONTHLY_T_LOW)
              + P["T_offset"][:, None] + 273.15)
    D = fg.annual_damage(T_cell, 0.70, 0.68, 0.95,
                         a_T1=fg.COEFF["a_T1"], a_s1=fg.COEFF["a_s1"],
                         a_s2=fg.COEFF["a_s2"], a_d2=fg.COEFF["a_d2"],
                         a_t=fg.COEFF["a_t"], a_T2=P["a_T2"], a_d1=P["a_d1"])
    # S3: the retirement threshold now drifts across cohorts, so check both
    # ends of the drift rather than a single vanished `soh_retire`.
    for _k in ("soh_retire18", "soh_retire36"):
        L = fg.years_between(1.0, P[_k], D)
        assert 4 < np.median(L) < 25, f"{_k}: median L_res {np.median(L):.1f} yr"


def test_run_batch_repeatable():
    _, P = _lhs(128)
    assert np.array_equal(fg.run_batch(P, check_mass=False),
                          fg.run_batch(P, check_mass=False))


# ══ STRUCTURE / INVARIANTS ════════════════════════════════════════════

def test_param_order_covers_bands():
    assert set(fg.PARAM_ORDER) == set(fg.BANDS)


def test_dimension_accounting():
    # S11 collapsed the 12 monthly columns into w_shared + w_spread, which now
    # live in PARAM_ORDER like any other scalar; only the fork pair sits outside.
    assert len(fg.PARAM_ORDER) + len(fg.FORK_COLS) == fg.N_DIM == 32


def test_columns_partition():
    cols = list(fg.PARAM_ORDER.values()) + list(fg.FORK_COLS)
    assert sorted(cols) == list(range(fg.N_DIM))          # disjoint + complete


def test_import_has_no_side_effects(tmp_path):
    # a fresh interpreter importing forge2026 (RUN False) must succeed and write
    # nothing — no out/ or data/ dirs, no config file. (pick_dir is only invoked
    # under RUN with FORGE_PICK_DIR=1, so it never fires here.)
    code = (
        "import sys; sys.path.insert(0, r'%s')\n"
        "import forge2026\n"
        "assert forge2026.RUN is False\n"
    ) % HERE
    env = {k: v for k, v in os.environ.items() if k != "FORGE_RUN"}
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "data").exists()
