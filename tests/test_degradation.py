"""Battery ageing model: calibration, closed form and physical behaviour."""

import numpy as np
import pytest

from lfp_waste import degradation as dg
from lfp_waste.inputs import BANDS, COEFF, DAYS_IN_MONTH, MINUTES_IN_MONTH, \
    MONTHLY_T_HIGH, MONTHLY_T_LOW, SOC_REF, T_REF
from lfp_waste.sampling import lhs

A_T2 = dg.A_T2_PAPER
KW = dict(a_T2=A_T2, a_d1=2.2e-5, **COEFF)
MID_T = MONTHLY_T_LOW + 0.5 * (MONTHLY_T_HIGH - MONTHLY_T_LOW) + 12.0 + 273.15


def test_calibrated_coefficient_is_inside_its_sampled_band():
    """The refitted depth-of-discharge coefficient (about 2.2e-5) lies inside
    the band it is sampled from."""
    a_d1 = dg.calibrate_a_d1()
    lo, hi = BANDS["a_d1"][0], BANDS["a_d1"][1]
    assert lo <= a_d1 <= hi
    assert a_d1 == pytest.approx(2.2e-5, rel=0.15)


def test_closed_form_equals_month_by_month_loop():
    """Ten years stepped month by month give the same damage as the closed
    form, to 1e-12. This is what justifies dropping the time loop."""
    a_d1 = dg.calibrate_a_d1()
    soc, dod, n_daily = 0.70, 0.68, 0.95
    S_SOC = dg.stress_SOC(soc, COEFF["a_s1"], COEFF["a_s2"])
    f_d = 0.0
    for _ in range(10):
        for m in range(12):
            S_T = dg.stress_T(MID_T[m], COEFF["a_T1"], A_T2)
            S_D = dg.stress_DOD(dod, MID_T[m], a_d1, COEFF["a_d2"])
            f_d += COEFF["a_t"] * MINUTES_IN_MONTH[m] * S_T * S_SOC
            f_d += n_daily * DAYS_IN_MONTH[m] * S_T * S_SOC * S_D
    D = float(dg.annual_damage(MID_T, soc, dod, n_daily,
                               **{**KW, "a_d1": a_d1}))
    assert abs(f_d - D * 10.0) / f_d < 1e-12


def test_damage_rises_with_temperature_charge_depth_and_cycling():
    """Hotter, fuller, deeper or more frequent cycling always ages faster."""
    D0 = float(dg.annual_damage(MID_T, 0.70, 0.68, 0.95, **KW))
    assert float(dg.annual_damage(MID_T + 5, 0.70, 0.68, 0.95, **KW)) > D0
    assert float(dg.annual_damage(MID_T, 0.80, 0.68, 0.95, **KW)) > D0
    assert float(dg.annual_damage(MID_T, 0.70, 0.78, 0.95, **KW)) > D0
    assert float(dg.annual_damage(MID_T, 0.70, 0.68, 1.30, **KW)) > D0


def test_default_reference_values_are_the_model_constants():
    """Leaving T_ref / soc_ref out uses the constants in inputs.py."""
    assert dg.stress_T(305.0, 0.9984, A_T2) == dg.stress_T(305.0, 0.9984, A_T2, T_ref=T_REF)
    assert dg.stress_SOC(0.7, 0.955, 0.916) == dg.stress_SOC(0.7, 0.955, 0.916, soc_ref=SOC_REF)
    assert dg.stress_DOD(0.6, 305.0, 2.2e-5, 0.717) == \
        dg.stress_DOD(0.6, 305.0, 2.2e-5, 0.717, T_ref=T_REF)


def test_single_run_and_batch_give_the_same_damage():
    """A scalar call returns a scalar, and matches the same case in a batch."""
    base = MONTHLY_T_LOW + 12.0 + 273.15
    s = dg.annual_damage(base, 0.70, 0.68, 0.95, **KW)
    assert np.ndim(s) == 0
    b = dg.annual_damage(np.vstack([base, base + 3.0]),
                         np.array([0.70, 0.70]), np.array([0.68, 0.68]),
                         np.array([0.95, 0.95]),
                         **{**COEFF, "a_T2": np.array([A_T2, A_T2]),
                            "a_d1": np.array([2.2e-5, 2.2e-5])})
    assert b.shape == (2,)
    assert b[0] == pytest.approx(float(s), rel=1e-12)


def test_lifetime_and_state_of_health_are_inverses():
    """Years to reach the health reached after 8 years is exactly 8."""
    D = 0.025
    assert float(dg.years_between(1.0, dg.soh_after(8.0, D), D)) == pytest.approx(8.0, rel=1e-12)


def test_depth_of_discharge_stress_is_coupled_to_temperature():
    """Depth-of-discharge stress rises with both depth and temperature."""
    a = dg.stress_DOD(0.6, 300.0, 2.2e-5, 0.717)
    assert dg.stress_DOD(0.7, 300.0, 2.2e-5, 0.717) > a
    assert dg.stress_DOD(0.6, 315.0, 2.2e-5, 0.717) > a


def test_service_life_is_plausible():
    """At 25 degC a pack takes 8-10 years to fall to 78 % health; under
    Pakistani conditions the median life to retirement stays between 4 and
    25 years for both the 2018 and the 2036 retirement threshold."""
    a = dg.calibrate_a_d1()
    D25 = float(dg.annual_damage(np.full(12, 25 + 273.15), 0.70, 0.68, 0.95,
                                 **{**KW, "a_d1": a}))
    assert 8 <= float(dg.years_between(1.0, 0.78, D25)) <= 10

    _, P = lhs(512)
    T_cell = (MONTHLY_T_LOW + P["w"] * (MONTHLY_T_HIGH - MONTHLY_T_LOW)
              + P["T_offset"][:, None] + 273.15)
    D = dg.annual_damage(T_cell, 0.70, 0.68, 0.95,
                         **{**COEFF, "a_T2": P["a_T2"], "a_d1": P["a_d1"]})
    for k in ("soh_retire18", "soh_retire36"):
        L = dg.years_between(1.0, P[k], D)
        assert 4 < np.median(L) < 25, f"{k}: median life {np.median(L):.1f} yr"
