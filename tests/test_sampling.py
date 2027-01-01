"""From the unit hypercube to parameters: distributions, fork and bookkeeping."""

import numpy as np
import pytest
from scipy.stats import beta

from lfp_waste import sampling as sp
from lfp_waste.config import N_DIM
from lfp_waste.inputs import BANDS, FORK_COLS, PARAM_ORDER, R_GAS
from lfp_waste.sampling import lhs


def test_end_of_life_fractions_sum_to_one():
    """Discard + kept + telecom = 1 for every run, and discard is positive."""
    _, P = lhs(256)
    assert np.allclose(P["discard"] + P["keep"] + P["divert"], 1.0)
    assert (P["discard"] > 0).all()


def test_parameter_arrays_have_the_right_shapes():
    _, P = lhs(10)
    assert P["w"].shape == (10, 12)          # one climate position per month
    assert P["p"].shape == (10,)
    assert P["a_T2"].shape == (10,)


def test_wrong_number_of_columns_is_rejected():
    with pytest.raises(AssertionError):
        sp.transform(np.zeros((5, N_DIM - 1)))


def test_each_parameter_reads_its_own_column():
    """Every parameter is computed from the hypercube column assigned to it."""
    U = np.linspace(0.1, 0.9, N_DIM).reshape(1, N_DIM)
    P = sp.transform(U)
    for name, col in PARAM_ORDER.items():
        expected = sp.map_unit(np.clip(U[:, col], 1e-9, 1 - 1e-9), BANDS[name])
        assert P[name][0] == pytest.approx(float(expected[0]), rel=1e-12), name


def test_arrhenius_slope_is_derived_from_activation_energy():
    _, P = lhs(16)
    assert np.allclose(P["a_T2"], P["E_A"] * 1000.0 / R_GAS)


def test_pert_distribution_matches_its_beta_definition():
    lo, hi, mode = 2.0, 22.0, 12.0
    a = 1 + 4 * (mode - lo) / (hi - lo)
    b = 1 + 4 * (hi - mode) / (hi - lo)
    for u in (0.1, 0.4, 0.85):
        assert sp._pert(u, lo, hi, mode) == pytest.approx(lo + (hi - lo) * beta.ppf(u, a, b))


def test_distributions_are_increasing_and_stay_in_bounds():
    u = np.linspace(0.001, 0.999, 50)
    assert np.all(np.diff(sp._uniform(u, 0, 1)) > 0)
    assert np.all(np.diff(sp._pert(u, 2, 22, 12)) > 0)
    assert np.all(np.diff(sp._triang(u, 0.38, 0.45, 0.40)) > 0)
    en = sp._normal(u, 25, 45, 32.1, 4.0)
    assert en.min() >= 25 and en.max() <= 45
    ep = sp._pert(u, 0.05, 0.70, 0.25)
    assert ep.min() >= 0.05 and ep.max() <= 0.70


def test_end_of_life_split_has_the_intended_averages():
    """Telecom 0.15, kept 0.30, discarded 0.55 on average."""
    _, P = lhs(4096)
    assert P["divert"].mean() == pytest.approx(0.15, abs=0.03)
    assert P["keep"].mean() == pytest.approx(0.30, abs=0.03)
    assert P["discard"].mean() == pytest.approx(0.55, abs=0.03)


def test_every_parameter_has_a_distribution():
    assert set(PARAM_ORDER) == set(BANDS)


def test_32_dimensions_in_total():
    assert len(PARAM_ORDER) + len(FORK_COLS) == N_DIM == 32


def test_each_column_is_used_exactly_once():
    cols = list(PARAM_ORDER.values()) + list(FORK_COLS)
    assert sorted(cols) == list(range(N_DIM))
