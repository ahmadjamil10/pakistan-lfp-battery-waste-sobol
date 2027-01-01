"""The run kernel: mass conservation, booking into years, time horizon."""

import subprocess
import sys

import numpy as np
import pytest

from lfp_waste import kernel as kn
from lfp_waste.config import HORIZON_START, N_YEARS
from lfp_waste.sampling import lhs

from conftest import ROOT


def test_mass_is_conserved():
    """Every tonne that enters service leaves as waste exactly once (to 1e-9).
    The model decides when waste arises, never how much."""
    _, P = lhs(512)
    W = kn.run_batch(P, check_mass=True)
    expected = kn.cohort_mass(P).sum()
    assert abs(W.sum() - expected) / expected < 1e-9


def test_booking_reports_nothing_lost_and_the_latest_arrival():
    W = np.zeros((3, N_YEARS))
    over, furthest = kn._deposit(W, np.ones(3), np.array([2025.0, 2030.5, 2040.25]),
                                 np.arange(3))
    assert over == pytest.approx(0.0)
    assert furthest == pytest.approx(2040.25)


def test_fractional_arrival_is_split_between_two_years():
    """1 t arriving at 2020.3 books 0.7 t in 2020 and 0.3 t in 2021."""
    W = np.zeros((1, N_YEARS))
    kn._deposit(W, np.array([1.0]), np.array([2020.3]), np.array([0]))
    i = 2020 - HORIZON_START
    assert W[0, i] == pytest.approx(0.7)
    assert W[0, i + 1] == pytest.approx(0.3)
    assert W.sum() == pytest.approx(1.0)


def test_2120_horizon_is_long_enough_and_2070_is_not(monkeypatch):
    """With the horizon at 2120 no waste is cut off; shrinking it to 2070
    must trip the mass-conservation check."""
    _, P = lhs(1024)
    kn.run_batch(P, check_mass=True)

    monkeypatch.setattr(kn, "HORIZON_END", 2070)
    monkeypatch.setattr(kn, "N_YEARS", 2070 - HORIZON_START + 1)
    monkeypatch.setattr(kn, "YEAR_AXIS", np.arange(HORIZON_START, 2071))
    with pytest.raises(AssertionError, match="mass not conserved"):
        kn.run_batch(P, check_mass=True)


def test_same_inputs_give_identical_results():
    _, P = lhs(128)
    assert np.array_equal(kn.run_batch(P, check_mass=False),
                          kn.run_batch(P, check_mass=False))


def test_importing_the_package_runs_nothing_and_writes_nothing(tmp_path):
    """Importing every module in a fresh interpreter succeeds and creates no files."""
    code = (f"import sys; sys.path.insert(0, r'{ROOT}')\n"
            "import lfp_waste.pipeline, lfp_waste.plotting\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert list(tmp_path.iterdir()) == []
