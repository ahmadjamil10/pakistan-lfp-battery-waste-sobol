"""Import envelope and residential share: data and interpolation."""

import csv
import pathlib

import numpy as np
import pytest

from lfp_waste import envelope as env
from lfp_waste import inputs as inp
from lfp_waste.config import COHORT_YEARS

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "import_envelope.csv"


@pytest.fixture(scope="module")
def dense():
    d = np.linspace(inp.ENV_YEARS[0], inp.ENV_YEARS[-1], 2000)
    return d, env.pchip_low(d), env.pchip_high(d)


def test_envelope_is_positive_everywhere(dense):
    """Interpolated imports never dip to zero or below between data points."""
    _, lo, hi = dense
    assert (lo > 0).all() and (hi > 0).all()


def test_high_bound_stays_above_low_bound(dense):
    """The two bounds never cross."""
    _, lo, hi = dense
    assert (hi > lo).all()


def test_no_overshoot_between_data_points(dense):
    """Between two data points the curve stays within their values (the reason
    for shape-preserving PCHIP interpolation)."""
    d, lo_c, hi_c = dense
    for knots, curve in [(inp.ENV_LOW, lo_c), (inp.ENV_HIGH, hi_c)]:
        for i in range(len(inp.ENV_YEARS) - 1):
            seg = curve[(d >= inp.ENV_YEARS[i]) & (d <= inp.ENV_YEARS[i + 1])]
            lo, hi = sorted((knots[i], knots[i + 1]))
            assert seg.min() >= lo - 1e-6 and seg.max() <= hi + 1e-6


def test_imports_keep_rising_across_the_2031_2035_data_gap():
    gap = (env.grid_y >= 2030) & (env.grid_y <= 2036)
    assert np.all(np.diff(env.total_low[gap]) > 0)
    assert np.all(np.diff(env.total_high[gap]) > 0)


def test_reported_residential_shares_lie_inside_the_band():
    for yr, val in inp.SHARE_ANCHORS.items():
        i = int(np.where(COHORT_YEARS == yr)[0][0])
        assert env.share_low[i] <= val <= env.share_high[i]


def test_interpolation_passes_through_every_data_point():
    assert np.allclose(env.pchip_low(inp.ENV_YEARS), inp.ENV_LOW)
    assert np.allclose(env.pchip_high(inp.ENV_YEARS), inp.ENV_HIGH)


def test_one_value_per_import_cohort():
    assert len(env.grid_y) == len(COHORT_YEARS) == 19


def test_model_inputs_match_the_published_data_file():
    """The numbers in inputs.py equal data/import_envelope.csv, and the
    forecast energy is converted to mass at 8.0 and 11.5 kg/kWh."""
    with open(DATA, newline="") as fh:
        rows = {int(r["year"]): r for r in csv.DictReader(fh)}
    for i, y in enumerate(inp.ENV_YEARS):
        r = rows[int(y)]
        if y <= 2025:
            assert inp.ENV_LOW[i] == float(r["low_tonnes"])
            assert inp.ENV_HIGH[i] == float(r["high_tonnes"])
        else:
            assert inp.ENV_LOW[i] == float(r["low_gwh"]) * 1e3 * inp.CONV_LO
            assert inp.ENV_HIGH[i] == float(r["high_gwh"]) * 1e3 * inp.CONV_HI
    assert (inp.CONV_LO, inp.CONV_HI) == (8.0, 11.5)
