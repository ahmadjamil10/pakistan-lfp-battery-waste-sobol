"""Yearly import and residential-share curves, 2018-2036.

Built once, without sampling. The envelope is interpolated with PCHIP rather
than a cubic spline because it is shape-preserving: the low series jumps from
4,123 t (2025) to about 47,000 t (2026), a step a cubic spline would ring
across and dip below zero.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from .config import COHORT_YEARS
from .inputs import ENV_HIGH, ENV_LOW, ENV_YEARS, SHARE_HIGH_PTS, SHARE_LOW_PTS


def share_curve(years, pts):
    """Linear interpolation through {year: share} points."""
    yy = np.array(sorted(pts))
    return np.interp(years, yy, [pts[y] for y in yy])


pchip_low = PchipInterpolator(ENV_YEARS, ENV_LOW)
pchip_high = PchipInterpolator(ENV_YEARS, ENV_HIGH)

grid_y = COHORT_YEARS.astype(float)                 # 2018..2036

total_low = pchip_low(grid_y)                       # tonnes per year
total_high = pchip_high(grid_y)
share_low = share_curve(grid_y, SHARE_LOW_PTS)
share_high = share_curve(grid_y, SHARE_HIGH_PTS)


def envelope_table():
    """The interpolated bands as a table, one row per cohort year."""
    return pd.DataFrame({
        "year": COHORT_YEARS,
        "total_low": total_low,
        "total_high": total_high,
        "share_low": share_low,
        "share_high": share_high,
        "is_interp": ~np.isin(COHORT_YEARS, ENV_YEARS),
    })
