"""Visual check of the inputs: climate band, import envelope, residential
share and the grid-defection trajectory. Writes results/diagnostics/input_checks.png.

    python scripts/diagnostics/input_checks.py
"""
import _common  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np

from lfp_waste import inputs as inp
from lfp_waste import plotting as pl
from lfp_waste.config import COHORT_YEARS, MONTH_LABELS
from lfp_waste.envelope import share_curve

fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
m = np.arange(12)

a = ax[0, 0]
a.fill_between(m, inp.MONTHLY_T_LOW, inp.MONTHLY_T_HIGH, color=pl.CONTEXT, alpha=0.5,
               lw=0, label="Ambient band, seven cities")
a.plot(m, inp.MONTHLY_T_HIGH + 22, c=pl.ROSE, ls=":", label="Hottest cell (warmest city + 22 °C)")
a.plot(m, inp.MONTHLY_T_LOW + 2, c=pl.BLUE, ls=":", label="Coolest cell (coolest city + 2 °C)")
a.axhline(inp.BMS_T, c=pl.INK, ls="--", lw=1, label=f"{inp.BMS_T:.0f} °C limit")
a.set_xticks(m)
a.set_xticklabels(MONTH_LABELS)
a.set_ylabel("°C")
a.set_title("Temperature range", loc="left")
a.legend(fontsize=9)

b = ax[0, 1]
h, f = ~inp.ENV_IS_FORECAST, inp.ENV_IS_FORECAST
for arr, colour, label in ((inp.ENV_HIGH, pl.AMBER, "High"), (inp.ENV_LOW, pl.BLUE, "Low")):
    b.plot(inp.ENV_YEARS[h], arr[h], "o-", c=colour, label=f"{label}, measured")
    b.plot(inp.ENV_YEARS[f], arr[f], "o--", c=colour, mfc="white", label=f"{label}, forecast")
b.axvspan(2030.5, 2035.5, color=pl.CONTEXT, alpha=0.3, lw=0)
b.text(2033, 300, "no data", ha="center", fontsize=9, color=pl.MUTED)
b.set_yscale("log")
b.set_ylabel("Tonnes per year (log scale)")
b.set_title("Import envelope data points", loc="left")
b.legend(fontsize=9)

c = ax[1, 0]
yy = COHORT_YEARS.astype(float)
c.fill_between(yy, share_curve(yy, inp.SHARE_LOW_PTS) * 100,
               share_curve(yy, inp.SHARE_HIGH_PTS) * 100, color=pl.TEAL, alpha=0.3,
               lw=0, label="Share band")
c.scatter(list(inp.SHARE_ANCHORS), [v * 100 for v in inp.SHARE_ANCHORS.values()],
          c=pl.INK, zorder=5, label="Reported shares")
c.set_ylim(30, 70)
c.set_ylabel("Residential share of imports (%)")
c.set_title("Residential share", loc="left")
c.legend(fontsize=9)

d = ax[1, 1]
for d18, d36, ym, colour, label in ((0.10, 0.85, 2024, pl.ROSE, "Early and high"),
                                    (0.03, 0.55, 2026, pl.MUTED, "Central"),
                                    (0.00, 0.30, 2029, pl.BLUE, "Late and low")):
    d.plot(yy, inp.defect_frac(yy, d18, d36, ym) * 100, c=colour, lw=2, label=label)
d.set_ylim(0, 100)
d.set_ylabel("Grid defection (%)")
d.set_title("Grid-defection trajectories", loc="left")
d.legend(fontsize=9)

fig.tight_layout()
fig.savefig(_common.out_path("input_checks"))
print(f"-> {_common.out_path('input_checks')}")
