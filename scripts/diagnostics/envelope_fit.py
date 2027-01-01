"""Visual check of the envelope interpolation: no overshoot between data
points, and the total vs residential bands. Writes results/diagnostics/envelope_fit.png.

    python scripts/diagnostics/envelope_fit.py
"""
import _common  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np

from lfp_waste import envelope as env
from lfp_waste import inputs as inp
from lfp_waste import plotting as pl

dense = np.linspace(inp.ENV_YEARS[0], inp.ENV_YEARS[-1], 2000)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))

a = ax[0]
a.plot(dense, env.pchip_high(dense) / 1e3, c=pl.AMBER, lw=2, label="High, interpolated")
a.plot(dense, env.pchip_low(dense) / 1e3, c=pl.BLUE, lw=2, label="Low, interpolated")
a.scatter(inp.ENV_YEARS, inp.ENV_HIGH / 1e3, c=pl.AMBER, zorder=5, label="Data points")
a.scatter(inp.ENV_YEARS, inp.ENV_LOW / 1e3, c=pl.BLUE, zorder=5)
a.axvspan(2030.5, 2035.5, color=pl.CONTEXT, alpha=0.3, lw=0)
a.set_ylabel("kt per year")
a.set_title("PCHIP interpolation of the envelope", loc="left")
a.legend(fontsize=9)

b = ax[1]
b.fill_between(env.grid_y, env.total_low / 1e3, env.total_high / 1e3, color=pl.CONTEXT,
               alpha=0.5, lw=0, label="Total imports")
b.fill_between(env.grid_y, env.total_low * env.share_low / 1e3,
               env.total_high * env.share_high / 1e3, color=pl.TEAL, alpha=0.45,
               lw=0, label="Residential")
b.set_ylabel("kt per year")
b.set_title("Total vs residential bands", loc="left")
b.legend(fontsize=9)

fig.tight_layout()
fig.savefig(_common.out_path("envelope_fit"))
print(f"-> {_common.out_path('envelope_fit')}")
