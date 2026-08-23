"""
FORGE 2026 — Cell 5: boundary curves (import envelope + residential share)

Deterministic. No draws touch this, so it runs ONCE and is cached.

(It would have had to rebuild per run if `conversion` were still sampled.
It is not — the 6-11 kg/kWh factor is already embedded in the 2026+ rows,
so the spline sees tonnes throughout and can be precomputed.)

WHY PCHIP, NOT A CUBIC SPLINE
-----------------------------
The low series goes 4,123 t in 2025 -> 35,160 t in 2026: an 8.5x jump in
one step. A natural cubic spline fitted through that RINGS — it
overshoots above the 2026 value and dips below the 2025 value, and with
a jump this violent the dip can go negative. Negative import mass
propagates silently into negative waste.

PCHIP is shape-preserving: it will never overshoot the data or invent a
local extremum that is not there. That property is the whole reason for
choosing it, so it is asserted below rather than assumed.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib.pyplot as plt


# ══════════════════════════════════════════════════════════════════════
# 1. FIT
# ══════════════════════════════════════════════════════════════════════

pchip_low  = PchipInterpolator(ENV_YEARS, ENV_LOW)
pchip_high = PchipInterpolator(ENV_YEARS, ENV_HIGH)

grid_y = COHORT_YEARS.astype(float)              # 2018..2036, 19 points

total_low  = pchip_low(grid_y)
total_high = pchip_high(grid_y)

share_low  = share_curve(grid_y, SHARE_LOW_PTS)
share_high = share_curve(grid_y, SHARE_HIGH_PTS)

envelope = pd.DataFrame({
    "year":       COHORT_YEARS,
    "total_low":  total_low,
    "total_high": total_high,
    "share_low":  share_low,
    "share_high": share_high,
    "is_interp":  ~np.isin(COHORT_YEARS, ENV_YEARS),
})
save(envelope, "05_envelope")


# ══════════════════════════════════════════════════════════════════════
# 2. SHAPE CHECKS
# ══════════════════════════════════════════════════════════════════════
# Run on a dense grid, not just the 19 cohort years — overshoot between
# knots would be invisible at yearly resolution.

dense = np.linspace(ENV_YEARS[0], ENV_YEARS[-1], 2000)
d_low, d_high = pchip_low(dense), pchip_high(dense)

assert (d_low > 0).all(),  "negative values in low envelope"
assert (d_high > 0).all(), "negative values in high envelope"
print("  [1] strictly positive everywhere  PASS")

assert (d_high > d_low).all(), "high boundary crosses below low"
print("  [2] high > low at every point  PASS")

# no overshoot: between consecutive knots the curve must stay inside the
# bracketing knot values. This is the property cubic splines violate.
for name, knots, curve in [("low", ENV_LOW, d_low), ("high", ENV_HIGH, d_high)]:
    for i in range(len(ENV_YEARS) - 1):
        seg = curve[(dense >= ENV_YEARS[i]) & (dense <= ENV_YEARS[i + 1])]
        lo, hi = sorted((knots[i], knots[i + 1]))
        assert seg.min() >= lo - 1e-6 and seg.max() <= hi + 1e-6, (
            f"{name} overshoots between {ENV_YEARS[i]} and {ENV_YEARS[i+1]}")
print("  [3] no overshoot between knots  PASS")

# the 2031-2035 void is pure interpolation with no anchor — confirm it
# rises rather than sagging
gap = (grid_y >= 2030) & (grid_y <= 2036)
assert np.all(np.diff(total_low[gap]) > 0),  "low sags across 2031-2035"
assert np.all(np.diff(total_high[gap]) > 0), "high sags across 2031-2035"
print("  [4] monotone increasing across the 2031-2035 void  PASS")

# anchors must sit inside the share band
for yr, val in SHARE_ANCHORS.items():
    i = np.where(COHORT_YEARS == yr)[0][0]
    assert share_low[i] <= val <= share_high[i], (
        f"share anchor {yr} = {val} outside band "
        f"[{share_low[i]:.3f}, {share_high[i]:.3f}]")
print("  [5] share anchors inside band  PASS")


# ══════════════════════════════════════════════════════════════════════
# 3. DIAGNOSTICS
# ══════════════════════════════════════════════════════════════════════

res_low  = total_low  * share_low
res_high = total_high * share_high

print(f"\n  cumulative residential inflow 2018-2036")
print(f"    p=0, q=0 : {res_low.sum() / 1e3:8.0f} kt")
print(f"    p=1, q=1 : {res_high.sum() / 1e3:8.0f} kt")
print(f"    ratio    : {res_high.sum() / res_low.sum():8.1f}x")

wr = total_high / total_low
print(f"\n  envelope width  2018 {wr[0]:.1f}x   2025 {wr[7]:.1f}x   "
      f"2030 {wr[12]:.1f}x   2036 {wr[-1]:.1f}x")


fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

# -- full history + forecast, log ---------------------------------------
ax[0].fill_between(dense, d_low, d_high, color="#888780", alpha=0.15)
ax[0].plot(dense, d_high, c="#eb6834", lw=1.8, label="high, fitted")
ax[0].plot(dense, d_low,  c="#2a78d6", lw=1.8, label="low, fitted")
ax[0].scatter(ENV_YEARS, ENV_HIGH, c="#eb6834", s=28, zorder=5, label="knots")
ax[0].scatter(ENV_YEARS, ENV_LOW,  c="#2a78d6", s=28, zorder=5)
ax[0].axvspan(2030.5, 2035.5, color="#e34948", alpha=0.06)
ax[0].axvline(2025.5, c="#888780", ls=":", lw=1)
ax[0].set_yscale("log")
ax[0].set_ylabel("tonnes/yr  (log)")
ax[0].set_title("Import envelope, PCHIP fit")
ax[0].legend(fontsize=7, loc="upper left")
ax[0].grid(alpha=0.3, which="both")

# -- forecast era, linear — where overshoot would show ------------------
mask = dense >= 2024
ax[1].fill_between(dense[mask], d_low[mask] / 1e3, d_high[mask] / 1e3,
                   color="#888780", alpha=0.15)
ax[1].plot(dense[mask], d_high[mask] / 1e3, c="#eb6834", lw=1.8)
ax[1].plot(dense[mask], d_low[mask] / 1e3,  c="#2a78d6", lw=1.8)
k = ENV_YEARS >= 2024
ax[1].scatter(ENV_YEARS[k], ENV_HIGH[k] / 1e3, c="#eb6834", s=28, zorder=5)
ax[1].scatter(ENV_YEARS[k], ENV_LOW[k] / 1e3,  c="#2a78d6", s=28, zorder=5)
ax[1].axvspan(2030.5, 2035.5, color="#e34948", alpha=0.06)
ax[1].text(2031, 60, "interpolated\nno data", fontsize=7, color="#a32d2d")
ax[1].set_ylabel("kt/yr")
ax[1].set_title("Forecast era, linear — overshoot check")
ax[1].grid(alpha=0.3)

# -- total vs residential ----------------------------------------------
ax[2].fill_between(grid_y, total_low / 1e3, total_high / 1e3,
                   color="#888780", alpha=0.20, label="total band")
ax[2].fill_between(grid_y, res_low / 1e3, res_high / 1e3,
                   color="#2a78d6", alpha=0.35, label="residential band")
ax[2].set_ylabel("kt/yr")
ax[2].set_title("Total vs residential inflow")
ax[2].legend(fontsize=7, loc="upper left")
ax[2].grid(alpha=0.3)

plt.tight_layout()
savefig("05_envelope")
plt.show()

print("\nCell 5 OK")
