"""
FORGE 2026 — Cell 8: results

Reported as a P10-P90 BAND WITH NO CENTRAL LINE in the headline figure.
The method is an envelope, not a forecast; a bold median invites readers
to treat it as a point estimate, which is exactly the claim we declined
to make. P50 is shown thin and dashed for orientation only.

EXPECTED SHAPE: the output is the input curve shifted right by the
service lifetime and smeared by the three-way fork. Nothing more. If
imports peak in 2036 and L_res is around 8 years, direct waste peaks in
the mid-2040s with the second-life tail arriving in the 2060s. This
falls out of the arithmetic rather than being asserted, which is the
point.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


p10, p25, p50, p75, p90 = np.percentile(W, [10, 25, 50, 75, 90], axis=0)

results = pd.DataFrame({"year": YEAR_AXIS, "p10": p10, "p25": p25,
                        "p50": p50, "p75": p75, "p90": p90})
save(results, "08_results")

# ── headline numbers ─────────────────────────────────────────────────
peak_year = YEAR_AXIS[np.argmax(W, axis=1)]            # per run
peak_mass = W.max(axis=1)
cum       = W.sum(axis=1)
cum_2040  = W[:, YEAR_AXIS <= 2040].sum(axis=1)
cum_2050  = W[:, YEAR_AXIS <= 2050].sum(axis=1)

rows = [("peak year",              peak_year,      "{:.0f}"),
        ("peak annual waste, kt",  peak_mass/1e3,  "{:,.0f}"),
        ("cumulative to 2040, kt", cum_2040/1e3,   "{:,.0f}"),
        ("cumulative to 2050, kt", cum_2050/1e3,   "{:,.0f}"),
        ("cumulative total, kt",   cum/1e3,        "{:,.0f}")]

summary = pd.DataFrame(
    [dict(metric=lab,
          p10=float(np.percentile(v, 10)),
          p50=float(np.percentile(v, 50)),
          p90=float(np.percentile(v, 90))) for lab, v, _ in rows])
save(summary, "08_summary")

print(f"  {'':24} {'P10':>10} {'P50':>10} {'P90':>10}")
for (lab, v, f), (_, r) in zip(rows, summary.iterrows()):
    print(f"  {lab:24} {f.format(r.p10):>10} {f.format(r.p50):>10} "
          f"{f.format(r.p90):>10}")

print(f"\n  peak year spread: {np.percentile(peak_year, 90) - np.percentile(peak_year, 10):.0f} yr")
print(f"  peak mass spread: {np.percentile(peak_mass, 90) / np.percentile(peak_mass, 10):.1f}x")


# ══════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# -- the waste wave ---------------------------------------------------
ax[0, 0].fill_between(YEAR_AXIS, p10/1e3, p90/1e3, color="#2a78d6",
                      alpha=0.20, label="P10-P90")
ax[0, 0].fill_between(YEAR_AXIS, p25/1e3, p75/1e3, color="#2a78d6",
                      alpha=0.25, label="P25-P75")
ax[0, 0].plot(YEAR_AXIS, p50/1e3, c="#2a78d6", lw=1, ls="--", alpha=0.7,
              label="P50 (orientation only)")
ax[0, 0].axvline(2036, c="#888780", ls=":", lw=1)
ax[0, 0].set_ylabel("kt/yr")
ax[0, 0].set_title("Residential LFP end-of-life waste wave")
ax[0, 0].legend(fontsize=8)
ax[0, 0].grid(alpha=0.3)

# -- inflow vs outflow, the shift made visible ------------------------
infl_lo = (total_low * share_low) / 1e3
infl_hi = (total_high * share_high) / 1e3
ax[0, 1].fill_between(COHORT_YEARS, infl_lo, infl_hi, color="#888780",
                      alpha=0.20, label="inflow band")
ax[0, 1].fill_between(YEAR_AXIS, p10/1e3, p90/1e3, color="#eb6834",
                      alpha=0.25, label="EOL waste band")
ax[0, 1].set_ylabel("kt/yr")
ax[0, 1].set_title("Inflow -> outflow: shifted and smeared")
ax[0, 1].legend(fontsize=8)
ax[0, 1].grid(alpha=0.3)

# -- when does the peak land ------------------------------------------
ax[1, 0].hist(peak_year, bins=np.arange(peak_year.min()-.5, peak_year.max()+1.5),
              color="#2a78d6", alpha=0.75, edgecolor="white", linewidth=0.5)
ax[1, 0].axvline(np.median(peak_year), c="#e34948", lw=2)
ax[1, 0].set_xlabel("peak year")
ax[1, 0].set_ylabel("runs")
ax[1, 0].set_title("Timing uncertainty")
ax[1, 0].grid(alpha=0.3)

# -- cumulative ------------------------------------------------------
c10, c50, c90 = [np.percentile(np.cumsum(W, axis=1), q, axis=0)
                 for q in (10, 50, 90)]
ax[1, 1].fill_between(YEAR_AXIS, c10/1e3, c90/1e3, color="#1baf7a",
                      alpha=0.25, label="P10-P90")
ax[1, 1].plot(YEAR_AXIS, c50/1e3, c="#1baf7a", lw=1, ls="--", alpha=0.7)
ax[1, 1].set_ylabel("cumulative kt")
ax[1, 1].set_title("Cumulative end-of-life mass")
ax[1, 1].legend(fontsize=8)
ax[1, 1].grid(alpha=0.3)

plt.tight_layout()
savefig("08_results")
plt.show()

print("\nCell 8 OK")
