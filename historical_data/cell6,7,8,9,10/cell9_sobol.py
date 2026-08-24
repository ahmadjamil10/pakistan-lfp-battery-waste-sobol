"""
FORGE 2026 — Cell 9: Sobol sensitivity

WHY A SEPARATE SAMPLER
----------------------
Monte Carlo asks "how wide is the output". Sobol asks "which input is
responsible for that width". The second question needs a specific
sampling design: two independent matrices A and B, plus k hybrid
matrices where column i comes from A and everything else from B.
Comparing model output across those hybrids isolates each parameter's
contribution to variance.

LHS has no such structure. Feeding LHS or plain uniform draws to
sobol.analyze returns numbers that look like indices and are
meaningless. This is the single easiest way to produce a confidently
wrong result in this notebook.

SAME transform() AS CELL 7. Both samplers emit points on the unit
hypercube; the mapping to parameter values must be identical or the band
and the indices describe different models.

COST: N x (d + 2) = 1024 x 31 = 31,744 runs. Affordable only because the
engine is closed-form and hoisted out of the cohort loop.

READING THE OUTPUT
------------------
S1  = the parameter acting alone.
ST  = including all its interactions.
ST >> S1 means the parameter matters mainly through coupling.

Expect ST >> S1 for temperature: it sits inside BOTH the calendar and
cycle terms and multiplies against SOC and DOD.

The 12 w columns SPLIT temperature-position influence twelve ways. Each
will look individually small even if temperature collectively dominates.
They are summed below — report the group, not the twelve.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:                                   # SALib >= 1.4.6
    from SALib.sample import sobol as sobol_sample
    _sample = sobol_sample.sample
except ImportError:                    # older
    from SALib.sample import saltelli
    _sample = saltelli.sample
from SALib.analyze import sobol as sobol_analyze


N_SOBOL = 1024                         # power of two — required

NAMES = [None] * N_DIM
for nm, col in PARAM_ORDER.items():
    NAMES[col] = nm
for i, col in enumerate(W_COLS):
    NAMES[col] = f"w_{MONTH_LABELS[i]}"
NAMES[FORK_COLS[0]] = "fork_divert"
NAMES[FORK_COLS[1]] = "fork_keep"

problem = {"num_vars": N_DIM, "names": NAMES, "bounds": [[0.0, 1.0]] * N_DIM}

X = _sample(problem, N_SOBOL, calc_second_order=False)
print(f"  Saltelli design: {X.shape[0]:,} runs x {N_DIM} dims")

# scalar output for the variance decomposition: cumulative waste to 2050.
# A scalar is required — Sobol decomposes the variance of ONE number.
Y = run_batch(transform(X), check_mass=False)[:, YEAR_AXIS <= 2050].sum(axis=1)

Si = sobol_analyze.analyze(problem, Y, calc_second_order=False,
                           print_to_console=False)

sob = pd.DataFrame({"param": NAMES, "S1": Si["S1"], "S1_conf": Si["S1_conf"],
                    "ST": Si["ST"], "ST_conf": Si["ST_conf"]})
save(sob, "09_sobol")

# ── group the twelve w columns ───────────────────────────────────────
is_w  = sob.param.str.startswith("w_")
grp   = pd.concat([
    sob.loc[~is_w, ["param", "S1", "ST"]],
    pd.DataFrame([{"param": "w_temperature (12)",
                   "S1": sob.loc[is_w, "S1"].sum(),
                   "ST": sob.loc[is_w, "ST"].sum()}])
]).sort_values("ST", ascending=False).reset_index(drop=True)
save(grp, "09_sobol_grouped")

print(f"\n  {'parameter':24} {'S1':>8} {'ST':>8}   ST/S1")
for _, r in grp.head(12).iterrows():
    ratio = r.ST / r.S1 if r.S1 > 1e-4 else np.inf
    print(f"  {r.param:24} {r.S1:8.3f} {r.ST:8.3f}   "
          f"{'--' if np.isinf(ratio) else f'{ratio:.1f}x'}")

print(f"\n  sum S1 = {grp.S1.sum():.3f}   (well below 1 means strong interactions)")
print(f"  sum ST = {grp.ST.sum():.3f}")


# ══════════════════════════════════════════════════════════════════════
top = grp.head(12).iloc[::-1]
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))

yy = np.arange(len(top))
ax[0].barh(yy + 0.20, top.ST, height=0.38, color="#eb6834", label="ST (total)")
ax[0].barh(yy - 0.20, top.S1, height=0.38, color="#2a78d6", label="S1 (first order)")
ax[0].set_yticks(yy)
ax[0].set_yticklabels(top.param, fontsize=9)
ax[0].set_xlabel("Sobol index")
ax[0].set_title(f"Sensitivity — cumulative waste to 2050  (N={X.shape[0]:,})")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3, axis="x")

# timing vs magnitude: which parameters move WHEN vs HOW MUCH
peak_y = YEAR_AXIS[np.argmax(run_batch(transform(X), check_mass=False), axis=1)]
Si_t = sobol_analyze.analyze(problem, peak_y.astype(float),
                             calc_second_order=False, print_to_console=False)
tim = pd.DataFrame({"param": NAMES, "ST_time": Si_t["ST"], "ST_mass": Si["ST"]})
tim = pd.concat([
    tim.loc[~is_w.values],
    pd.DataFrame([{"param": "w_temperature (12)",
                   "ST_time": tim.loc[is_w.values, "ST_time"].sum(),
                   "ST_mass": tim.loc[is_w.values, "ST_mass"].sum()}])])

ax[1].scatter(tim.ST_mass, tim.ST_time, s=45, c="#2a78d6")
for _, r in tim.iterrows():
    if max(r.ST_mass, r.ST_time) > 0.03:
        ax[1].annotate(r.param, (r.ST_mass, r.ST_time), fontsize=7,
                       xytext=(4, 4), textcoords="offset points")
lim = max(tim.ST_mass.max(), tim.ST_time.max()) * 1.15
ax[1].plot([0, lim], [0, lim], ls=":", c="#888780", lw=1)
ax[1].set_xlabel("ST on cumulative mass")
ax[1].set_ylabel("ST on peak year")
ax[1].set_title("Magnitude drivers vs timing drivers")
ax[1].grid(alpha=0.3)

plt.tight_layout()
savefig("09_sobol")
plt.show()

print("\nCell 9 OK")
