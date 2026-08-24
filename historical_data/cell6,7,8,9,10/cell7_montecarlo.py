"""
FORGE 2026 — Cell 7: Latin Hypercube Monte Carlo

WHY LHS RATHER THAN PLAIN RANDOM
--------------------------------
Random sampling clumps. With 29 dimensions and a few thousand draws you
get regions sampled repeatedly and regions missed entirely — and the
P10/P90 edges are computed from exactly the sparse tails where clumping
does the most damage. LHS slices each parameter into N equal-probability
bins and places exactly one point in each.

The model is smooth (exponentials and products, no thresholds), so LHS
is close to its best case. Expect LHS at 2,048 to beat random at 10,000.

LHS IS FIXED-N. The stratification is defined by N, so you cannot run
2,048 and append 1,000 more — regenerate the whole sample at the larger
N instead. Do not write incremental-append logic.

CONVERGENCE IS A RESULT, NOT A SANITY CHECK. Picking 10,000 because it
is a round number is not an argument. Report the N you settled on and
the evidence for it.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ══════════════════════════════════════════════════════════════════════
# 1. HEADLINE RUN
# ══════════════════════════════════════════════════════════════════════

U = qmc.LatinHypercube(d=N_DIM, seed=SEED).random(n=N_RUNS)
P = transform(U)
W = run_batch(P)

save(pd.DataFrame(W, columns=YEAR_AXIS.astype(str)), "07_montecarlo_raw")
save(pd.DataFrame({k: v for k, v in P.items() if v.ndim == 1}), "07_draws")

print(f"  {N_RUNS} runs x {N_YEARS} years")
print(f"  total waste  P10 {np.percentile(W.sum(1), 10)/1e3:,.0f} kt   "
      f"P50 {np.percentile(W.sum(1), 50)/1e3:,.0f} kt   "
      f"P90 {np.percentile(W.sum(1), 90)/1e3:,.0f} kt")


# ══════════════════════════════════════════════════════════════════════
# 2. CONVERGENCE
# ══════════════════════════════════════════════════════════════════════
# Compare against plain random at the same N, so the plot shows both
# "have we converged" and "was LHS worth it".

LADDER = [512, 1024, 2048, 4096]
conv = {}

for meth in ("lhs", "random"):
    for n in LADDER:
        if meth == "lhs":
            Un = qmc.LatinHypercube(d=N_DIM, seed=SEED + n).random(n=n)
        else:
            Un = np.random.default_rng(SEED + n).random((n, N_DIM))
        Wn = run_batch(transform(Un), check_mass=False)
        p10, p90 = np.percentile(Wn, [10, 90], axis=0)
        conv[(meth, n)] = dict(width=(p90 - p10).sum() / 1e3,
                               peak=YEAR_AXIS[np.argmax(np.median(Wn, 0))],
                               p90=p90)

print(f"\n  {'N':>6}  {'LHS band width':>16}  {'random':>10}  {'LHS peak':>9}")
for n in LADDER:
    print(f"  {n:6d}  {conv[('lhs', n)]['width']:14,.0f} kt  "
          f"{conv[('random', n)]['width']:8,.0f} kt  "
          f"{conv[('lhs', n)]['peak']:9d}")

drift = abs(conv[("lhs", 4096)]["width"] - conv[("lhs", 2048)]["width"]) \
        / conv[("lhs", 2048)]["width"]
print(f"\n  2048 -> 4096 drift in band width: {drift:.1%}")
if drift > 0.02:
    print("  >>> not converged — raise N_RUNS <<<")
else:
    print("  converged at N = 2048")


# ══════════════════════════════════════════════════════════════════════
# 3. PLOTS
# ══════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

p10, p50, p90 = np.percentile(W, [10, 50, 90], axis=0)
ax[0].fill_between(YEAR_AXIS, p10 / 1e3, p90 / 1e3, color="#2a78d6",
                   alpha=0.25, label="P10-P90")
ax[0].plot(YEAR_AXIS, p50 / 1e3, c="#2a78d6", lw=2, label="P50")
ax[0].axvline(2036, c="#888780", ls=":", lw=1)
ax[0].text(2036.5, ax[0].get_ylim()[1] * 0.9, "last import cohort",
           fontsize=7, color="#888780")
ax[0].set_ylabel("kt/yr")
ax[0].set_title(f"End-of-life waste wave  (N={N_RUNS}, LHS)")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

for meth, c, m in (("lhs", "#2a78d6", "o-"), ("random", "#eb6834", "s--")):
    ax[1].plot(LADDER, [conv[(meth, n)]["width"] for n in LADDER], m, c=c,
               lw=2, ms=5, label=meth)
ax[1].set_xscale("log", base=2)
ax[1].set_xlabel("N runs")
ax[1].set_ylabel("summed P10-P90 width, kt")
ax[1].set_title("Convergence — LHS vs random")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3, which="both")

for n, a in zip(LADDER, [0.3, 0.5, 0.75, 1.0]):
    ax[2].plot(YEAR_AXIS, conv[("lhs", n)]["p90"] / 1e3, c="#2a78d6",
               alpha=a, lw=1.6, label=f"N={n}")
ax[2].set_ylabel("kt/yr")
ax[2].set_title("P90 curve stability")
ax[2].legend(fontsize=8)
ax[2].grid(alpha=0.3)

plt.tight_layout()
savefig("07_montecarlo")
plt.show()

print("\nCell 7 OK")
