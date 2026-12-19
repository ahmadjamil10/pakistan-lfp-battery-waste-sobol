# -*- coding: utf-8 -*-
"""Comment 1: split the envelope position into its three underlying uncertainties.

p currently welds together three independent things:
  p_rec   position between the customs and mirror RECORD, 2018-2025
  p_fcst  position between Shah's Scenario 1 and Scenario 3, 2026-2036
  p_conv  position between 8.0 and 11.5 kg/kWh, applied to the forecast energy

Total cumulative mass depends only on the mass track, so the decomposition needs
no kernel run: Sum_y M(y) is a closed-form function of these three plus the
share residual and the jitter amplitude.
"""
# Run from anywhere: locate the repository root, import the model from there,
# and read/write out/ relative to it.
import os, sys, pathlib
_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
os.chdir(_ROOT)
os.makedirs("out/paper_figures", exist_ok=True)
import os
os.environ["FORGE_RUN"] = "0"
import numpy as np
from scipy.interpolate import PchipInterpolator
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze
import forge2026 as fg

YRS = fg.ENV_YEARS
GRID = fg.COHORT_YEARS.astype(float)
HIST = YRS <= 2025
FCST = ~HIST
SEED = fg.SEED

REC_LO = fg._HIST_LOW                  # customs, 2018-2025
REC_HI = fg._HIST_HIGH                 # China mirror, 2018-2025
GWH_LO = fg.FCST_GWH_LOW[FCST]         # Shah Scenario 1
GWH_HI = fg.FCST_GWH_HIGH[FCST]        # Shah Scenario 3
CONV_LO, CONV_HI = fg.CONV_LO, fg.CONV_HI


def total_mass(p_rec, p_fcst, p_conv, q_resid, zeta):
    """Cumulative residential mass, kt, for the given positions."""
    n = len(p_rec)
    rec = REC_LO[None, :] + p_rec[:, None] * (REC_HI - REC_LO)[None, :]
    gwh = GWH_LO[None, :] + p_fcst[:, None] * (GWH_HI - GWH_LO)[None, :]
    conv = CONV_LO + p_conv * (CONV_HI - CONV_LO)
    fcst = gwh * 1e3 * conv[:, None]
    knots = np.concatenate([rec, fcst], axis=1)

    out = np.empty((n, len(GRID)))
    for i in range(n):                              # PCHIP per draw
        out[i] = PchipInterpolator(YRS, knots[i])(GRID)

    q = fg.Q_BETA * p_fcst + (1.0 - fg.Q_BETA) * q_resid
    share = fg.share_low + q[:, None] * (fg.share_high - fg.share_low)
    M = out * share

    jit = 2.0 * (np.modf(p_fcst[:, None] * fg._JIT_PRIMES[None, :])[0] - 0.5)
    jit -= (M * jit).sum(axis=1, keepdims=True) / M.sum(axis=1, keepdims=True)
    return (M * (1.0 + zeta[:, None] * jit)).sum(axis=1) / 1e3


# ── deterministic spread, for the text ───────────────────────────────
mid = np.array([0.5])
one = np.array([1.0])
zero = np.array([0.0])


def at(pr, pf, pc):
    return total_mass(np.array([pr]), np.array([pf]), np.array([pc]),
                      np.array([0.5]), np.array([0.0]))[0]


base = at(0.5, 0.5, 0.5)
print("ENVELOPE CORNERS (kt, share and jitter held at centre)")
print(f"  all low                  {at(0,0,0):8.0f}")
print(f"  all high                 {at(1,1,1):8.0f}")
print(f"  centre                   {base:8.0f}")
print("\nONE AT A TIME, others at centre (kt swing)")
for nm, f in (("import record ", lambda v: at(v, .5, .5)),
              ("forecast      ", lambda v: at(.5, v, .5)),
              ("kg/kWh        ", lambda v: at(.5, .5, v))):
    lo, hi = f(0.0), f(1.0)
    print(f"  {nm}  {lo:8.0f} -> {hi:8.0f}   swing {hi-lo:7.0f}")

# ── Sobol over the five mass-track inputs ────────────────────────────
problem = {"num_vars": 5,
           "names": ["p_rec", "p_fcst", "p_conv", "q_resid", "zeta"],
           "bounds": [[0, 1], [0, 1], [0, 1], [0, 1], [0.0, 0.12]]}
N = 4096
X = sobol_sample.sample(problem, N, calc_second_order=False, seed=SEED)
Y = total_mass(X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4])
Si = sobol_analyze.analyze(problem, Y, calc_second_order=False,
                           print_to_console=False, seed=SEED)

print(f"\nSOBOL on cumulative mass   ({len(X):,} evaluations)")
print(f"  output: {np.percentile(Y,[10,50,90]).round(0)} kt  (P10/P50/P90)")
print(f"  {'input':10} {'S1':>8} {'±':>7} {'ST':>8} {'±':>7}")
for i, nm in enumerate(problem["names"]):
    print(f"  {nm:10} {Si['S1'][i]:8.3f} {Si['S1_conf'][i]:7.3f} "
          f"{Si['ST'][i]:8.3f} {Si['ST_conf'][i]:7.3f}")
