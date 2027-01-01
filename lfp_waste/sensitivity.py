"""Global sensitivity analysis: Sobol indices from a Saltelli design.

Sobol indices need the cross-sampled Saltelli design (SALib); passing the
Latin hypercube sample to the analysis would give meaningless numbers. The
design goes through the same `transform` and kernel as the Monte Carlo, and
the model is run once; three outputs are analysed from that single batch:

  arisings_2050  cumulative end-of-life mass to 2050      (magnitude)
  peak_year      year of the highest annual arisings      (timing)
  collected      total collected mass, announced policy   (policy)

SALib scrambles the Sobol sequence and bootstraps the confidence intervals
with random numbers, so both are seeded.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample

from .config import N_DIM, N_SOBOL, SEED, YEAR_AXIS
from . import envelope as env
from .inputs import (CONV_HI, CONV_LO, ENV_YEARS, FCST_GWH_HIGH, FCST_GWH_LOW,
                     HIST_HIGH_T, HIST_LOW_T, Q_BETA, SOBOL_SCENARIO)
from .kernel import _JIT_PRIMES, collected_total, run_batch
from .sampling import column_names, transform


def problem():
    """SALib problem definition over the 32 hypercube columns."""
    return {"num_vars": N_DIM, "names": column_names(),
            "bounds": [[0.0, 1.0]] * N_DIM}


def saltelli_design(n_base=N_SOBOL, seed=SEED):
    """Saltelli sample without second-order terms: n_base * (N_DIM + 2) rows."""
    return sobol_sample.sample(problem(), n_base, calc_second_order=False,
                               seed=seed)


def _indices(prob, Y, seed):
    Si = sobol_analyze.analyze(prob, Y, calc_second_order=False,
                               print_to_console=False, seed=seed)
    return pd.DataFrame({"param": prob["names"], "S1": Si["S1"],
                         "S1_conf": Si["S1_conf"], "ST": Si["ST"],
                         "ST_conf": Si["ST_conf"]})


def sobol_indices(n_base=N_SOBOL, seed=SEED):
    """Run the Saltelli design and return Sobol indices for the three outputs.

    Returns (indices, n_runs) where indices is a dict of DataFrames with
    columns param, S1, S1_conf, ST, ST_conf.
    """
    prob = problem()
    X = saltelli_design(n_base, seed)
    P = transform(X)
    W, WS = run_batch(P, check_mass=False, by_stream=True)

    outputs = {
        "arisings_2050": W[:, YEAR_AXIS <= 2050].sum(axis=1),
        "peak_year": YEAR_AXIS[np.argmax(W, axis=1)].astype(float),
        "collected": collected_total(WS, P, SOBOL_SCENARIO).sum(axis=1),
    }
    return {k: _indices(prob, Y, seed) for k, Y in outputs.items()}, X.shape[0]


# ── decomposing the envelope position ─────────────────────────────────
# The import position p bundles three independent uncertainties:
#   p_rec   customs vs mirror record, 2018-2025
#   p_fcst  low vs high forecast scenario, 2026-2036
#   p_conv  8.0 vs 11.5 kg/kWh
# Total cumulative mass depends only on the mass track, so it can be computed
# in closed form for any combination without running the kernel.
def envelope_total_mass(p_rec, p_fcst, p_conv, q_resid, zeta):
    """Cumulative residential mass (kt) for given positions of the three sources."""
    fcst = ENV_YEARS >= 2026
    n = len(p_rec)
    rec = HIST_LOW_T[None, :] + p_rec[:, None] * (HIST_HIGH_T - HIST_LOW_T)[None, :]
    gwh_lo, gwh_hi = FCST_GWH_LOW[fcst], FCST_GWH_HIGH[fcst]
    gwh = gwh_lo[None, :] + p_fcst[:, None] * (gwh_hi - gwh_lo)[None, :]
    conv = CONV_LO + p_conv * (CONV_HI - CONV_LO)
    knots = np.concatenate([rec, gwh * 1e3 * conv[:, None]], axis=1)

    total = np.empty((n, len(env.grid_y)))
    for i in range(n):
        total[i] = PchipInterpolator(ENV_YEARS, knots[i])(env.grid_y)

    q = Q_BETA * p_fcst + (1.0 - Q_BETA) * q_resid
    share = env.share_low + q[:, None] * (env.share_high - env.share_low)
    M = total * share

    jit = 2.0 * (np.modf(p_fcst[:, None] * _JIT_PRIMES[None, :])[0] - 0.5)
    jit -= (M * jit).sum(axis=1, keepdims=True) / M.sum(axis=1, keepdims=True)
    return (M * (1.0 + zeta[:, None] * jit)).sum(axis=1) / 1e3


def envelope_decomposition(n_base=N_SOBOL, seed=SEED):
    """Sobol indices of cumulative mass over the envelope's three sources
    (plus the share residual and the reporting-noise amplitude).

    Returns (indices DataFrame, n_runs).
    """
    prob = {"num_vars": 5,
            "names": ["p_rec", "p_fcst", "p_conv", "q_resid", "zeta"],
            "bounds": [[0, 1], [0, 1], [0, 1], [0, 1], [0.0, 0.12]]}
    X = sobol_sample.sample(prob, n_base, calc_second_order=False, seed=seed)
    Y = envelope_total_mass(X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4])
    return _indices(prob, Y, seed), X.shape[0]
