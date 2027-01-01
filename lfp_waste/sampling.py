"""From points in the unit hypercube to model parameters.

Both the Latin hypercube Monte Carlo and the Saltelli design produce points in
[0, 1]^32. Each coordinate is mapped through the inverse CDF of its
distribution (never re-drawn with a random generator, which would destroy the
stratification), and `transform` is the single function both designs use.
"""

import numpy as np
from scipy.stats import beta, norm, qmc, triang, truncnorm

from .config import N_DIM, SEED
from .inputs import BANDS, FORK_ALPHA, FORK_COLS, PARAM_ORDER, Q_BETA, R_GAS


# ── inverse CDFs ──────────────────────────────────────────────────────
def _uniform(u, lo, hi, mode=None):
    return lo + u * (hi - lo)


def _pert(u, lo, hi, mode):
    a = 1.0 + 4.0 * (mode - lo) / (hi - lo)
    b = 1.0 + 4.0 * (hi - mode) / (hi - lo)
    return lo + (hi - lo) * beta.ppf(u, a, b)


def _triang(u, lo, hi, mode):
    return triang.ppf(u, c=(mode - lo) / (hi - lo), loc=lo, scale=hi - lo)


def _truncnorm(u, lo, hi, mode, sigma):
    a, b = (lo - mode) / sigma, (hi - mode) / sigma
    return truncnorm.ppf(u, a, b, loc=mode, scale=sigma)


def _normal(u, lo, hi, mode, sigma):
    return np.clip(norm.ppf(u, loc=mode, scale=sigma), lo, hi)


_DISPATCH = {"uniform": _uniform, "pert": _pert, "triang": _triang}


def map_unit(u, spec):
    """Map u in [0, 1] through the distribution spec = (lo, hi, dist, mode[, sigma])."""
    lo, hi, dist, mode = spec[0], spec[1], spec[2], spec[3]
    if dist == "truncnorm":
        return _truncnorm(u, lo, hi, mode, spec[4])
    if dist == "normal":
        return _normal(u, lo, hi, mode, spec[4])
    return _DISPATCH[dist](u, lo, hi, mode)


# ── the transform ─────────────────────────────────────────────────────
def transform(U):
    """(n, 32) points in the unit hypercube -> dict of parameter arrays."""
    U = np.atleast_2d(np.asarray(U, dtype=float))
    assert U.shape[1] == N_DIM, f"expected {N_DIM} columns, got {U.shape[1]}"
    U = np.clip(U, 1e-9, 1 - 1e-9)              # keep inverse CDFs finite
    P = {}

    for name, col in PARAM_ORDER.items():
        P[name] = map_unit(U[:, col], BANDS[name])

    # residential share position: import position plus an independent residual
    P["q"] = Q_BETA * P["p"] + (1.0 - Q_BETA) * P["q_resid"]

    # one shared climate position per run; months deviate around it
    dev = (np.arange(12) - 5.5) / 5.5            # -1 .. +1 over the year
    P["w"] = np.clip(P["w_shared"][:, None]
                     + P["w_spread"][:, None] * dev[None, :], 0.0, 1.0)

    # end-of-life fork by stick-breaking: telecom, then kept, the rest discarded
    a1, a2, a3 = FORK_ALPHA
    divert = beta.ppf(U[:, FORK_COLS[0]], a1, a2 + a3)
    keep = (1.0 - divert) * beta.ppf(U[:, FORK_COLS[1]], a2, a3)
    P["divert"] = divert
    P["keep"] = keep
    P["discard"] = 1.0 - divert - keep

    # Arrhenius slope derived from the sampled activation energy
    P["a_T2"] = P["E_A"] * 1000.0 / R_GAS
    return P


def lhs(n, seed=SEED):
    """Latin hypercube sample of n runs -> (U, P)."""
    U = qmc.LatinHypercube(d=N_DIM, seed=seed).random(n=n)
    return U, transform(U)


def column_names():
    """Name of each of the 32 hypercube columns, in column order."""
    names = [None] * N_DIM
    for name, col in PARAM_ORDER.items():
        names[col] = name
    names[FORK_COLS[0]] = "fork_divert"
    names[FORK_COLS[1]] = "fork_keep"
    return names
