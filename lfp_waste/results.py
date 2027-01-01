"""Summaries of the Monte Carlo output: percentiles, headline metrics, timing."""

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .config import N_DIM, SEED, YEAR_AXIS
from .kernel import run_batch
from .sampling import transform


def percentile_curves(W):
    """P10, P25, P50, P75 and P90 of annual arisings across runs, by year."""
    p10, p25, p50, p75, p90 = np.percentile(W, [10, 25, 50, 75, 90], axis=0)
    return pd.DataFrame({"year": YEAR_AXIS, "p10": p10, "p25": p25,
                         "p50": p50, "p75": p75, "p90": p90})


def peak_year(W):
    """Year of the highest annual value, per run."""
    return YEAR_AXIS[np.argmax(W, axis=1)]


def year_reaching(W, share):
    """First year by which `share` of each run's total has arrived."""
    cum = np.cumsum(W, axis=1)
    return YEAR_AXIS[np.argmax(cum / cum[:, -1][:, None] >= share, axis=1)]


def headline_summary(W, W_collected):
    """The paper's headline metrics as P10 / P50 / P90 (tonnes; peak year in years)."""
    rows = [("peak year", peak_year(W)),
            ("peak annual arisings, kt", W.max(axis=1) / 1e3),
            ("arisings to 2040, kt", W[:, YEAR_AXIS <= 2040].sum(axis=1) / 1e3),
            ("arisings to 2050, kt", W[:, YEAR_AXIS <= 2050].sum(axis=1) / 1e3),
            ("arisings total, kt", W.sum(axis=1) / 1e3),
            ("collected total, kt", W_collected.sum(axis=1) / 1e3),
            ("uncollected total, kt", (W - W_collected).sum(axis=1) / 1e3)]
    return pd.DataFrame([dict(metric=label,
                              p10=float(np.percentile(v, 10)),
                              p50=float(np.percentile(v, 50)),
                              p90=float(np.percentile(v, 90)))
                         for label, v in rows])


def run_metrics(W, W_no_second_life, collected):
    """One row per run: the quantities the figures and diagnostics plot."""
    df = pd.DataFrame({
        "total_kt": W.sum(axis=1) / 1e3,
        "peak_year": peak_year(W),
        "peak_annual_kt": W.max(axis=1) / 1e3,
        "half_mass_year": year_reaching(W, 0.5),
        "no_second_life_total_kt": W_no_second_life.sum(axis=1) / 1e3,
        "no_second_life_peak_year": peak_year(W_no_second_life),
        "no_second_life_half_mass_year": year_reaching(W_no_second_life, 0.5),
    })
    for name, C in collected.items():
        df[f"collected_{name}_kt"] = C.sum(axis=1) / 1e3
        df[f"collected_{name}_peak_year"] = peak_year(C)
    return df


def convergence_study(ladder=(512, 1024, 2048, 4096), n_rep=5, seed=SEED):
    """Summed P10-P90 band width (kt) at increasing N, for Latin hypercube and
    plain random sampling, each repeated over n_rep seeds.

    Returns a DataFrame with columns method, n, rep, band_width_kt.
    """
    rows = []
    for method in ("lhs", "random"):
        for n in ladder:
            for rep in range(n_rep):
                sd = seed + 1000 * rep
                if method == "lhs":
                    U = qmc.LatinHypercube(d=N_DIM, seed=sd).random(n=n)
                else:
                    U = np.random.default_rng(sd).random((n, N_DIM))
                Wn = run_batch(transform(U), check_mass=False)
                q10, q90 = np.percentile(Wn, [10, 90], axis=0)
                rows.append(dict(method=method, n=n, rep=rep,
                                 band_width_kt=(q90 - q10).sum() / 1e3))
    return pd.DataFrame(rows)
