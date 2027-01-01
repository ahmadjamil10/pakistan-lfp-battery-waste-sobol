"""The full analysis: Monte Carlo, counterfactual and Sobol, written to disk.

    python scripts/run_model.py            # writes results/

Only tables and a manifest are written; figures are drawn separately from
these files (scripts/make_figures.py, notebooks/lfp_waste_model.ipynb).
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .config import (COHORT_YEARS, HORIZON_END, HORIZON_START, N_DIM, N_RUNS,
                     N_SOBOL, SEED, YEAR_AXIS)
from .degradation import A_D1_CAL, A_D1_PUBLISHED, CAL_DOD
from .envelope import envelope_table
from .inputs import (BANDS, COEFF, COLL_SCENARIOS, CORRECTIONS, DEFECT_MAP,
                     SOBOL_SCENARIO, SOC_REF, T_REF)
from .kernel import collected_total, run_batch
from .results import headline_summary, percentile_curves, run_metrics
from .sampling import lhs
from .sensitivity import sobol_indices

KNOWN_SIMPLIFICATIONS = [
    "State of health decays exponentially with no knee; real cells fall off "
    "sharply near 70-80 %, so second-life durations are optimistic.",
    "Second life is path-independent: a pack entering telecom service carries "
    "only its state of health forward.",
    "The monthly climate profile is the same every year; this is what allows "
    "the closed-form lifetime.",
    "Grid-defection duty constants are reasoned from system sizing and "
    "battery-management practice, not measured.",
    "a_d1 extrapolates an empirical fit from shallow to deep cycling; the "
    "sampled band partly covers this.",
    "National scale with no climate zones; averaging cities slightly "
    "understates damage because temperature stress is convex.",
    "Daily temperature cycles are not resolved: cell temperature is monthly "
    "mean ambient plus a sampled thermal rise.",
    "One degradation model, itself validated against another model rather "
    "than measured capacity fade.",
    "Imports end in 2036 because the forecasts do; the decline of the waste "
    "wave after about 2060 reflects that horizon, not the market.",
]


def _save(df, out, name):
    df.to_parquet(out / f"{name}.parquet")


def run(out_dir="results", verbose=True):
    """Run the full analysis and write tables and a manifest to `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)

    # inputs
    (out / "config.json").write_text(json.dumps(
        {"seed": SEED, "n_runs": N_RUNS, "n_dim": N_DIM,
         "bands": {k: list(v) for k, v in BANDS.items()},
         "corrections": CORRECTIONS, "defect_map": DEFECT_MAP}, indent=2))
    _save(envelope_table(), out, "envelope")

    # Monte Carlo
    say(f"Monte Carlo: {N_RUNS:,} Latin hypercube runs ...")
    _, P = lhs(N_RUNS)
    W, WS = run_batch(P, by_stream=True)
    collected = {k: collected_total(WS, P, k) for k in COLL_SCENARIOS}

    _save(pd.DataFrame(W, columns=YEAR_AXIS.astype(str)), out, "arisings_by_run")
    _save(pd.DataFrame({k: v for k, v in P.items() if v.ndim == 1}), out, "draws")
    _save(percentile_curves(W), out, "arisings_percentiles")
    summary = headline_summary(W, collected[SOBOL_SCENARIO])
    _save(summary, out, "summary")

    # counterfactual: the same runs with second life switched off
    W_cf = run_batch({**P, "divert": np.zeros_like(P["divert"])})
    rel = abs(W.sum() - W_cf.sum()) / W.sum()
    assert rel < 1e-9, f"counterfactual changed total mass by {rel:.2e}"
    _save(pd.DataFrame(W_cf, columns=YEAR_AXIS.astype(str)), out,
          "arisings_no_second_life")
    _save(run_metrics(W, W_cf, collected), out, "run_metrics")

    # Sobol
    say(f"Sobol: Saltelli design, N = {N_SOBOL:,} x (32 + 2) runs ...")
    sobol, n_sobol_runs = sobol_indices()
    for name, df in sobol.items():
        _save(df, out, f"sobol_{name}")

    manifest = {
        "model": "lfp_waste " + __version__,
        "description": "End-of-life waste from residential LFP batteries, Pakistan",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "n_runs_lhs": int(N_RUNS),
        "n_runs_sobol": int(n_sobol_runs),
        "n_dim": N_DIM,
        "horizon": [HORIZON_START, HORIZON_END],
        "cohorts": [int(COHORT_YEARS[0]), int(COHORT_YEARS[-1])],
        "sampler_uncertainty": "scipy.stats.qmc.LatinHypercube",
        "sampler_sensitivity": "SALib Saltelli, calc_second_order=False",
        "bands": {k: list(v) for k, v in BANDS.items()},
        "defect_map": DEFECT_MAP,
        "coefficients": {**COEFF, "T_ref": T_REF, "SOC_ref": SOC_REF,
                         "a_d1_calibrated": float(A_D1_CAL),
                         "a_d1_published": A_D1_PUBLISHED},
        "corrections": CORRECTIONS,
        "unsourced_constants": {
            "defect_map": "n_base, n_slope, dod_base, dod_slope, soc_base, soc_slope",
            "calibration_depth_of_discharge": CAL_DOD,
            "share_band": "boundaries bracket the reported 2024 and 2025 shares",
        },
        "known_simplifications": KNOWN_SIMPLIFICATIONS,
        "headline": {r["metric"]: {"p10": round(r["p10"], 1),
                                   "p50": round(r["p50"], 1),
                                   "p90": round(r["p90"], 1)}
                     for _, r in summary.iterrows()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=float))

    if verbose:
        s = summary.set_index("metric")
        say(f"\n{'':28}{'P10':>9}{'P50':>9}{'P90':>9}")
        for m, r in s.iterrows():
            fmt = "{:9.0f}" if m == "peak year" else "{:9,.0f}"
            say(f"{m:28}" + "".join(fmt.format(v) for v in (r.p10, r.p50, r.p90)))
        say(f"\nResults written to {out.resolve()}")
    return dict(P=P, W=W, WS=WS, collected=collected, W_cf=W_cf,
                summary=summary, sobol=sobol)
