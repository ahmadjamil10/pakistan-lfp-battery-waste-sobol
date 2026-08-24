"""
FORGE 2026 — Cell 10: export

Writes CSVs, a run manifest, and a methods block ready to paste into the
paper. The manifest is the reproducibility record: seed, dimension count,
every band, and every correction applied to the source model.
"""

import json
import shutil
import numpy as np
import pandas as pd
from datetime import datetime, timezone


CSV_DIR = OUT_DIR / "csv"
CSV_DIR.mkdir(exist_ok=True)

for pq in sorted(OUT_DIR.glob("*.parquet")):
    df = pd.read_parquet(pq)
    df.to_csv(CSV_DIR / f"{pq.stem}.csv", index=False)
    print(f"  {pq.stem:24} {df.shape[0]:>7,} x {df.shape[1]:<4} -> csv")


manifest = {
    "project": "FORGE 2026 — residential LFP end-of-life waste wave, Pakistan",
    "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "seed": SEED,
    "n_runs_lhs": int(N_RUNS),
    "n_runs_sobol": int(X.shape[0]),
    "n_dim": N_DIM,
    "horizon": [HORIZON_START, HORIZON_END],
    "cohorts": [int(COHORT_YEARS[0]), int(COHORT_YEARS[-1])],
    "sampler_band": "scipy.stats.qmc.LatinHypercube",
    "sampler_sobol": "SALib Saltelli, calc_second_order=False",
    "bands": {k: list(v) for k, v in BANDS.items()},
    "defect_map": DEFECT_MAP,
    "coefficients": {**COEFF, "T_ref": T_REF, "SOC_ref": SOC_REF,
                     "a_d1_calibrated": float(A_D1_CAL),
                     "a_d1_published": 4.69e-4},
    "corrections": CORRECTIONS,
    "hardcoded_unsourced": {
        "N_TEL": N_TEL,
        "defect_map_constants": "n_base/n_slope/dod_base/dod_slope/soc_base/soc_slope",
        "CAL_DOD": CAL_DOD,
        "share_band": "boundaries bracket the 2024/2025 anchors",
    },
    "known_simplifications": [
        "Exponential SOH model has no knee; real cells fall off a cliff near "
        "70-80%. Second-life durations are optimistic and the wave arrives "
        "later than reality.",
        "Second life is path-independent — the telecom leg only knows the SOH "
        "it starts from, so two cells that reached 0.80 by different routes "
        "get identical remaining life.",
        "Stationary climate: the monthly profile is identical every year from "
        "2018 to 2070. This is what buys the closed-form engine.",
        "Defection mapping constants are reasoned from sizing logic and BMS "
        "convention, not from survey data.",
        "a_d1 extrapolates an empirical fit from DOD ~0.06 to 0.6-0.8; the "
        "sampled band partly but not fully covers this.",
        "National scale, no spatial resolution. Averaging cities before "
        "applying S(T) slightly understates damage, since S(T) is convex.",
        "12 independent monthly w draws partially cancel in the annual sum, "
        "so the output band is somewhat narrower than a coupled draw gives.",
        "Diurnal variation is not resolved; cell temperature is monthly mean "
        "ambient plus a sampled thermal rise.",
        "Single-source degradation model, itself validated against another "
        "model's predictions rather than measured capacity fade.",
        "Telecom cycling rate N_TEL is hardcoded, not sampled.",
    ],
    "headline": {
        r["metric"]: {"p10": round(r["p10"], 1), "p50": round(r["p50"], 1),
                      "p90": round(r["p90"], 1)}
        for _, r in summary.iterrows()},
    "sobol_top5_ST": grp.head(5)[["param", "ST"]].to_dict("records"),
}

with open(OUT_DIR / "10_manifest.json", "w") as fh:
    json.dump(manifest, fh, indent=2, default=float)


METHODS = f"""
METHODS BLOCK — paste into the paper

Import volumes were represented as an envelope rather than a forecast.
The lower boundary is Pakistan-reported customs data (an undercount
floor) and the upper boundary is China GACC mirror data; published
scenarios extend both to 2036. Shape-preserving PCHIP interpolation was
used rather than cubic splines, which ring across the 8.5x single-year
jump between 2025 and 2026. A single position parameter p in [0,1],
drawn once per run, selects a coherent path through the envelope; q does
the same for residential share.

Degradation follows Ketjoy et al. (Batteries 2025, 11(11), 429),
recalibrated. The published coefficients were re-derived from that
study's reported 10-year capacity retention at 25, 40 and 60 degC. Two
corrections were required: the calendar-aging expression as printed is
quadratic in time and was reduced to the linear form of the underlying
Xu et al. model; and the DOD coefficient — fitted to shallow
grid-firming duty, reproducing the source anchors at DOD ~ 0.06 — was
re-scaled for residential deep cycling, from 4.69e-4 to
{A_D1_CAL:.2e}, and sampled over a range rather than fixed. The
recalibrated model reproduces the source anchors to within 7%, with the
largest residual at 40 degC.

Cell temperature is monthly mean ambient plus a sampled thermal rise
covering enclosure heating and self-heating. Ambient boundaries are the
per-month maximum and minimum across seven cities with material rooftop
adoption; Quetta was excluded as unrepresentative of the installed base.
Because S(T) is convex, monthly resolution is retained throughout — an
annual mean systematically understates aging.

Cycling is driven by grid defection rather than load-shedding: with PV
present the pack cycles daily whether or not the grid fails. A logistic
defection trajectory between 2018 and 2036 sets cycling rate, depth of
discharge and mean state of charge per cohort year, so early cohorts age
under backup duty and later ones under defection duty.

Uncertainty was propagated by Latin Hypercube sampling over
{N_DIM} parameters at N = {N_RUNS}; convergence was verified against
N = 4096 and against plain random sampling at matched N. Variance was
decomposed by Sobol indices on a Saltelli design of {X.shape[0]:,} runs.
Results are reported as a P10-P90 band without a central estimate.
"""

(OUT_DIR / "10_methods.txt").write_text(METHODS.strip())

shutil.make_archive(str(OUT_DIR / "forge2026_bundle"), "zip",
                    root_dir=OUT_DIR, base_dir=".")

print(f"\n  manifest  -> {OUT_DIR / '10_manifest.json'}")
print(f"  methods   -> {OUT_DIR / '10_methods.txt'}")
print(f"  figures   -> {FIG_DIR}")
print(f"  bundle    -> {OUT_DIR / 'forge2026_bundle.zip'}")
print("\nCell 10 OK — run complete")
