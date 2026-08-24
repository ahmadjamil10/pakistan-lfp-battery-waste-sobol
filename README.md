# FORGE 2026 — Residential LFP End-of-Life Waste Wave, Pakistan

A proof-of-concept model of the end-of-life (EOL) waste wave from residential
lithium-iron-phosphate (LFP) home-battery imports in Pakistan. **Reuse-first
thesis; techno-economic analysis deferred.**

> **Source of truth:** [`FORGE2026_BUILD_SPEC.md`](FORGE2026_BUILD_SPEC.md) is the
> complete specification — every decision, coefficient, correction, and test
> rationale lives there. This README is the operational guide; the spec is the
> bible.

---

## What the model does (one paragraph)

Pakistani residential LFP imports are represented as an **envelope** (low =
Pakistan-reported customs, high = China GACC mirror) rather than a forecast. A
degradation model recalibrated from a Thai grid-storage study (Ketjoy et al.,
*Batteries* 2025) converts operating conditions into service lifetime. Each
import cohort's mass is shifted forward by that lifetime and split three ways —
**direct disposal / kept-in-place / telecom second life** — producing an annual
EOL waste curve. Uncertainty is propagated by Latin-Hypercube Monte Carlo over
**29 parameters**; **Sobol** indices identify the drivers. The output is the
input curve shifted right by the service lifetime and smeared by the fork —
nothing more; everything else is bookkeeping.

Two independent tracks never interact until deposition:

```
MASS TRACK (yearly)          PHYSICS TRACK (monthly -> scalar)
  p, q                          everything else
  -> total(y) x share(y)        -> D_annual
  -> M_y (tonnes)               -> L_res, L_keep, L_tel
              \                /
               FORK AND DEPOSIT  ->  waste curve by calendar year
```

The engine is **closed-form, not a simulation**: one year of damage is a
constant scalar `D`, and time-to-threshold inverts as `L = ln(SOH_start /
SOH_end) / D`. No stepping — this is what makes the ~32k Saltelli runs
affordable.

---

## Repository layout

| Path | What it is |
|---|---|
| `forge2026.py` | **The model.** Self-contained notebook in percent format (`# %%`). Consolidates spec cells 1–10; auto-cellifies in VS Code / PyCharm / jupytext, and is importable by pytest. Single source of truth for all numbers. |
| `forge2026.ipynb` | The executed Jupyter notebook — generated from `forge2026.py`, figures embedded. Open in Jupyter/Colab. |
| `test_forge2026.py` | pytest suite — 33 tests covering all 10 spec §7 checks plus transform / PPF / engine / kernel / structure guards. |
| `FORGE2026_BUILD_SPEC.md` | The specification (source of truth). |
| `requirements.txt` | Runtime + tooling dependencies. |
| `data/` | Source data: `image.png` (import-envelope spreadsheet) and `image (1).png` (reference output figure). The envelope values are transcribed into Cell 3 of `forge2026.py`. |
| `historical_data/` | The original 10 cell files (`cell1`–`cell10`), kept as provenance. Superseded by `forge2026.py`. |
| `out/` | Generated outputs (git-ignored — reproduce with `python forge2026.py`). |

---

## Quick start

Requires **Python 3.11+** (developed on 3.14).

```bash
# 1. Build the environment
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Run the tests (fast, ~2 s)
.venv/bin/pytest test_forge2026.py -q

# 3. Run the full model on the data (~13 s)
.venv/bin/python forge2026.py

# 4. (Optional) regenerate the executed notebook
.venv/bin/python -m ipykernel install --user --name forge2026
.venv/bin/jupytext --to notebook --set-kernel forge2026 --execute forge2026.py
```

`python forge2026.py` runs every cell top-to-bottom (the `RUN` gate is on when
run as a script or inside Jupyter) and writes `out/`. Importing the module (as
pytest does) leaves `RUN` off, so importing is cheap and side-effect-free.

### How the single file is both a notebook and a test target

`RUN = (__name__ == "__main__") or os.environ.get("FORGE_RUN") == "1"` gates the
heavy / plotting / file-writing blocks. In Jupyter or as a script `RUN` is
`True` (full pipeline, inline figures); under `import forge2026` it is `False`,
so only the definitions, constants, and pure functions load — which is what the
tests exercise.

---

## Outputs (`out/`)

| File | Contents |
|---|---|
| `05_envelope.*` | PCHIP-interpolated import + share bands, 2018–2036 |
| `07_montecarlo_raw.*` | 2048 × 103 waste matrix (LHS) |
| `07_draws.*` | The 2048 parameter draws |
| `08_results.*` | P10/P25/P50/P75/P90 waste curve |
| `08_summary.*` | Headline metrics (peak year, peak mass, cumulative) |
| `09_sobol.*`, `09_sobol_grouped.*` | Sobol S1/ST indices (per-parameter and grouped) |
| `10_manifest.json` | Reproducibility record: seed, bands, corrections, headline |
| `10_methods.txt` | Methods paragraph ready to paste into the paper |
| `fig/*.png` | Five diagnostic/results figures (150 dpi) |
| `forge2026_bundle.zip` | Everything above, zipped |

Tabular outputs are written as both Parquet and CSV.

---

## Headline results (seed 20260101, N = 2048)

Reported as a **P10–P90 band with no central estimate** — the method is an
envelope, not a forecast.

| Metric | P10 | P50 | P90 |
|---|--:|--:|--:|
| Peak year | 2040 | 2041 | 2054 |
| Peak annual waste (kt) | 13 | 32 | 71 |
| Cumulative to 2050 (kt) | 107 | 267 | 590 |
| Cumulative total (kt) | 163 | 389 | 808 |

**Sobol (cumulative mass to 2050):** driven by `collection` (ST 0.52) and `p`
(envelope position, ST 0.41) — the magnitude drivers — while `T_offset` (ST
0.06) is the top physics/timing driver. Timing and magnitude separate exactly as
the spec predicts; temperature drives *when* the wave lands, not *how much*.

---

## Corrections to the published source model (spec §4)

The published equations do not work as printed. Three corrections, all verified
numerically:

1. **Calendar aging is linear in time**, not quadratic (the printed `S(t)=a_t·t`
   makes it `a_t·t²`, driving SOH to 0 within year one).
2. **`T_ref = 298.15 K`** (25 °C), not the paper's stated 293 K.
3. **`a_d1` recalibrated** from `4.69e-4` to a sampled band around **`2.23e-5`**
   — the published value was fitted to shallow grid-firming duty (DOD ≈ 0.06) and
   is ~24× too large for residential deep cycling. The recalibration reproduces
   the source's own 10-year anchors to within 7 % (largest residual at 40 °C).

---

## What was fixed to make it run

The original code was 10 notebook cells saved as separate `.py` files sharing one
global namespace; it could not run standalone. Key fix: the documented
horizon-truncation fix (spec §6.1) had **not** been applied — `HORIZON_END` was
`2070`, but favourable draws routed through telecom second life do not become
waste until the 2080s–90s, tripping the mass-conservation assertion. Set to
**2120** (analysis still reports to 2050). The cells were then consolidated into
`forge2026.py` with numerics preserved bit-for-bit, plus a self-diagnosing mass
assertion, single-pass Sobol computation, and headless-safe I/O.

---

## Two caveats worth knowing (the spec governs; these are flagged, not changed)

1. **Central `L_res` ≈ 5.7 yr, not the spec §7 "8–10 yr".** The engine is
   faithful — at a flat **25 °C** reference it gives **9.6 yr** (matching §7). The
   shorter central value reflects the hot Pakistani thermal profile (~37 °C mean
   cell, 45 °C summers), which *is* the thesis. All draws stay inside the hard
   guard (4–20 yr).
2. **Known simplifications** (spec §8) — most importantly the exponential SOH
   model has **no knee**, so second-life durations are optimistic and the wave
   arrives later than reality. See the spec and `10_manifest.json`.

---

## Source

Ketjoy, N., et al. (2025). *Development of a Degradation Model for Lifespan
Prediction: A Case Study on Grid-Scale Battery Energy Storage Systems in
Thailand.* Batteries, 11(11), 429. https://doi.org/10.3390/batteries11110429 —
underlying framework: Xu, B. et al. (2018), *IEEE Trans. Smart Grid.*
