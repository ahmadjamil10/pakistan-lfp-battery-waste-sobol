# Residential LFP battery waste in Pakistan

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Model checks](https://img.shields.io/badge/model%20checks-33%20passing-brightgreen)
![Paper](https://img.shields.io/badge/paper-under%20review%20(MDPI)-orange)

How much waste will Pakistan's home batteries produce, and when will it
arrive? This repository holds the model behind the paper: a cohort model of
residential lithium iron phosphate (LFP) batteries, with uncertainty from a
Monte Carlo analysis over 32 inputs and a Sobol sensitivity analysis that
shows which inputs drive each result.

> **Paper:** Jamil A, Ashraf MA, Farooq F, Chaudhry MB, Khaliq R. *Estimating
> the Magnitude and Timing of Residential Battery Storage Waste in Pakistan —
> An Uncertainty and Global Sensitivity Analysis.* Presented at FORGE-2026
> (Topi, Pakistan, October 2026); under review in *Environmental and Earth
> Sciences Proceedings* (MDPI). DOI to be added on publication.

## Key findings

| Result (2018–2036 import cohorts) | P10 | P50 | P90 |
|---|--:|--:|--:|
| Total end-of-life mass (kt) | 904 | 1,646 | 2,412 |
| Peak year | 2040 | 2041 | 2044 |
| Peak annual mass (kt per year) | 66 | 125 | 207 |
| Collected, business-as-usual (kt) | 24 | 49 | 91 |
| Collected, announced policy (kt) | 148 | 287 | 457 |
| Collected, ambitious policy (kt) | 376 | 716 | 1,078 |

- **How much depends on which import record you believe.** Pakistan's customs
  data and China's export data differ about 4.5-fold, and that alone explains
  85 % of the variance in total waste.
- **When depends on what happens at retirement:** how packs split between
  disposal, continued home use and telecom second life, and how fast a
  second-life market forms.
- **The two questions are independent.** No input drives both; the
  correlation between peak year and total mass is −0.01.
- **Second life delays the wave by only about a year**, because the fleet
  retires faster than a reuse market can form.
- Depending on the collection policy, a median of 56–97 % of the waste is
  never collected.

## Quick start

Needs Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest                                 # 33 model checks, about 2 s
python scripts/run_model.py            # full analysis, about 30 s  -> results/
python scripts/make_figures.py         # paper Figures 2-6           -> results/figures/
```

Or open [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb), which runs
the model step by step and draws the paper's figures.

## How the model works

```mermaid
flowchart LR
    A["Import envelope<br/>customs (low) to China export data (high)<br/>measured 2018–2025, forecast 2026–2036"] --> M["Mass per cohort<br/>imports × residential share"]
    B["Operating conditions<br/>cell temperature, cycling, charge level"] --> L["Battery ageing<br/>service life in closed form"]
    M --> F{"At retirement"}
    L --> F
    F --> F1["Disposed of"]
    F --> F2["Kept at home"]
    F --> F3["Telecom second life"]
    F1 --> W["End-of-life mass per year<br/>to 2120, mass conserved"]
    F2 --> W
    F3 --> W
    W --> C["Collection<br/>three policy scenarios"]
```

Each year's imports form a cohort. A battery-ageing model turns operating
conditions into a service life, and the cohort's mass is moved forward by
that life and split three ways at retirement. The mass side and the ageing side
share no inputs, so the ageing side can only change *when* waste appears,
never *how much*. Because a year of ageing is the same every year, service
life has a closed form, which is why the full analysis (over 140,000 model runs)
takes about 30 seconds.

[`docs/METHODS.md`](docs/METHODS.md) explains every design choice, the three
corrections made to the published ageing model, and the model's known
simplifications.

## Sensitivity analysis

The 32 inputs are sampled with a Latin hypercube (2,048 runs) for the
uncertainty band. Sobol indices come from a separate Saltelli design in
[SALib](https://github.com/SALib/SALib) 1.5.2: base sample 4,096 × (32 + 2) =
139,264 runs. **S1** is an input's effect on its own; **ST** adds its
interactions with other inputs.

![Sobol indices](docs/figures/fig6_sobol_heatmap.png)

*Inputs with ST ≥ 0.10 on at least one output (10 of 32).*

- The envelope position drives magnitude (ST 0.85) and collected mass (0.72).
- Timing is driven by the end-of-life split and the second-life market, and
  mostly through interactions: for peak year the S1 values sum to 0.64 but the
  ST values to 2.86.
- Within the envelope, almost all the uncertainty comes from the choice of
  forecast scenario, some from pack mass per kWh, and almost none from the
  measured import record (`scripts/decompose_envelope.py`).
- 2,048 runs is enough: doubling to 4,096 changes the band width by 0.2 %,
  less than the 1.1 % scatter between random seeds
  (`scripts/diagnostics/convergence.py`).

## Figures

| | |
|---|---|
| ![Imports](docs/figures/fig2_import_envelope.png) | ![Second life](docs/figures/fig4_second_life.png) |
| **Figure 2.** Import envelope and residential imports (150 of 2,048 runs). | **Figure 4.** End-of-life mass with and without telecom second life, same runs. |

![Cell temperature](docs/figures/fig3_cell_temperature.png)

**Figure 3.** (a) Monthly cell temperature and the share of runs above the
45 °C battery-management limit. (b) The warming trend to 2036 is small next to
the spread caused by enclosure heating.

![Distributions](docs/figures/fig5_distributions.png)

**Figure 5.** Total mass and peak year as distributions, for all end-of-life
mass and for the mass collected under each policy.

The colours differ from the published paper; the data is identical.

## Model checks

`tests/` holds 33 automated checks (run with `pytest`). They confirm that
mass is conserved to 1e-9, that the closed-form service life matches a
month-by-month simulation, that the input data is read correctly, and that
every uncertain input is sampled exactly once.
[`tests/README.md`](tests/README.md) lists what each check protects.

## Repository layout

| Path | Contents |
|---|---|
| `lfp_waste/` | The model, as a Python package (one module per part; see `docs/METHODS.md`) |
| `scripts/run_model.py` | Runs the full analysis and saves every table to `results/` |
| `scripts/make_figures.py` | Draws the paper's Figures 2–6 from `results/` |
| `scripts/decompose_envelope.py` | Splits the import-envelope uncertainty into its sources |
| `scripts/diagnostics/` | Optional extra figures: convergence, input checks, envelope fit, timing vs magnitude |
| `notebooks/walkthrough.ipynb` | Step-by-step run of the model with the paper's figures |
| `tests/` | The 33 model checks |
| `data/` | The import envelope as CSV, and `SOURCES.md` listing every data source |
| `docs/` | `METHODS.md` and the figures shown in this README |

### What `run_model.py` saves

| File in `results/` | Contents |
|---|---|
| `summary.parquet` | The headline results (P10, P50, P90) |
| `arisings_by_run.parquet` | End-of-life mass per year for each of the 2,048 runs |
| `arisings_percentiles.parquet` | P10–P90 curve by year |
| `arisings_no_second_life.parquet` | The same runs with second life switched off |
| `run_metrics.parquet` | Per-run totals, peak years and collected mass |
| `draws.parquet` | The sampled input values |
| `envelope.parquet` | The interpolated import and residential-share bands |
| `sobol_*.parquet` | S1 and ST for each of the three outputs |
| `config.json`, `manifest.json` | Seed, input ranges, corrections, simplifications and headline results |

## How to cite

Until the DOI is available, please cite:

> Jamil A, Ashraf MA, Farooq F, Chaudhry MB, Khaliq R. Estimating the
> Magnitude and Timing of Residential Battery Storage Waste in Pakistan — An
> Uncertainty and Global Sensitivity Analysis. FORGE-2026, Topi, Pakistan,
> 2026. Under review, *Environmental and Earth Sciences Proceedings* (MDPI).

GitHub's **Cite this repository** button gives the same reference in APA and
BibTeX.

## Authors

- **Ahmad Jamil**, University of Stavanger, Norway · [ORCID 0000-0002-2419-9451](https://orcid.org/0000-0002-2419-9451)
- **Muhammad Ahsan Ashraf** (corresponding author), independent researcher, Islamabad, Pakistan
- **Faisal Farooq**, Ulm University, Germany
- **Mohammad Bilal Chaudhry**, VentureDive (Pvt) Ltd, Karachi, Pakistan
- **Raheeb Khaliq**, Kiwai Beauty (Pvt) Ltd, Rawalpindi, Pakistan

Code development was assisted by Claude (Anthropic), as declared in the paper.

## Licence

[MIT](LICENSE). The battery-ageing model follows Ketjoy et al., *Batteries*
2025, 11(11), 429 ([doi:10.3390/batteries11110429](https://doi.org/10.3390/batteries11110429)),
after Xu et al., *IEEE Trans. Smart Grid* 2018
([doi:10.1109/TSG.2016.2578950](https://doi.org/10.1109/TSG.2016.2578950)).
