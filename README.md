# Residential LFP battery waste in Pakistan

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
![Checks](https://img.shields.io/badge/checks-36%20passing-brightgreen)
![Paper](https://img.shields.io/badge/Paper-under%20review%20(MDPI)-orange)

## What this is

In the past few years, Pakistani households have installed rooftop solar with
lithium iron phosphate (LFP) batteries in large numbers, to cope with power
cuts and high electricity prices. Those batteries
will wear out. This project estimates **how much battery waste Pakistan will
face, and when it will arrive**, and shows **which uncertainties matter most**.

The answer is not a single number, because many inputs are uncertain: how many
batteries were really imported, how hot they run, how long they last, and what
happens to them after retirement. The model runs 2,048 times with different
plausible values and reports the range of outcomes. A sensitivity analysis
then shows which inputs drive that range.

> **Paper:** Jamil A, Ashraf MA, Farooq F, Chaudhry MB, Khaliq R. *Estimating
> the Magnitude and Timing of Residential Battery Storage Waste in Pakistan — An
> Uncertainty and Global Sensitivity Analysis.* Presented at FORGE-2026 (Topi,
> Pakistan, October 2026); under review in *Environmental and Earth Sciences
> Proceedings* (MDPI). DOI to be added on publication.

## Key highlights

- **About 1.6 million tonnes of battery waste** from batteries imported
  2018–2036, with a likely range of 0.9 to 2.4 million tonnes.
- **The waste peaks around 2041**, most likely between 2040 and 2044, at about
  125,000 tonnes a year.
- **How much waste depends almost entirely on the import numbers.** Pakistan's
  customs records and China's export records differ about 4.5-fold, and that
  gap explains 85 % of the uncertainty in the total.
- **When the waste arrives depends on what happens at retirement**: whether
  batteries are thrown away, kept at home, or reused at telecom towers, and
  how fast a reuse market develops.
- **Reuse delays the wave by only about a year**, because batteries retire
  faster than a reuse market can form.
- **Most of the waste will not be collected.** Even under the most ambitious
  policy, about half escapes collection; under current practice, about 97 %
  does.

| Result | Low (P10) | Most likely (P50) | High (P90) |
|---|--:|--:|--:|
| Total waste (thousand tonnes) | 904 | 1,646 | 2,412 |
| Peak year | 2040 | 2041 | 2044 |
| Waste in the peak year (thousand tonnes) | 66 | 125 | 207 |
| Collected, current practice (thousand tonnes) | 24 | 49 | 91 |
| Collected, announced policy (thousand tonnes) | 148 | 287 | 457 |
| Collected, ambitious policy (thousand tonnes) | 376 | 716 | 1,078 |

*P10, P50 and P90 are explained in the glossary below.*

## What goes in

All inputs are in one file, [`lfp_waste/inputs.py`](lfp_waste/inputs.py), or
Section 2 of the notebook. **[`docs/INPUTS.md`](docs/INPUTS.md) lists every
input with its range, unit, meaning and source, and shows how to change it.**

In short, there are two kinds:

**Fixed data**, the same in every run:

- yearly battery imports, 2018–2036 (measured to 2025, forecast after);
- monthly temperatures for seven Pakistani cities;
- the constants of a published battery-ageing model;
- three collection policies (current practice, announced, ambitious).

**32 uncertain inputs**, which change from run to run, in seven groups:

| Group | Examples |
|---|---|
| How many batteries | where imports sit between the low and high record |
| How hot they get | extra heat inside the enclosure, climate warming |
| How hard they are used | how fast homes move off the grid and cycle daily |
| When they retire and fail | battery health at retirement and at final failure |
| Second life at telecom towers | temperature and cycling at the tower, when the reuse market develops |
| Recycling collection | where each run sits within each policy's range |
| Ageing physics | how strongly heat and deep discharge speed up ageing |

## What comes out

- Battery waste per year, 2018–2120, for each of the 2,048 runs, and the range
  across runs;
- the same with reuse switched off, to show what reuse changes;
- how much is collected under each policy;
- Sobol indices: how much each input contributes to the uncertainty;
- the paper's Figures 2–6.

All tables are saved in `results/` as `.parquet` files (readable with
`pandas.read_parquet`). The full list is at the end of this page.

## Two ways to run it

Install the packages once: `pip install -r requirements.txt`. Then use either
route; both run the same model and give identical numbers.

**Notebook:** open [`notebooks/lfp_waste_model.ipynb`](notebooks/lfp_waste_model.ipynb)
and run all cells. The whole model is written out cell by cell, with an
explanation before each step. It takes about a minute.

**Scripts:**

```bash
python scripts/run_model.py        # runs the model, saves tables to results/   (about 30 s)
python scripts/make_figures.py     # draws Figures 2-6 into results/figures/
pytest                             # runs the 36 checks (about 3 s)
```

## Glossary

| Term | Meaning |
|---|---|
| **LFP** | Lithium iron phosphate, the battery chemistry used in most home solar batteries. |
| **Cohort** | All batteries imported in the same year. The model follows each cohort separately. |
| **End of life (EoL)** | When a battery is finally discarded and becomes waste. |
| **State of health (SOH)** | Capacity left compared with new. 0.80 means 80 % of the original capacity. |
| **Retirement** | When a battery is taken out of home use, usually at 70–80 % health. |
| **Second life** | Reusing a retired home battery somewhere less demanding, here as backup power at telecom towers. |
| **Kept at home** | A retired battery the household keeps using at reduced capacity until it fails. |
| **Depth of discharge (DoD)** | How much of the battery is used in one cycle. 0.8 means charged full and run down to 20 %. |
| **Cycle** | One full charge and discharge. |
| **Calendar ageing / cycle ageing** | Capacity lost from time passing (worse when hot or kept full) and from use (worse when cycles are deep). |
| **Grid defection** | Homes relying mainly on solar and battery instead of the grid. More defection means harder battery use. |
| **Import envelope** | The range between the low import record (Pakistan's customs) and the high one (China's exports to Pakistan). |
| **Monte Carlo** | Running a model many times with different input values drawn from their ranges, to see the range of results. |
| **Latin hypercube** | A way of drawing those input values so that every part of every input's range is covered evenly. |
| **Distribution** | How likely each value in an input's range is. *Uniform*: all equally likely. *PERT*, *triangular*: values near a most likely value are more common. *Normal*: a bell curve. |
| **P10, P50, P90** | 10 % of runs fall below P10 and 90 % below P90. P50 is the middle (median) run. P10–P90 is the likely range. |
| **Sensitivity analysis** | Finding out which inputs cause most of the uncertainty in a result. |
| **Sobol index** | A number from 0 to 1 giving an input's share of the uncertainty in a result. **S1** counts the input on its own. **ST** (total) adds its effect through interactions with other inputs. |
| **Saltelli design** | The special sample needed to calculate Sobol indices (139,264 runs here). |
| **Collection rate** | The share of waste that is collected for recycling. |
| **kt** | Thousand tonnes. |

## How the model works

```mermaid
flowchart LR
    A["Imports per year<br/>(between the low and high record)"] --> M["Tonnes installed in homes<br/>each year"]
    B["Heat and daily use"] --> L["Battery ageing<br/>how many years each cohort lasts"]
    M --> F{"At retirement"}
    L --> F
    F --> F1["Thrown away"]
    F --> F2["Kept at home<br/>until it fails"]
    F --> F3["Reused at telecom towers<br/>until it fails"]
    F1 --> W["Waste per year"]
    F2 --> W
    F3 --> W
    W --> C["Collected under<br/>three policies"]
```

1. Each year's imports give the tonnes of batteries installed in homes.
2. A battery-ageing model works out how long those batteries last, from how
   hot they run and how hard they are used.
3. At retirement, each cohort splits three ways: thrown away, kept at home, or
   reused at telecom towers. The last two age further before they fail.
4. Each tonne is counted in the year it becomes waste. The model checks that
   every tonne imported comes out exactly once.
5. Collection policies are applied to the waste to show how much is recovered.

The import side decides *how much* waste there is; the ageing side decides
*when*. [`docs/METHODS.md`](docs/METHODS.md) explains the design choices, the
corrections made to the published ageing model, and the model's limitations.

## Which inputs matter

![Sobol indices](docs/figures/fig6_sobol_heatmap.png)

*Sobol indices for three results: total waste to 2050, peak year, and the
collected amount under the announced policy. Darker means the input matters
more. Only the 10 inputs that matter (ST ≥ 0.10 for at least one result) are
shown.*

- **Total waste** is driven by where imports sit in the envelope (ST 0.85).
- **Peak year** is driven by the end-of-life split and the reuse market, and
  mostly through their combined effect: an input like "year the reuse market is
  half developed" matters little alone (S1 0.01) but a lot together with the
  split (ST 0.32).
- **Collected amount** is driven by the imports (0.72) and the eventual
  collection rate (0.14).

## Figures

| | |
|---|---|
| ![Imports](docs/figures/fig2_import_envelope.png) | ![Second life](docs/figures/fig4_second_life.png) |
| **Figure 2.** Imports between the low and high record, and the share going to homes (150 of 2,048 runs shown). | **Figure 4.** Battery waste per year with and without telecom reuse, for the same runs. |

![Cell temperature](docs/figures/fig3_cell_temperature.png)

**Figure 3.** (a) Battery temperature through the year, and how often it
exceeds the 45 °C limit of the battery's management system. (b) Climate
warming to 2036 is small compared with the differences in enclosure heat.

![Distributions](docs/figures/fig5_distributions.png)

**Figure 5.** Total waste and peak year across all runs, with and without
reuse, and the amount collected under each policy.

The figure colours differ from the published paper; the data is identical.

## Checks

`pytest` runs 36 automatic checks. They confirm that no mass is lost or
created, that the ageing shortcut matches a month-by-month calculation, that
the input data is read correctly, and that the notebook and the scripts give
the same answers. [`tests/README.md`](tests/README.md) explains each one.

## Files

| Path | Contents |
|---|---|
| `notebooks/lfp_waste_model.ipynb` | The whole model in one notebook |
| `lfp_waste/` | The same model as Python files, used by the scripts |
| `lfp_waste/inputs.py` | **All inputs** |
| `scripts/run_model.py` | Runs the model and saves the tables |
| `scripts/make_figures.py` | Draws Figures 2–6 |
| `scripts/decompose_envelope.py` | Splits the import uncertainty into its sources |
| `scripts/diagnostics/` | Optional extra figures: convergence, input checks, envelope fit, timing vs amount |
| `tests/` | The 36 checks |
| `data/` | The import data as CSV, and `SOURCES.md` with every data source |
| `docs/INPUTS.md` | Every input explained, and how to change it |
| `docs/METHODS.md` | Design choices and limitations |

**Tables saved in `results/`:**

| File | Contents |
|---|---|
| `summary.parquet` | The headline results (P10, P50, P90) |
| `arisings_by_run.parquet` | Waste per year for each of the 2,048 runs |
| `arisings_percentiles.parquet` | The P10–P90 range of waste per year |
| `arisings_no_second_life.parquet` | The same runs with reuse switched off |
| `run_metrics.parquet` | For each run: total, peak year and collected amounts |
| `draws.parquet` | The input values used in each run |
| `envelope.parquet` | Imports and residential share per year |
| `sobol_*.parquet` | Sobol indices for each of the three results |
| `config.json`, `manifest.json` | Seed, input ranges, corrections, limitations and headline results |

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
