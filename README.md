# Residential LFP battery waste in Pakistan

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
[![tests](https://github.com/ahmadjamil10/pakistan-lfp-battery-waste-sobol/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmadjamil10/pakistan-lfp-battery-waste-sobol/actions/workflows/tests.yml)
![Paper](https://img.shields.io/badge/Paper-under%20review%20(MDPI)-orange)

## What this is

In the past few years, Pakistani households have installed rooftop solar with
lithium iron phosphate (LFP) batteries in large numbers, to cope with power
cuts and high electricity prices. Those batteries will wear out. This project
estimates **how much battery waste Pakistan will face, and when it will
arrive**, and shows **which uncertainties matter most**.

The answer is not a single number, because many inputs are uncertain: how many
batteries were really imported, how hot they run, how long they last, and what
happens to them after retirement. The model runs 2,048 times with different
plausible values and reports the range of outcomes. A sensitivity analysis
then shows which inputs drive that range.

> **Paper:** Jamil A, Ashraf MA, Farooq F, Chaudhry MB, Khaliq R. *Estimating
> the Magnitude and Timing of Residential Battery Storage Waste in Pakistan — An
> Uncertainty and Global Sensitivity Analysis.* Presented at
> [FORGE-2026](https://giki.edu.pk/2026/07/30/ffc-forge-2026-conference/), the
> FFC International Conference on Future Operations for Research and Green
> Environment (GIK Institute, Topi, Pakistan, 13–14 October 2026). Under review
> in [*Environmental and Earth Sciences Proceedings*](https://www.mdpi.com/journal/eesp)
> (MDPI), which publishes the conference's papers. DOI to be added on
> publication.

## Key highlights

- **About 1.6 million tonnes of battery waste** will come from batteries
  imported 2018–2036, with a likely range of 0.9 to 2.4 million tonnes.
- **The waste peaks around 2041** (most likely between 2040 and 2044), at about
  125,000 tonnes a year.
- **How much waste depends almost entirely on the import numbers.** Pakistan's
  customs records and China's export records for the same trade differ by a
  factor of about 4.5. Where the true imports lie between them explains 85 % of
  the uncertainty in the amount of waste.
- **When the waste arrives depends on what happens at retirement**: how many
  batteries are discarded, kept at home, or given a second life at telecom
  towers, and how quickly a second-life market develops.
- **Second life delays the waste by only about a year**, because batteries
  retire faster than a second-life market can form.
- **Most of the waste is never collected**: 97 % under business-as-usual, 83 %
  under the announced policy, and 57 % even under an ambitious policy.

| Result | Low (P10) | Most likely (P50) | High (P90) |
|---|--:|--:|--:|
| Total waste, all years (thousand tonnes) | 904 | 1,646 | 2,412 |
| Peak year | 2040 | 2041 | 2044 |
| Waste in the peak year (thousand tonnes) | 66 | 125 | 207 |
| Collected, business-as-usual (thousand tonnes) | 24 | 49 | 91 |
| Collected, announced policy (thousand tonnes) | 148 | 287 | 457 |
| Collected, ambitious policy (thousand tonnes) | 376 | 716 | 1,078 |

*P10, P50 and P90 are explained in the glossary below.*

## How the model works

```mermaid
flowchart TB
    subgraph IN["What goes in: 32 uncertain inputs, combined in 2,048 different ways"]
        direction LR
        A1["How many batteries were imported<br/>between Pakistan's customs record (low)<br/>and China's export record (high)<br/>measured 2018–2025, forecast 2026–2036"]
        A2["Share of imports<br/>that goes to homes"]
        A3["How hot the batteries run<br/>city temperatures + heat inside<br/>the enclosure + climate warming"]
        A4["How hard they are used<br/>more homes off the grid means<br/>more and deeper daily cycles"]
        A5["What happens at retirement<br/>health at retirement, share sent<br/>each way, when a second-life<br/>market develops"]
    end

    subgraph MASS["HOW MUCH: tonnes per import year"]
        M1["Tonnes installed in homes<br/>= imports × share going to homes"]
    end

    subgraph PHYS["WHEN: years of service per import year"]
        P1["Battery ageing model<br/>capacity lost to time, heat,<br/>charge level and cycling"]
        P2["Years until retirement,<br/>and until final failure"]
    end

    subgraph FORK["At retirement, batteries go one of three ways"]
        F1["Discarded<br/>straight away"]
        F2["Kept at home<br/>until they fail"]
        F3["Second life at<br/>telecom towers<br/>until they fail"]
    end

    D["Each tonne is counted in the year it becomes waste<br/>(every tonne imported is counted exactly once)"]
    C["Collection for recycling, under three policies<br/>business-as-usual · announced · ambitious"]

    subgraph OUT["What comes out"]
        direction LR
        O1["Waste per year,<br/>with its likely range"]
        O2["Total waste, peak year,<br/>amount collected"]
        O3["Which inputs matter most<br/>(Sobol analysis)"]
        O4["The same runs without<br/>second life, to show<br/>what second life changes"]
    end

    A1 --> M1
    A2 --> M1
    A3 --> P1
    A4 --> P1
    P1 --> P2
    A5 --> FORK
    M1 --> FORK
    P2 --> FORK
    F1 --> D
    F2 --> D
    F3 --> D
    D --> C
    C --> OUT
```

Read it from top to bottom:

1. **Inputs.** Each of the 2,048 runs draws one value for every uncertain input.
2. **How much.** Imports times the share going to homes gives the tonnes of
   batteries installed in each year.
3. **When.** A battery-ageing model works out how fast those batteries lose
   capacity, from how hot they run and how hard they are used, and so how many
   years they last.
4. **At retirement** the batteries split three ways. Kept-at-home and
   second-life batteries keep ageing until they fail.
5. **Counting.** Each tonne is counted in the year it finally becomes waste.
6. **Collection.** Three policies show how much of that waste is collected for
   recycling.

The two middle boxes never share an input, so the "how much" side alone
decides the amount of waste and the "when" side alone decides its timing.
[`docs/METHODS.md`](docs/METHODS.md) explains the design choices and the
model's limitations.

## What goes in

All inputs are in one file, [`lfp_waste/inputs.py`](lfp_waste/inputs.py), or in
Section 2 of the notebook. **[`docs/INPUTS.md`](docs/INPUTS.md) lists every
input with its range, unit, meaning and source, and shows how to change it.**

There are two kinds:

**Fixed data**, the same in every run:

- yearly battery imports, 2018–2036 (measured to 2025, forecast after);
- monthly temperatures for seven Pakistani cities;
- the constants of a published battery-ageing model;
- the three collection policies.

**32 uncertain inputs**, which change from run to run, in seven groups:

| Group | Examples |
|---|---|
| How many batteries | where the true imports lie between the low and high record |
| How hot they get | extra heat inside the enclosure, climate warming |
| How hard they are used | how fast homes move off the grid |
| When they retire and fail | battery health at retirement and at final failure |
| Second life at telecom towers | temperature and cycling at the towers, when the market develops |
| Collection for recycling | where each run sits within each policy's range |
| Ageing physics | how strongly heat and deep discharge speed up ageing |

## What comes out

- Waste per year from 2018 to 2120, for each of the 2,048 runs, and its likely
  range;
- the same runs with second life switched off, to show what second life changes;
- how much is collected under each policy;
- which inputs cause most of the uncertainty (Sobol indices);
- the paper's Figures 2–6.

Tables are saved in the `results/` folder as `.parquet` files, which
`pandas.read_parquet` opens. The full list is at the end of this page.

## Two ways to run it

Install the packages once with `pip install -r requirements.txt`, then use
either route. Both run the same model and give identical numbers.

**Notebook:** open [`notebooks/lfp_waste_model.ipynb`](notebooks/lfp_waste_model.ipynb)
and run all cells. The whole model is written out cell by cell, with an
explanation before each step. It takes about a minute.

**Scripts:**

```bash
python scripts/run_model.py        # runs the model, saves tables to results/   (about 30 s)
python scripts/make_figures.py     # draws Figures 2-6 into results/figures/
pytest                             # runs the automatic checks (about 3 s)
```

## Glossary

**Batteries and how they age**

| Term | Meaning |
|---|---|
| **LFP** | Lithium iron phosphate, the battery type used in most home solar systems. |
| **State of health (SOH)** | Capacity left compared with new. 0.80 means 80 % of the original capacity. |
| **State of charge (SOC)** | How full the battery is. 0.75 means 75 % full. |
| **Depth of discharge (DoD)** | How much of the battery is used in one cycle. 0.8 means run down from full to 20 %. |
| **Cycle** | One full charge and discharge. |
| **Calendar ageing** | Capacity lost just from time passing. Faster when hot or kept full. |
| **Cycle ageing** | Capacity lost from use. Worse when cycles are deep. |
| **Activation energy** | A number in the ageing model that sets how much faster a battery ages when it is hotter. |
| **Battery management system (BMS)** | The battery's built-in controller. Above 45 °C it limits charging and discharging, which slows cycle ageing. |
| **Grid defection** | Homes relying mainly on solar and batteries instead of the grid. More defection means harder battery use. |

**What happens to batteries**

| Term | Meaning |
|---|---|
| **Import year (cohort)** | All batteries imported in the same year. The model follows each import year separately. |
| **Retirement** | When a battery is taken out of home use, usually at 70–80 % health. |
| **Discarded** | Thrown away at retirement. |
| **Kept at home** | Still used by the household at reduced capacity after retirement, until it fails. |
| **Second life** | Reused after retirement as backup power at telecom towers, until it fails. The paper also calls this *diversion*. |
| **End of life (EoL)** | When a battery is finally thrown away and becomes waste. |
| **Arisings** | Waste appearing in a given year. "Arisings to 2050" means all waste that has appeared by 2050. |
| **Collection rate** | The share of waste collected for recycling. |
| **Business-as-usual, announced, ambitious** | The three collection policies: informal collection only; producer responsibility from the mid-2030s; an EU-style system starting now. |

**Uncertainty and sensitivity**

| Term | Meaning |
|---|---|
| **Import envelope** | The range between the low import record (Pakistan's customs) and the high one (China's exports to Pakistan). Each run picks a position in it. |
| **Monte Carlo** | Running a model many times with different input values, to see the range of results. |
| **Latin hypercube** | A way of choosing those input values so that every part of every input's range is covered evenly. |
| **Distribution** | How likely each value in an input's range is. *Uniform*: all equally likely. *PERT* and *triangular*: values near a most likely value are more common. *Normal*: a bell curve. |
| **P10, P50, P90** | Sort the 2,048 results: P10 is the value 10 % of runs fall below, P90 the value 90 % fall below, and P50 the middle one. P10 to P90 is the likely range. |
| **Sensitivity analysis** | Finding out which inputs cause most of the uncertainty in a result. |
| **Sobol index** | A number from 0 to 1: an input's share of the uncertainty in a result. **S1** counts the input on its own. **ST** (total) adds its effect in combination with other inputs. A big gap between the two means the input matters mainly in combination. |
| **Saltelli design** | The special set of runs needed to calculate Sobol indices (139,264 runs here). |
| **Counterfactual** | The same runs repeated with one thing changed (here, second life switched off), so the difference shows the effect of that one thing. |
| **kt** | Thousand tonnes. |

## Which inputs matter

![Sobol indices](docs/figures/fig6_sobol_heatmap.png)

*Sobol indices for three results: waste that has appeared by 2050, the peak
year, and the amount collected under the announced policy. Darker means the
input matters more. Only the 10 inputs with an ST of at least 0.10 for one of
the results are shown. Note that the first result counts waste up to 2050,
as in the paper, not over all years like the headline table.*

- **How much waste**: almost entirely where the true imports lie in the import
  envelope (ST 0.85).
- **When it peaks**: the shares sent to second life and kept at home, and when
  the second-life market develops. These matter mostly in combination. The
  market year, for example, barely matters alone (S1 0.01) but matters a lot
  together with the shares (ST 0.32).
- **How much is collected**: the imports again (0.72), then the eventual
  collection rate (0.14).

## Figures

| | |
|---|---|
| ![Imports](docs/figures/fig2_import_envelope.png) | ![Second life](docs/figures/fig4_second_life.png) |
| **Figure 2.** Imports between the low and high record, and the part going to homes (150 of the 2,048 runs shown). | **Figure 4.** Waste per year with and without second life, for the same runs. |

![Cell temperature](docs/figures/fig3_cell_temperature.png)

**Figure 3.** (a) Battery temperature through the year, and how often it goes
above the 45 °C limit of the battery management system. (b) Climate warming to
2036 is small compared with the differences in enclosure heat between runs.

![Distributions](docs/figures/fig5_distributions.png)

**Figure 5.** Total waste and peak year across all runs, with and without
second life, and the amount collected under each policy.

The figure colours differ from the published paper; the data is identical.

## Checks

`pytest` runs 36 automatic checks, and GitHub runs them again after every
change (the **tests** badge at the top shows the latest result). They confirm
that no mass is lost or created, that the ageing shortcut matches a
month-by-month calculation, that the input data is read correctly, and that
the notebook and the scripts give the same answers.
[`tests/README.md`](tests/README.md) explains each one.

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
| `tests/` | The automatic checks |
| `data/` | The import data as CSV, and `SOURCES.md` with every data source |
| `docs/INPUTS.md` | Every input explained, and how to change it |
| `docs/METHODS.md` | Design choices and limitations |

**Tables saved in `results/`:**

| File | Contents |
|---|---|
| `summary.parquet` | The headline results (P10, P50, P90) |
| `arisings_by_run.parquet` | Waste per year for each of the 2,048 runs |
| `arisings_percentiles.parquet` | The likely range (P10–P90) of waste per year |
| `arisings_no_second_life.parquet` | The same runs with second life switched off |
| `run_metrics.parquet` | For each run: total, peak year and amounts collected |
| `draws.parquet` | The input values used in each run |
| `envelope.parquet` | Imports and the share going to homes, per year |
| `sobol_*.parquet` | Sobol indices for each of the three results |
| `config.json`, `manifest.json` | Seed, input ranges, corrections, limitations and headline results |

## How to cite

Until the DOI is available, please cite:

> Jamil A, Ashraf MA, Farooq F, Chaudhry MB, Khaliq R. Estimating the
> Magnitude and Timing of Residential Battery Storage Waste in Pakistan — An
> Uncertainty and Global Sensitivity Analysis. FORGE-2026, Topi, Pakistan,
> 13–14 October 2026. Under review, *Environmental and Earth Sciences
> Proceedings* (MDPI).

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
