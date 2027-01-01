# Model inputs

Every number the model uses, what it means, and how to change it. Terms are
explained in the [glossary](../README.md#glossary).

All inputs live in one file, [`lfp_waste/inputs.py`](../lfp_waste/inputs.py).
The notebook has the same inputs in its Section 2. No other file hard-codes a
value.

## How to change an input

**If you use the scripts:**

1. Open `lfp_waste/inputs.py` and edit the value.
2. Run `python scripts/run_model.py` and then `python scripts/make_figures.py`.

**If you use the notebook:**

1. Edit the value in Section 2 of `notebooks/lfp_waste_model.ipynb`.
2. Run all cells.

The two copies are separate, so a change in one does not reach the other.
`pytest` will flag the difference (the notebook checks fail) until both match.
That is intended: it stops the notebook and the scripts from quietly giving
different answers. If you only ever use one route, you can ignore those three
checks.

**Example: make the enclosure run hotter.** In `BANDS`, change

```python
"T_offset":     (2.0,   22.0,    "pert",     12.0),
```

to, say, `(5.0, 25.0, "pert", 15.0)`: lowest 5 °C, highest 25 °C, most likely
15 °C above the outdoor temperature.

## Fixed inputs (the same in every run)

| Input | Name in code | Value | Source |
|---|---|---|---|
| Imports, measured 2018–2025 | `HIST_LOW_T`, `HIST_HIGH_T` | tonnes per year, low and high record | Pakistan customs (UN Comtrade); China export data (GACC) |
| Imports, forecast 2026–2036 | `FCST_GWH_LOW`, `FCST_GWH_HIGH` | GWh per year, low and high scenario | Shah (2026), Table 7 |
| Pack weight per kWh | `CONV_LO`, `CONV_HI` | 8.0 and 11.5 kg/kWh | Product datasheets (BYD, Huawei, via IEEFA) |
| Residential share band | `SHARE_LOW_PTS`, `SHARE_HIGH_PTS` | 0.40–0.60 over 2018–2036 | Renewables First (2024 and 2025 shares) |
| Monthly temperature band | `MONTHLY_T_LOW`, `MONTHLY_T_HIGH` | coolest and warmest of seven cities, °C | World Bank Climate Change Knowledge Portal |
| Battery management system limit | `BMS_T` | 45 °C | Manufacturer practice |
| Ageing-model constants | `COEFF`, `T_REF`, `SOC_REF` | see the file | Ketjoy et al. (2025), after Xu et al. (2018), with corrections |
| How hard batteries are used, by share of homes off-grid | `DEFECT_MAP` | cycles per day, depth of discharge, charge level | Estimated from system sizing (not measured) |
| End-of-life split | `FORK_ALPHA` | (1.5, 3.0, 5.5): on average 15 % second life, 30 % kept at home, 55 % discarded | Assumption |
| How much the share going to homes rises with import volume | `Q_BETA` | 0.33 | Set so that the two move together moderately (correlation about 0.4) |
| Collection policies | `COLL_SCENARIOS` | eventual rate and ramp-up year for each of three policies | Comparable e-waste systems |

The import numbers are also in [`data/import_envelope.csv`](../data/import_envelope.csv),
and every source is listed in [`data/SOURCES.md`](../data/SOURCES.md). If you
change the imports in `inputs.py`, update the CSV too (a check compares them).

## Run settings

In [`lfp_waste/config.py`](../lfp_waste/config.py) (notebook Section 1):

| Setting | Name in code | Value |
|---|---|---|
| Random seed | `SEED` | 20260101 |
| Monte Carlo runs | `N_RUNS` | 2,048 |
| Sobol base sample | `N_SOBOL` | 4,096 (gives 139,264 runs) |
| Years covered | `HORIZON_START`, `HORIZON_END` | 2018–2120 |
| Import years | `COHORT_YEARS` | 2018–2036 |

## The 32 uncertain inputs (vary from run to run)

Each run draws one value for each input. The columns mean:

- **Range**: the lowest and highest value allowed.
- **Most likely**: the peak of the distribution (blank for uniform).
- **Distribution**: *uniform* means every value in the range is equally likely;
  *PERT* and *triangular* make values near the most likely one more common;
  *normal* is a bell curve, cut off at the range.

The first 30 inputs are in the tables below. The last two set the
**end-of-life split**, the shares of retired batteries that are discarded,
kept at home, or sent to second life:

| Input | Name in code | How it is drawn | What it means |
|---|---|---|---|
| Share of retired batteries sent to second life | `fork_divert` | From `FORK_ALPHA` = (1.5, 3.0, 5.5) | On average 15 % of retired batteries go to second life, 30 % are kept at home and 55 % are discarded. Each run draws its own split around those averages, and the three shares always add up to 100 %. |
| Share of retired batteries kept at home | `fork_keep` | From `FORK_ALPHA` | (drawn together with the row above) |

To change the average split, change `FORK_ALPHA`: each number is in proportion
to one share (second life, kept at home, discarded). Larger numbers overall
make the split vary less between runs.

### How many batteries

| Input | Name in code | Range | Most likely | Distribution | Unit | What it means |
|---|---|---|---|---|---|---|
| Position in the import envelope | `p` | 0 – 1 |  | uniform |  | Where the imports sit between the low record (0) and the high record (1). The biggest driver of total waste. |
| Residential share, part not tied to import volume | `q_resid` | 0 – 1 |  | uniform |  | The part of the residential share not linked to import volume (0 = low end of the share band, 1 = high end). |
| Year-to-year noise in the import records | `m_jitter_sd` | 0 – 0.12 | 0.05 | PERT | fraction | Size of random year-to-year noise in the import numbers, to reflect reporting errors. |

### How hot the batteries get

| Input | Name in code | Range | Most likely | Distribution | Unit | What it means |
|---|---|---|---|---|---|---|
| Extra heat inside the battery enclosure | `T_offset` | 2 – 22 | 12 | PERT | °C | Extra heat inside the battery enclosure and from the battery itself, on top of the outdoor temperature. |
| Position in the seven-city temperature band | `w_shared` | 0 – 1 |  | uniform |  | Where in the seven-city temperature band a run sits (0 = coolest city, 1 = warmest). |
| Month-to-month wander within that band | `w_spread` | 0 – 0.35 | 0.12 | PERT |  | How much that position may wander from month to month. |
| Warming trend | `warming_rate` | 0.1 – 0.6 | mean 0.3, sd 0.1 | normal | °C per decade | Climate warming. Applied by installation year: a battery installed in 2034 sees a warmer climate than one installed in 2018. |

### How hard home batteries are used

| Input | Name in code | Range | Most likely | Distribution | Unit | What it means |
|---|---|---|---|---|---|---|
| Share of homes mostly off-grid in 2018 | `defect_2018` | 0 – 0.1 | 0.03 | PERT | fraction | Share of battery homes running mostly off the grid in 2018. |
| Share of homes mostly off-grid in 2036 | `defect_2036` | 0.3 – 0.85 | 0.55 | PERT | fraction | The same in 2036. |
| Year the move off-grid is half complete | `y_mid` | 2024 – 2029 | 2026 | PERT | year | The year that shift is half complete. More off-grid use means more and deeper daily cycles. |

### When batteries retire and fail

| Input | Name in code | Range | Most likely | Distribution | Unit | What it means |
|---|---|---|---|---|---|---|
| Health at retirement, 2018 import year | `soh_retire18` | 0.7 – 0.8 | 0.75 | PERT | state of health | Health at which a 2018 home battery is retired (0.75 = 75 % of original capacity left). |
| Health at retirement, 2036 import year | `soh_retire36` | 0.62 – 0.76 | 0.7 | PERT | state of health | The same for a 2036 battery. Cohorts in between are interpolated. |
| Health at which a kept-at-home battery is discarded | `soh_eol_keep` | 0.4 – 0.5 | 0.45 | PERT | state of health | Health at which a battery kept at home is finally thrown away. |
| Health at which a second-life battery is discarded | `soh_eol_tel` | 0.38 – 0.45 | 0.4 | triangular | state of health | Health at which a second-life battery is finally thrown away. |
| Spread of service life within one import year | `life_cv` | 0.08 – 0.3 | 0.18 | PERT | fraction | How much service life varies between batteries of the same year (coefficient of variation). |
| Share lost in the first year (failure or theft) | `early_loss` | 0 – 0.08 | 0.03 | PERT | fraction | Share of batteries lost in their first year to failure or theft. |

### Second life at telecom towers

| Input | Name in code | Range | Most likely | Distribution | Unit | What it means |
|---|---|---|---|---|---|---|
| Battery temperature at telecom sites | `T_tel` | 22 – 35 | 27 | PERT | °C | Battery temperature at a telecom site. |
| Charge level in telecom use | `SOC_tel` | 0.7 – 0.95 | 0.85 | PERT | fraction | Typical charge level in telecom use (telecom backup keeps batteries nearly full). |
| Depth of discharge in telecom use | `DOD_tel` | 0.2 – 0.5 | 0.3 | PERT | fraction | Typical depth of discharge in telecom use. |
| Telecom cycling rate in 2018 | `N_tel_base` | 0.3 – 0.9 | 0.5 | PERT | cycles per day | Telecom cycling in 2018. |
| Growth in telecom cycling to 2036 | `N_tel_growth` | 0 – 0.6 | 0.25 | PERT | fraction | Growth in telecom cycling by 2036. |
| Health gained by refurbishment for second life | `refurb_gain` | 0 – 0.08 | 0.03 | PERT | state of health | Health gained when a battery is refurbished for second life (weak modules are replaced and discarded). |
| Year the second-life market is half developed | `divert_mid` | 2026 – 2034 | 2030 | PERT | year | The year the second-life market is half developed. Before then, few retired batteries can go to second life. |

### Collection for recycling

| Input | Name in code | Range | Most likely | Distribution | Unit | What it means |
|---|---|---|---|---|---|---|
| Eventual collection rate (position in policy range) | `coll_u1` | 0 – 1 |  | uniform |  | Where in its policy's range the eventual collection rate sits (0 = low, 1 = high). |
| Collection ramp-up year (position in policy range) | `coll_u2` | 0 – 1 |  | uniform |  | Where in its policy's range the ramp-up year sits. |
| Collection multiplier, kept-at-home batteries | `coll_mult_keep` | 0.3 – 0.9 | 0.55 | PERT | multiplier | How collectable a battery that died at home is, compared with one handed in at retirement. |
| Collection multiplier, second-life batteries | `coll_mult_divert` | 0.8 – 1.3 | 1.1 | PERT | multiplier | The same for a battery coming back from second life (often easier: it goes through a company). |

### Battery ageing physics

| Input | Name in code | Range | Most likely | Distribution | Unit | What it means |
|---|---|---|---|---|---|---|
| Activation energy (how much heat speeds up ageing) | `E_A` | 25 – 45 | mean 32.1, sd 4 | normal | kJ/mol | Activation energy: how strongly heat speeds up ageing. |
| Depth-of-discharge ageing coefficient | `a_d1` | 1.5e-05 – 3.0e-05 |  | uniform |  | Ageing coefficient for depth of discharge (refitted for deep daily cycling; see docs/METHODS.md). |
| Cycle-ageing reduction above 45 °C | `derate_frac` | 0.3 – 0.9 | 0.6 | PERT | multiplier | How much cycle damage is reduced above 45 °C, when the battery's management system limits the current. |

