# Residential LFP battery waste in Pakistan — uncertainty and Sobol sensitivity analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/tests-33%20passing-brightgreen)
![Paper](https://img.shields.io/badge/paper-under%20review%20(MDPI)-orange)

A cohort-based material flow model that estimates **how much** end-of-life (EoL) waste Pakistan's residential lithium iron phosphate (LFP) home batteries will produce, and **when** it will arrive. Uncertainty is propagated with Latin hypercube sampling over **32 inputs**, and a **Sobol variance decomposition** (Saltelli design, 139,264 model runs) identifies what drives each result.

> **Paper:** Jamil A, Ashraf MA, Farooq F, Chaudhry MB, Khaliq R. *Estimating the Magnitude and Timing of Residential Battery Storage Waste in Pakistan — An Uncertainty and Global Sensitivity Analysis.* Presented at FORGE-2026 (Topi, Pakistan, 13–14 October 2026); under review in *Environmental and Earth Sciences Proceedings* (MDPI). **DOI: to be added on publication (expected February 2027).**
>
> This repository reproduces every model result and Figures 2–6 of the paper.

---

## Key findings

| Result | P10 | P50 | P90 |
|---|--:|--:|--:|
| Total EoL arisings, 2018–2036 cohorts (kt) | 904 | 1,646 | 2,412 |
| Peak year | 2040 | 2041 | 2044 |
| Peak annual arisings (kt/yr) | 66 | 125 | 207 |
| Arisings to 2050 (kt) | 722 | 1,303 | 2,006 |
| Collected, business-as-usual (kt) | 24 | 49 | 91 |
| Collected, announced policy (kt) | 148 | 287 | 457 |
| Collected, ambitious policy (kt) | 376 | 716 | 1,078 |

*2,048 Latin hypercube runs, seed 20260101.*

- **Magnitude is set by which import record is believed.** Pakistan's customs data and China's mirror export data differ by about 4.5×. Position in that envelope alone explains **85 %** of the variance in total waste.
- **Timing is set by end-of-life behaviour**: how retired packs split between discard, continued home use and telecom second life, and how fast a second-life market forms.
- **Magnitude and timing are independent.** No input drives both, and the correlation between peak year and total mass is −0.01.
- **Second life barely delays the wave.** Disabling it leaves the total unchanged and moves the half-mass year by one year, because the fleet retires faster than a reuse market can form.
- Under the three collection scenarios, **57–97 %** of the waste is never collected.

---

## How the model works

```mermaid
flowchart TB
    subgraph IN["Inputs: 32 sampled parameters (Latin hypercube, N = 2,048)"]
        direction LR
        A1["Import envelope<br/>customs (low) to China mirror (high)<br/>2018–2025 measured, 2026–2036 forecast"]
        A2["Residential share band"]
        A3["Climate: 7-city monthly band<br/>+ enclosure heating + warming trend"]
        A4["Duty: grid-defection curve<br/>sets cycles/day, DoD, SoC"]
        A5["End-of-life behaviour<br/>retirement SoH, fork split, market ramp"]
    end

    subgraph MASS["Mass track (yearly)"]
        M1["Cohort mass entering service<br/>M(y) = imports × residential share"]
    end

    subgraph PHYS["Physics track (monthly → one scalar)"]
        P1["Recalibrated LFP degradation model<br/>calendar + cycle ageing, stress factors T, SoC, DoD"]
        P2["Closed-form service life<br/>L = ln(SoH_a / SoH_b) / D"]
    end

    subgraph FORK["Fork at retirement (stick-breaking, sums to 1)"]
        F1["Discard"]
        F2["Keep at home<br/>to lower SoH"]
        F3["Telecom second life<br/>aged again under telecom duty"]
    end

    D["Deposit into calendar year<br/>7-quantile lifetime spread · mass conserved to 1e-9"]
    C["Collection scenarios<br/>business-as-usual · announced · ambitious"]

    subgraph OUT["Outputs"]
        direction LR
        O1["Waste curve<br/>P10–P90 by year"]
        O2["Total mass · peak year<br/>collected mass"]
        O3["Sobol S1 / ST<br/>139,264 Saltelli runs"]
        O4["Counterfactual<br/>no second life, same draws"]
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

The two tracks share no variables until the fork. A bug in the ageing calculation can therefore only shift *when* waste appears, never *how much*.

Battery ageing depends only on operating conditions, not on accumulated damage, so one year of damage is a constant `D` and the time between two states of health follows in closed form. A month-by-month reference implementation is kept as a check; it agrees to a relative error of 2.5 × 10⁻¹⁶. The closed form is what makes 139,264 Saltelli runs affordable: the full pipeline runs in under a minute on a laptop.

---

## Global sensitivity analysis

Sobol indices are computed with [SALib](https://github.com/SALib/SALib) 1.5.2 from a Saltelli design: base sample N = 4,096 over D = 32 inputs gives N(D + 2) = **139,264** model runs (second-order indices not computed). Three outputs are analysed: total arisings to 2050, peak year, and collected mass (announced-policy scenario).

![Sobol indices](docs/figures/fig6_sobol_heatmap.png)

*First-order (S1) and total (ST) indices against all three outputs on a shared scale. The gap between S1 and ST measures interaction. Only inputs with ST ≥ 0.10 on at least one output are shown (10 of 32).*

| Output | Dominant input | S1 | ST |
|---|---|--:|--:|
| Total arisings | Position in the import envelope | 0.837 ± 0.034 | 0.850 ± 0.032 |
| Peak year | Repurposed (telecom) fraction | 0.310 ± 0.105 | 0.621 ± 0.080 |
| | Retained (home) fraction | 0.167 ± 0.035 | 0.445 ± 0.075 |
| | Year the second-life market is half developed | 0.010 ± 0.022 | 0.316 ± 0.083 |
| Collected mass | Position in the import envelope | 0.684 ± 0.029 | 0.720 ± 0.029 |
| | Eventual collection rate | 0.116 ± 0.015 | 0.137 ± 0.007 |

*± = 95 % bootstrap confidence interval.*

**Points worth noting:**

- **Disjoint drivers.** Magnitude and timing are governed by different inputs; this is the variance-based statement of their independence.
- **Timing is interaction-driven.** For peak year, ΣS1 = 0.64 but ΣST = 2.87. The second-life market midpoint has S1 ≈ 0.01 but ST = 0.32: it acts only in combination with the fork split.
- **Independent inputs by construction.** Sobol's decomposition assumes independent inputs, but import volume and residential share are correlated (ρ = 0.41). Instead of sampling them as correlated, the share is *reparameterised* as `q = β·p + (1 − β)·q_r` with an independent residual `q_r`. The correlation is imposed structurally and every sampled input stays independent.
- **Collection as policy, not noise.** Each collection scenario maps the same two hypercube coordinates through its own PERT band, so differences between scenarios are pure policy, not sampling noise.
- **Decomposing the envelope.** The envelope position bundles three sources: the customs-versus-mirror record, the spread between forecast scenarios, and pack mass per kWh. A separate Sobol run (28,672 evaluations, `figs/decompose_envelope.py`) shows the forecast spread accounts for 0.85 of the variance in cumulative mass, pack mass for 0.15, and the historical record for almost none (under 1 % of the mass was imported before 2026).
- **Convergence.** Latin hypercube results were repeated at N = 512 to 4,096 and compared with plain random sampling. The 2,048 → 4,096 drift in mean band width (0.2 %) lies inside the seed-to-seed scatter (1.0 %).

---

## Results

| | |
|---|---|
| ![Import envelope](docs/figures/fig2_import_envelope.png) | ![Counterfactual](docs/figures/fig4_counterfactual.png) |
| **Fig. 2.** Import envelope with residential share; 150 of 2,048 draws. | **Fig. 4.** EoL arisings with and without telecom second life, on identical draws. |

![Cell temperature](docs/figures/fig3_cell_temperature.png)

**Fig. 3.** (a) Monthly cell temperature against the seven-city ambient band, with the share of draws above the 45 °C battery-management threshold. (b) The warming trend (+0.54 °C median by 2036) is small next to the 14 °C spread from enclosure heating.

![Distributions](docs/figures/fig5_distributions.png)

**Fig. 5.** Results as distributions: (a) total mass, (b) peak year. Arisings with and without diversion are identical in mass; the lower three rows are the mass recovered under each collection policy.

---

## Assumptions

The model is a planning tool built on published data. The main assumptions, from the paper's limitations and the model's own record of unsourced constants (`10_manifest.json`), are:

**Data and scope**
1. **Imports end in 2036**, because the published forecast scenarios do. Results are EoL arisings from the 2018–2036 cohorts, not a national projection; the decline of the wave after about 2060 is an artefact of that horizon.
2. **Forecast energy is converted to mass at 8.0–11.5 kg/kWh**, from datasheets of the residential LFP products on the Pakistani market. The low forecast is paired with the light pack and the high forecast with the heavy pack.
3. **The residential share band** (0.40–0.60) brackets the reported 2024/2025 shares and is interpolated between them.

**Battery ageing**

4. **One degradation model** (Ketjoy et al. 2025, after Xu et al. 2018) with three documented corrections: calendar ageing linear in time, T_ref = 298.15 K, and the depth-of-discharge coefficient recalibrated from 4.69 × 10⁻⁴ to 2.23 × 10⁻⁵ for residential deep cycling.
5. **Residential depth of discharge is 0.60–0.80**, from sizing and battery-management conventions rather than field measurements.
6. **State of health decays exponentially with no knee.** Real cells fall off sharply near 70–80 %, so second-life durations are optimistic. This is conservative for the conclusion that reuse defers too little.
7. **Second life is path-independent.** A pack entering telecom service carries only its state of health forward, not how hard it was used at home.
8. **Climate is one national band.** Monthly temperature comes from a band across seven cities (Quetta excluded); one position in that band applies to the whole fleet in a run, with no climate zones. Warming is applied at installation year, not accumulated over service life.
9. **A 45 °C battery-management threshold** throttles cycle ageing only; calendar ageing uses the actual cell temperature.

**Use and end of life**

10. **Cycling follows grid defection** through seven constants (cycles/day, DoD and SoC versus the defection fraction) reasoned from system sizing, not measured. None of the three defection inputs reaches ST ≥ 0.08 on any output.
11. **Load-shedding** is represented only through a widened cycling band (0.70–1.90 equivalent full cycles per day).
12. **The end-of-life split is assumed, not measured**: Dirichlet concentrations (1.5, 3.0, 5.5) give mean fractions of 0.15 telecom, 0.30 kept and 0.55 discarded. Removing both second-life reduction multipliers still delays the waste by only about a year.
13. **Collection rates are policy scenarios**, informed by e-waste recovery in comparable economies; the recovery multipliers for packs that died at home (0.30–0.90) and through commercial channels (0.80–1.30) are model assumptions.

Validation figures quoted in the paper (cycle life at 80 % and 90 % DoD, the 7.1-year median service life and the 36.8 °C mean cell temperature) are reported in the paper.

---

## Running the model

Requires **Python 3.11 or newer**.

```bash
# 1. Install
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip

# 2. Tests (about 4 s)
.venv/bin/pytest test_forge2026.py -q

# 3. Full model: Monte Carlo + Sobol (under 1 min); writes out/
.venv/bin/python forge2026.py

# 4. Paper figures 2–6 (run step 3 first); written to out/paper_figures/
.venv/bin/python figs/fig_sample_space.py        # Figure 2
.venv/bin/python figs/fig_temperature.py         # Figure 3
.venv/bin/python figs/fig_counterfactual.py      # Figure 4
.venv/bin/python figs/fig_distributions.py       # Figure 5
.venv/bin/python figs/fig_sobol_heatmap.py       # Figure 6
.venv/bin/python figs/decompose_envelope.py      # envelope decomposition (Section 3.5)
```

`forge2026.py` is a notebook in percent format (`# %%` cells): it runs top to bottom as a script, opens as a notebook in VS Code or Jupyter, and imports cleanly into pytest without running the heavy parts. `forge2026.ipynb` is the same file executed, with all outputs and figures.

### Outputs (`out/`)

| File | Contents |
|---|---|
| `05_envelope` | Interpolated import and residential-share bands, 2018–2036 |
| `07_draws`, `07_montecarlo_raw` | The 2,048 parameter draws and the 2,048 × 103 waste matrix |
| `08_results`, `08_summary` | P10–P90 waste curve and headline metrics |
| `08_counterfactual_raw` | The same runs with second life disabled |
| `09_sobol*` | S1 and ST indices for each output |
| `10_manifest.json` | Seed, parameter bands, corrections, unsourced constants and headline results |
| `fig/*.png` | Model diagnostic figures (600 dpi) |
| `paper_figures/*.png` | The paper's Figures 2–6, from `figs/*.py` (600 dpi) |

Tables are written as Parquet.

---

## Repository layout

| Path | Contents |
|---|---|
| `forge2026.py` | **The model.** All ten cells: inputs, degradation engine, envelope, run kernel, Monte Carlo, results, Sobol, export |
| `forge2026.ipynb` | The executed notebook |
| `test_forge2026.py` | 33 tests: calibration, closed form vs loop, monotonicity, envelope shape and data, parameter mapping, mass conservation, reproducibility |
| `figs/` | Scripts for the paper's Figures 2–6 and the envelope decomposition |
| `docs/figures/` | Web-sized copies of Figures 2–6 for this README |
| `data/` | Source tables: the import envelope and a reference output figure |
| `historical_data/` | The original ten cell files (August 2026), kept for provenance |
| `FORGE2026_BUILD_SPEC.md` | The original build specification (historical; superseded by the code and the paper) |
| `requirements.txt` | Dependencies, with SALib pinned to the paper's version |

---

## How to cite

Until the paper's DOI is available, please cite:

> Jamil A, Ashraf MA, Farooq F, Chaudhry MB, Khaliq R. Estimating the Magnitude and Timing of Residential Battery Storage Waste in Pakistan — An Uncertainty and Global Sensitivity Analysis. FORGE-2026, Topi, Pakistan, 2026. Under review, *Environmental and Earth Sciences Proceedings* (MDPI). Code: https://github.com/ahmadjamil10/pakistan-lfp-battery-waste-sobol

GitHub's **"Cite this repository"** button (from `CITATION.cff`) gives the same reference in APA and BibTeX.

## Authors

- **Ahmad Jamil** — University of Stavanger, Norway · [ORCID 0000-0002-2419-9451](https://orcid.org/0000-0002-2419-9451)
- **Muhammad Ahsan Ashraf** (corresponding author) — Independent researcher, Islamabad, Pakistan
- **Faisal Farooq** — Ulm University, Germany
- **Mohammad Bilal Chaudhry** — VentureDive (Pvt) Ltd, Karachi, Pakistan
- **Raheeb Khaliq** — Kiwai Beauty (Pvt) Ltd, Rawalpindi, Pakistan

Code development was assisted by Claude (Anthropic), as declared in the paper.

## Licence

[MIT](LICENSE). The degradation model follows Ketjoy et al., *Batteries* 2025, 11(11), 429, [doi:10.3390/batteries11110429](https://doi.org/10.3390/batteries11110429), after Xu et al., *IEEE Trans. Smart Grid* 2018, [doi:10.1109/TSG.2016.2578950](https://doi.org/10.1109/TSG.2016.2578950).
