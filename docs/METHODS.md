# Methods and design choices

This page explains how the model is built and why. The paper gives the
equations; this page gives the reasoning behind them and points to the code
that implements each part. Terms are explained in the glossary in the
[README](../README.md#glossary); every input is listed in [INPUTS.md](INPUTS.md).

## 1. The model in one paragraph

Residential LFP battery imports into Pakistan are represented as an
**envelope** between two published records (Pakistan's own customs data and
China's export data for Pakistan), not as a single forecast. Each year's
imports form a **cohort**. A battery-ageing model turns each cohort's operating
conditions (temperature, charge level, cycling) into a service life. The
cohort's mass is then moved forward in time by that service life and split
three ways: disposed of directly, kept in the home at reduced capacity, or
repurposed for telecom towers. Each path has its own end-of-life date. Summing
all cohorts gives the yearly end-of-life curve. 32 uncertain inputs are varied
with Latin hypercube sampling (2,048 runs) to give the uncertainty band, and
with a Saltelli design (139,264 runs) to give Sobol sensitivity indices.

In short, **the waste curve is the import curve moved right by the service life
and spread out by the three end-of-life paths.**

## 2. Structure: two independent tracks

```
MASS (yearly)                    AGEING (monthly, reduced to one number per year)
  envelope position, share         temperature, duty, retirement health ...
  -> imports per cohort (t)        -> annual damage -> service life per path
               \                  /
              split into three paths and book into calendar years
                          |
                 end-of-life mass per year
```

The two tracks share no inputs until the final booking step. This has a
useful consequence: **magnitude comes only from the mass track, and timing
comes only from the ageing track.** The Sobol results confirm this: the
envelope position controls how much waste arises, and the second-life inputs
control when.

| Part | Module |
|---|---|
| Import envelope and residential share | `lfp_waste/envelope.py` |
| Battery ageing and service life | `lfp_waste/degradation.py` |
| The 32 uncertain inputs and their distributions | `lfp_waste/inputs.py`, `lfp_waste/sampling.py` |
| Cohorts, the three paths, collection | `lfp_waste/kernel.py` |
| Sobol analysis | `lfp_waste/sensitivity.py` |
| Percentiles, peak years, convergence | `lfp_waste/results.py` |

## 3. Service life has a closed form

Neither ageing term (calendar or cycling) depends on the damage already done,
and the monthly operating profile repeats each year. One year of damage is
therefore a single number, D, for each cohort and path. Because state of
health follows SOH = exp(−D·t), the time to go from one health level to
another is

```
L = ln(SOH_start / SOH_end) / D
```

No time stepping is needed. This is what makes 139,264 Sobol runs take
seconds rather than hours. The check `test_closed_form_equals_month_by_month_loop`
confirms the formula against an explicit month-by-month simulation.

The closed form would stop being valid if state of health fed back into
stress (for example, a faded pack being discharged more deeply). The model
does not include that effect (see Section 8).

The warming trend is applied per cohort: a battery installed in 2034 sees a
slightly warmer climate than one installed in 2018, but the same climate
throughout its own life. This keeps the closed form valid.

## 4. Corrections to the published ageing model

The ageing model comes from a published study of LFP grid storage in Thailand
(Ketjoy and co-authors, building on Xu and co-authors). Its equations do not
work as printed, so three corrections were needed. All three are listed in
`inputs.CORRECTIONS` and written to `results/manifest.json`.

1. **Calendar ageing is linear in time.** As printed, the equation multiplies
   time by a term that is itself proportional to time, which drives state of
   health to zero within the first year. The linear form of the underlying
   Xu et al. model is the only reading that reproduces the study's 10-year
   results.
2. **Reference temperature is 298.15 K.** The study gives 293 K and calls it
   25 °C, but 25 °C is 298.15 K.
3. **The depth-of-discharge coefficient is recalibrated.** The published value
   (4.69e-4) reproduces the study's own 10-year results only at a depth of
   discharge of about 0.06, which fits shallow grid-support cycling. Residential
   batteries cycle deeply (0.6–0.8), far outside the fitted range. The
   coefficient is refitted by least squares to the study's three 10-year
   anchors at a depth of discharge of 0.8:

   | Temperature | Target health | Model health | Error |
   |---:|---:|---:|---:|
   | 25 °C | 0.80 | 0.79 | −1.2 % |
   | 40 °C | 0.60 | 0.64 | +7.1 % |
   | 60 °C | 0.40 | 0.39 | −2.8 % |

   The result, 2.23e-5, lies inside the sampled range [1.5e-5, 3.0e-5]. One
   coefficient serves three temperatures, so the fit cannot be exact. The
   calibration is in `degradation.calibrate_a_d1()`.

Forecast years (2026–2036) are published in GWh and converted to tonnes at
8.0 kg/kWh (low forecast) and 11.5 kg/kWh (high forecast), measured from
residential LFP product datasheets (`data/SOURCES.md`).

## 5. Inputs and their distributions

Every input is drawn from a column of the sample, always by mapping a
uniform value through the inverse of its distribution. An input is never
re-drawn with a random number generator, because that would discard the
even coverage that Latin hypercube sampling provides.

| Distribution | Used when |
|---|---|
| Uniform | Only bounds are known, or the input is a position between two bounds |
| PERT | A most likely value and hard bounds are known (most physical inputs) |
| Triangular | One anchor and bounds, nothing more |
| Normal | A central estimate with a standard error (activation energy, warming rate) |

Three design choices in the inputs matter for the Sobol results:

- **The three end-of-life paths always sum to one.** Drawing the repurposed
  and retained fractions independently could make them sum above one and
  leave a negative direct-disposal fraction without any error. Instead they
  are drawn by stick-breaking, which samples a Dirichlet distribution
  (α = 1.5, 3, 5.5) from two columns. The check
  `test_end_of_life_fractions_sum_to_one` guards this.
- **The residential share is reparameterised.** The share of imports going to
  homes tends to be high when total imports are high. Rather than two
  correlated inputs (which Sobol analysis cannot handle cleanly), the share
  position is q = 0.33·p + 0.67·q_resid, where p is the envelope position and
  q_resid is independent.
- **Duty is tied to one trajectory.** Cycles per day, depth of discharge and
  state of charge all follow the same grid-defection curve, so a run cannot
  combine heavy grid defection with shallow cycling.

## 6. Time horizon and interpolation

- **Horizon to 2120.** Imports stop in 2036, but batteries that go into
  telecom second life can last several decades more. The model runs to 2120 so
  that no mass is cut off. The check
  `test_2120_horizon_is_long_enough_and_2070_is_not` confirms that every
  tonne has arrived by 2120 and that a 2070 horizon would lose mass.
- **PCHIP interpolation** joins the envelope's data points. Unlike a cubic
  spline, it never overshoots between points, so it adds no false peaks, and it
  keeps imports rising across the 2031–2035 gap in the forecasts.
- **Fractional arrival years.** Each cohort's mass is spread over 7 service
  lives (the spread is set by `life_cv`), and each arrival is split between
  the two calendar years it falls between. This keeps the curves
  smooth without a finer time step.

## 7. Sobol analysis

Sobol indices need a specific sampling design (Saltelli's cross-sampled
matrices). Giving Latin hypercube samples to the Sobol estimator returns
numbers that look like indices but mean nothing, so the two designs are kept
separate. Both use the same `sampling.transform()` to turn uniform values
into inputs, so the band and the indices describe the same model.

- **S1** (first order): how much of the output variance an input causes
  on its own.
- **ST** (total): the same, including its interactions with other inputs.
  ST much larger than S1 means the input matters mostly through interactions.

Three outputs are analysed: arisings to 2050 (magnitude), peak year (timing),
and the mass collected under the announced policy. Collection is treated as a
policy scenario, not a fixed fact, so it has three scenarios (business-as-usual,
announced, ambitious). The Sobol analysis uses the announced one.

`scripts/decompose_envelope.py` splits the envelope position into its
sources. Almost all of it comes from the choice of forecast scenario
(S1 ≈ 0.84), and some from the pack mass per kWh (≈ 0.14). The measured import
record contributes almost nothing.

## 8. Known simplifications

These are stated in the paper and written to `results/manifest.json`:

1. State of health decays exponentially with no "knee". Real cells drop
   sharply near 70–80 % health, so second-life durations are optimistic.
2. Second life carries only state of health forward, not the battery's history.
3. The monthly climate profile is the same every year of a battery's life
   (this is what allows the closed form).
4. The constants linking grid defection to duty come from system sizing and
   battery-management practice, not measurement.
5. The depth-of-discharge coefficient extrapolates an empirical fit from shallow
   to deep cycling; the sampled range partly covers this.
6. National scale with no climate zones. Averaging cities slightly understates
   damage, because temperature stress is convex.
7. Daily temperature cycles are not resolved: cell temperature is the monthly
   mean ambient plus a sampled rise.
8. One ageing model, itself validated against another model rather than
   measured capacity fade.
9. Imports end in 2036 because the forecasts do. The decline of the waste wave
   after about 2060 reflects that limit, not the market.

## 9. Choices made and rejected

| Question | Chosen | Rejected | Why |
|---|---|---|---|
| Imports | Envelope between two records | A single forecast | Published sources cannot be beaten with a better forecast |
| Space | National, with a climate band | Three climate zones | Zone-resolved data does not exist cleanly |
| What drives cycling | Grid defection | Load-shedding hours | With solar present, the pack cycles daily whether or not there are outages |
| Enclosure heating | PERT(2, 12, 22) °C | Normal(10, 2) | A standard deviation of 2 °C made the hot tail unreachable |
| Depth-of-discharge ceiling | 0.80 | 0.90 | A 20 % battery-management floor is standard |
| Sampler | Latin hypercube | Plain random | Same band stability with far fewer runs (`scripts/diagnostics/convergence.py`) |
| End-of-life split | Dirichlet stick-breaking | Independent draws | Independent draws can give negative direct disposal |
