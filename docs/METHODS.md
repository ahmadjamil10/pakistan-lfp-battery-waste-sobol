# Methods and design choices

This page explains how the model is built and why each choice was made. The
paper gives the equations; this page gives the reasoning in plain words and
points to the code for each part. Terms are explained in the
[glossary](../README.md#glossary), and every input is listed in
[INPUTS.md](INPUTS.md).

## 1. The model in one paragraph

Nobody knows exactly how many home batteries Pakistan has imported, because
two official records disagree: Pakistan's customs data and China's export data
for the same trade. So the model does not pick one number. It treats the
imports as a range between the two records (the **import envelope**). Each
year's imports are followed as a group (an **import year**, or *cohort*). A
battery-ageing model works out how many years each group lasts, from how hot
the batteries run and how hard they are used. At retirement each group splits
three ways: **discarded**, **kept at home** at reduced capacity, or given a
**second life** at telecom towers. Each way has its own end-of-life date.
Adding up all import years gives the waste per year. The whole calculation is
repeated 2,048 times with different values of 32 uncertain inputs, to show the
range of outcomes, and 139,264 times in a special design to find which inputs
matter most (Sobol analysis).

In one sentence: **the waste curve is the import curve, shifted later by how
long the batteries last and spread out by the three end-of-life ways.**

## 2. Two separate sides: how much, and when

The model has two sides that never share an input until the last step:

```
HOW MUCH (per import year)              WHEN (per import year)
  where imports lie in the envelope       temperature, how hard batteries are used,
  share going to homes                    battery health at retirement ...
  -> tonnes installed                     -> ageing per year -> years of service
                \                        /
        split three ways and count each tonne in the year it becomes waste
                             |
                       waste per year
```

**Why this matters:** the amount of waste comes only from the left side, and
its timing only from the right side. A mistake in the ageing calculation could
shift the waste in time but could never change how much there is. The Sobol
results confirm the split: where imports lie in the envelope decides the
amount, and the retirement and second-life inputs decide the timing.

| Part | File |
|---|---|
| Import envelope and share going to homes | `lfp_waste/envelope.py` |
| Battery ageing and years of service | `lfp_waste/degradation.py` |
| The 32 uncertain inputs and how they are drawn | `lfp_waste/inputs.py`, `lfp_waste/sampling.py` |
| Import years, the three end-of-life ways, collection | `lfp_waste/kernel.py` |
| Sobol analysis | `lfp_waste/sensitivity.py` |
| Percentiles, peak years, convergence | `lfp_waste/results.py` |

## 3. A shortcut for battery life

**In plain words:** because a battery is used the same way every year, the
model can calculate its life in one step instead of simulating it month by
month.

Battery ageing here has two parts, calendar ageing and cycle ageing (see the
glossary). Neither depends on how much the battery has already aged, and the
monthly pattern of use repeats every year. So one year of ageing is a single
number, D. Because state of health falls as SOH = exp(−D·t), the time to go
from one health level to another is

```
years = ln(SOH_start / SOH_end) / D
```

This formula (a *closed form*) replaces a long simulation. It is why 139,264
runs take seconds rather than hours. The check
`test_closed_form_equals_month_by_month_loop` confirms that it gives the same
answer as a month-by-month simulation.

The shortcut would no longer hold if a worn battery were used differently (for
example, discharged more deeply as it fades). The model does not include that
(see Section 8, item 2).

Climate warming is applied by installation year: a battery installed in 2034
sees a slightly warmer climate than one installed in 2018, but the same climate
throughout its own life. That keeps the shortcut valid.

## 4. Corrections to the published ageing model

**In plain words:** the battery-ageing equations come from a published study,
but as printed they give impossible results, so three things had to be fixed.

The study (Ketjoy et al., 2025, building on Xu et al., 2018) modelled grid-scale
LFP batteries in Thailand. The three corrections are listed in
`inputs.CORRECTIONS` and saved in `results/manifest.json`:

1. **Calendar ageing grows steadily with time.** As printed, the equation
   multiplies time by a term that itself grows with time. That makes a battery
   lose all its capacity within the first year. The original Xu et al. form,
   which grows steadily, is the only reading that matches the study's own
   10-year results.
2. **The reference temperature is 298.15 K.** The study gives 293 K and calls
   it 25 °C, but 25 °C is 298.15 K.
3. **The depth-of-discharge coefficient is refitted.** This coefficient sets
   how much deep discharges age the battery. The published value (4.69e-4)
   matches the study's results only for very shallow cycles (about 6 % of the
   battery per cycle), which suits grid storage. Home batteries are discharged
   deeply every day (60–80 %), far outside that range. The coefficient was
   refitted to the study's three 10-year results at 80 % depth of discharge:

   | Temperature | Health after 10 years, study | Model | Difference |
   |---:|---:|---:|---:|
   | 25 °C | 0.80 | 0.79 | −1.2 % |
   | 40 °C | 0.60 | 0.64 | +7.1 % |
   | 60 °C | 0.40 | 0.39 | −2.8 % |

   The refitted value, 2.23e-5, lies inside the range the model samples
   (1.5e-5 to 3.0e-5). One coefficient has to fit three temperatures, so the
   match cannot be exact. The fit is in `degradation.calibrate_a_d1()`.

The forecasts for 2026–2036 are published in GWh, so they are converted to
tonnes with the weight of real battery packs: 8.0 kg/kWh for the low forecast
and 11.5 kg/kWh for the high one, from product datasheets (`data/SOURCES.md`).

## 5. How the uncertain inputs are drawn

**In plain words:** each run needs one value per input, and those values are
chosen so that together the runs cover every input's full range evenly.

The model first draws numbers between 0 and 1 with a Latin hypercube (which
spreads them evenly), then turns each into a real input value using that
input's distribution. It never re-draws an input at random, because that
would undo the even spread.

| Distribution | Used when |
|---|---|
| Uniform | Only the lowest and highest values are known |
| PERT | A most likely value is known as well (most physical inputs) |
| Triangular | Like PERT, when only a rough most likely value is known |
| Normal | A published central estimate with an uncertainty (activation energy, warming rate) |

Three choices here matter for the results:

- **The three end-of-life shares always add up to 100 %.** If the second-life
  and kept-at-home shares were drawn separately, they could add up to more than
  100 %, leaving a negative share discarded without any error showing. Instead,
  both are drawn from one distribution built for shares that must add up to
  100 % (a *Dirichlet* distribution, drawn from two columns by a method called
  *stick-breaking*). On average the split is 15 % second life, 30 % kept at
  home and 55 % discarded. The check `test_end_of_life_fractions_sum_to_one`
  guards this.
- **The share going to homes is linked to import volume without breaking the
  Sobol analysis.** When imports are high, the share going to homes tends to be
  high too. Sobol analysis needs inputs that are drawn independently, so the
  link is built into the formula instead: share position = 0.33 × import
  position + 0.67 × an independent part (`q_resid`). The two then move together
  moderately (correlation about 0.4), while every input is still drawn
  independently.
- **How hard batteries are used follows one curve.** Cycles per day, depth of
  discharge and charge level all follow the same grid-defection curve, so a run
  cannot combine many homes off the grid with light battery use.

## 6. Years covered and smooth curves

- **The model runs to 2120.** Imports stop in 2036, but kept-at-home and
  second-life batteries can last several decades more. Running to 2120 means
  no tonne is cut off. The check `test_2120_horizon_is_long_enough_and_2070_is_not`
  confirms that every tonne has become waste by 2120, and that stopping in 2070
  would lose some.
- **The import data points are joined smoothly** with PCHIP interpolation, a
  curve-fitting method that never overshoots between points. A standard spline
  could invent peaks and dips that the data does not show. PCHIP also keeps the
  imports rising across the 2031–2035 gap in the forecasts.
- **Waste is spread between neighbouring years.** Batteries from the same
  import year do not all last exactly the same time. Each import year's mass is
  spread over 7 different service lives (how widely is set by `life_cv`). When
  a battery's end of life falls part-way through a year, its mass is split
  between the two years either side. This keeps the curves smooth.

## 7. Sobol analysis

**In plain words:** Sobol analysis measures how much of the spread in a result
each input is responsible for.

Sobol indices need their own set of runs (the *Saltelli design*: 4,096 ×
(32 + 2) = 139,264 runs). The 2,048 Latin hypercube runs cannot be used for
this: they would give numbers that look like Sobol indices but mean nothing.
Both sets of runs turn the 0–1 numbers into inputs with the same function
(`sampling.transform()`), so they describe the same model.

- **S1** is an input's share of the spread on its own.
- **ST** (total) adds the share it causes in combination with other inputs. If
  ST is much larger than S1, the input matters mainly in combination.

Three results are analysed: waste that has appeared by 2050 (how much), the
peak year (when), and the amount collected under the announced policy.
Collection is treated as a policy choice rather than an uncertainty, which is
why there are three separate policies. The Sobol analysis uses the announced
one.

The import envelope mixes three sources of uncertainty: which measured record
is right (2018–2025), which forecast is right (2026–2036), and the pack weight
per kWh. `scripts/decompose_envelope.py` separates them. Almost all of the
uncertainty comes from the choice of forecast (S1 ≈ 0.84) and some from pack
weight (≈ 0.14). The measured record contributes almost nothing, because only
about 1 % of the batteries were imported before 2026.

## 8. Known simplifications

These are stated in the paper and saved in `results/manifest.json`:

1. **Battery health declines smoothly.** Real batteries often decline suddenly
   near 70–80 % health (a "knee"). The model has no knee, so second-life
   batteries last longer in the model than they may in reality.
2. **A second-life battery's history is forgotten.** It starts second life with
   its state of health but not with a record of how hard it was used at home.
3. **The monthly climate pattern is the same every year** of a battery's life.
   This is what allows the shortcut in Section 3.
4. **How grid defection translates into battery use** is estimated from system
   sizing and battery-management practice, not measured.
5. **The refitted depth-of-discharge coefficient** stretches a fit made for
   shallow cycles to deep ones. The sampled range only partly covers this.
6. **One national climate, no regions.** Averaging across cities slightly
   understates ageing, because heat ages batteries faster and faster as it
   rises (so hot cities count for more than their share of the average).
7. **Day-night temperature swings are not modelled.** Battery temperature is
   the monthly average outdoor temperature plus a sampled rise from the
   enclosure.
8. **One ageing model**, which was itself checked against another model, not
   against measured batteries.
9. **Imports end in 2036** because the forecasts do. The decline in waste after
   about 2060 reflects that cut-off, not a shrinking market.

## 9. Choices made and rejected

| Question | Chosen | Rejected | Why |
|---|---|---|---|
| Imports | A range between two records | A single forecast | We cannot produce a better forecast than the published ones |
| Geography | One national climate band | Three climate zones | Data by zone does not exist in a clean form |
| What drives battery use | Homes moving off the grid | Hours of power cuts | With solar panels, the battery cycles daily whether or not the grid fails |
| Enclosure heat | PERT from 2 to 22 °C, most likely 12 °C | Normal, mean 10 °C, standard deviation 2 °C | The narrow normal made hot enclosures practically impossible |
| Deepest daily discharge | 80 % | 90 % | Battery management systems normally keep a 20 % reserve |
| How runs are chosen | Latin hypercube | Plain random | Same accuracy with far fewer runs (`scripts/diagnostics/convergence.py`) |
| End-of-life split | Drawn together (Dirichlet) | Drawn separately | Drawing separately can give a negative discarded share |
