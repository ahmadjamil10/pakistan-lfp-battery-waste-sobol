# FORGE 2026 — Build Specification

> **Historical document — August 2026 build handoff.** This specification guided
> the original build and is kept for provenance. It is **superseded by the code
> (`forge2026.py`) and the paper**. Several details changed after it was written,
> among them: 32 sampled inputs (not 29), a Saltelli design of 139,264 runs, and
> forecast years stored as energy and converted at 8.0–11.5 kg/kWh (not the
> 6–11 kg/kWh embedded conversion described in §2). Where this document and the
> code disagree, the code is correct.

**Project:** From Boom to Burden — Residential LFP End-of-Life Waste Wave, Pakistan
**Deliverable:** 8-page proof of concept, ~4k words. Reuse-first thesis. TEA deferred.
**Status:** Cells 1–10 written. Cells 1–5 verified running. Cell 6 debugging in progress.

This document is a complete handoff. Everything needed to run, test, debug and
extend the model is here — no prior conversation required.

---

## 0. What the model does, in one paragraph

Pakistani residential LFP battery imports are represented as an **envelope**
(low = Pakistan-reported customs, high = China GACC mirror) rather than a
forecast. A degradation model recalibrated from a Thai grid-storage study
converts operating conditions into service lifetime. Each import cohort's mass
is shifted forward by that lifetime and split three ways — direct disposal,
kept-in-place, telecom second life — producing an annual end-of-life waste
curve. Uncertainty is propagated by Latin Hypercube Monte Carlo over 29
parameters; Sobol indices identify which parameters drive the result.

**The output is the input curve shifted right by the service lifetime and
smeared by the fork. Nothing more.** Everything else is bookkeeping.

---

## 1. Architecture

### 1.1 Two independent tracks

```
MASS TRACK (yearly)          PHYSICS TRACK (monthly -> scalar)
  p, q                          everything else
  -> total(y) x share(y)        -> D_annual
  -> M_y (tonnes)               -> L_res, L_keep, L_tel
              \                /
               FORK AND DEPOSIT
                      |
              waste curve by calendar year
```

They share no variables and never interact until deposition.

**Debugging consequence:** a bug in the month loop produces a *timing* error and
never a magnitude error. Magnitude comes entirely from the mass track.

### 1.2 The engine is closed-form, not a simulation

Neither damage term depends on accumulated damage or current SOH. Both depend
only on month index and drawn parameters. The monthly profile repeats
identically every year, so one year of damage is a constant scalar:

```
D = Σ(m=1..12) [ a_t·Δt_m·S(T_m)·S(SOC) + n_m·S(T_m)·S(SOC)·S(DOD_m) ]
```

Since `SOH = exp(−f_d)` with `f_d = D·t`:

```
L = ln(SOH_start / SOH_end) / D
```

No stepping. No per-cohort engine calls within a run. This is what makes ~32k
Saltelli runs affordable.

**This breaks if:** SOH feeds back into stress (faded capacity → deeper DOD), or
the seasonal profile becomes non-stationary (warming trend). Neither is in the
current model. If either is added, the closed form must be replaced by the
monthly stepper (which exists as the oracle test in Cell 4).

### 1.3 Cell dependency graph

```
1  install            standalone
2  config             defines transform(), N_DIM, HORIZON_END, pick_dir()
3  inputs             defines BANDS, PARAM_ORDER, COEFF, arrays; plots
4  engine             pure functions + calibrate_a_d1() + 3 tests
5  envelope           PCHIP fit, cached; needs 3
6  kernel             run_batch(); needs 2,3,4,5
7  monte carlo        LHS + convergence; needs 6
8  results            percentiles, peak, cumulative; needs 7 (uses `W`)
9  sobol              Saltelli; needs 6 (defines `X`, `grp`)
10 export            needs 4 (A_D1_CAL), 8 (summary), 9 (X, grp)
```

Cells 8–10 read variables from earlier cells. **They cannot run standalone.**
Notebook must execute top to bottom.

---

## 2. Data

### 2.1 Import envelope — tonnes, 2018–2036

**Critical:** forecast rows (2026+) are **already converted** to tonnes at
6–11 kg/kWh upstream. Do NOT apply the conversion again. It is embedded in the
band width together with scenario spread. Evidence: band widens from 1.8× in
2026 to 4.8× in 2036, where conversion alone would be a fixed 1.83× every year.

| Year | Low (t) | High (t) |
|---|---|---|
| 2018 | 151 | 349 |
| 2019 | 365 | 607 |
| 2020 | 515 | 2,609 |
| 2021 | 1,228 | 4,177 |
| 2022 | 1,260 | 3,961 |
| 2023 | 658 | 3,146 |
| 2024 | 1,191 | 7,680 |
| 2025 | 4,123 | 23,510 |
| 2026 | 35,160 | 64,460 |
| 2027 | 41,400 | 91,300 |
| 2028 | 55,800 | 154,000 |
| 2029 | 70,200 | 246,400 |
| 2030 | 79,800 | 357,500 |
| 2036 | 132,000 | 638,000 |

14 knots. **2031–2035 absent** — filled by PCHIP interpolation across a
five-year void with no anchor. Check this region on the fitted curve.

Cohort years: 2018–2036 inclusive (19 cohorts).

### 2.2 Residential share

Anchors: 2024 = 0.43, 2025 = 0.52 (Renewables First).

```python
SHARE_LOW_PTS  = {2018: 0.40, 2024: 0.40, 2025: 0.49, 2030: 0.55, 2036: 0.55}
SHARE_HIGH_PTS = {2018: 0.46, 2024: 0.46, 2025: 0.55, 2030: 0.60, 2036: 0.60}
```

**Provenance warning:** these boundaries were read off a plot, not supplied as
data. Both anchors sit inside the band (the sanity check). Replace if the actual
series becomes available.

### 2.3 Ambient temperature — monthly mean daily average, °C

Per-month max and min across **seven** cities: Karachi, Hyderabad, Multan,
Faisalabad, Lahore, Peshawar, Rawalpindi/Islamabad.

```python
MONTHLY_T_LOW  = [10.0, 12.5, 17.5, 23.0, 28.0, 31.0,
                  29.5, 28.5, 27.0, 22.0, 16.0, 11.5]   # Rwp/Isl, all months
MONTHLY_T_HIGH = [19.0, 21.0, 26.0, 30.0, 33.0, 35.0,
                  34.0, 33.0, 31.0, 29.0, 24.0, 20.0]
```

Ceiling switches by month: `Kar Kar Hyd Hyd Hyd Mul Mul Mul Mul Hyd Kar Kar`.
Floor is Rawalpindi/Islamabad in all twelve months.

**Quetta excluded.** It is the coolest city year-round, but Balochistan has
negligible installed base, and as the floor it dragged every band midpoint down
by ~11% in annual damage — a bias in the central estimate, not just a wider band.

**These are NOT daily maxima.** A pack has thermal mass and tracks a smoothed
ambient; it never holds the 3 PM peak. The peak enters through `T_offset`
instead. Multan June: ambient mean 35 °C, + offset 10 → 45 °C cell; at the
offset ceiling → 57 °C cell.

Verified against published normals: implied Lahore annual mean 23.8 °C vs
published 24.0 °C.

### 2.4 Degradation coefficients

Source: Ketjoy et al., *Batteries* 2025, 11(11), 429, Table 2.

```python
R_GAS   = 8.314        # J/(mol K)
T_REF   = 298.15       # K
SOC_REF = 0.45
COEFF = dict(a_T1=0.9984, a_s1=0.955, a_s2=0.916, a_d2=0.717, a_t=2.484e-8)
```

`a_t` is **per minute** (= Xu et al.'s 4.14e-10 s⁻¹ × 60). Table 2 confirms the
input unit as "Time (minute)".

`a_T2` derived per run: `a_T2 = E_A × 1000 / R`.
`a_d1` recalibrated and sampled — see §4.

---

## 3. Parameters — d = 29

`spec = (lo, hi, dist, mode[, sigma])`. Column index is position in the unit
hypercube; both LHS and Saltelli emit `[0,1]^29` and are mapped by the same
`transform()`.

| Col | Name | Band | Dist | Mode | Reasoning |
|---|---|---|---|---|---|
| 0 | `p` | 0–1 | uniform | | Position in import envelope. Uniform = "we don't pick". |
| 1 | `q` | 0–1 | uniform | | Position in share band. |
| 2 | `T_offset` | 2–22 °C | pert | 12.0 | Cell rise above ambient: enclosure + self-heating. |
| 3–14 | `w[12]` | 0–1 | uniform | | **12 independent** monthly temperature positions. |
| 15 | `defect_2018` | 0.00–0.10 | pert | 0.03 | Defection near zero in 2018. |
| 16 | `defect_2036` | 0.30–0.85 | pert | 0.55 | Trajectory endpoint. |
| 17 | `y_mid` | 2024–2029 | pert | 2026 | Logistic midpoint. |
| 18 | `soh_retire` | 0.72–0.82 | pert | 0.78 | USABC 0.80; households tolerate below spec. |
| 19 | `soh_eol_keep` | 0.40–0.50 | pert | 0.45 | Kept-in-place floor. |
| 20 | `soh_eol_tel` | 0.38–0.45 | triang | 0.40 | Telecom floor; one anchor only. |
| 21 | `T_tel` | 22–35 °C | pert | 27 | **Flat setpoint**, all 12 months. |
| 22 | `SOC_tel` | 0.70–0.95 | pert | 0.85 | Backup floats near full. |
| 23 | `DOD_tel` | 0.20–0.50 | pert | 0.30 | Shallow, infrequent. |
| 24–25 | fork | Dirichlet(1.5, 3.0, 5.5) | | | Stick-breaking → divert/keep/direct ≈ .15/.30/.55 |
| 26 | `collection` | 0.05–0.70 | pert | 0.25 | Skewed low: LFP has poor scrap value. |
| 27 | `E_A` | 25–45 kJ/mol | normal | 32.1, σ=4 | Derives `a_T2`. |
| 28 | `a_d1` | 1.5e-5 – 3.0e-5 | uniform | | Recalibrated. See §4. |

### 3.1 Derived, not drawn

```python
defect_frac(y) = logistic(k=0.5, midpoint=y_mid), normalised s(2018)=0, s(2036)=1
n_daily(y) = 0.85 + 0.35·defect_frac(y),  capped 2.0     # EFC/day
DOD(y)     = 0.60 + 0.20·defect_frac(y)                  # ceiling 0.80 = 20% BMS floor
SOC(y)     = 0.75 − 0.10·defect_frac(y)
a_T2       = E_A × 1000 / R
```

All three duty parameters tie to **one** draw deliberately — a run cannot have
heavy defection with shallow discharges.

### 3.2 Distribution rules

- **Uniform** — position index with no preferred value, or only bounds known.
- **Truncated Gaussian** — physical quantity built by summing contributions.
- **PERT/Beta** — defensible most-likely value plus hard bounds. Correct for fractions.
- **Triangular** — one anchor and bounds, nothing more.

PERT is reparameterised Beta:
```python
a = 1 + 4*(mode-lo)/(hi-lo);  b = 1 + 4*(hi-mode)/(hi-lo)
value = lo + (hi-lo) * beta.ppf(u, a, b)
```

**Every parameter must be mapped by PPF, never re-sampled with an RNG.**
Re-sampling discards the stratification LHS exists to provide.

### 3.3 Why the fork is Dirichlet

`divert` and `keep` drawn independently can sum above 1, making direct waste
**negative** — no crash, just silently subtracted mass. Stick-breaking through
two Beta PPFs lands on the simplex by construction:

```python
divert = beta.ppf(U[:,24], a1, a2+a3)
keep   = (1-divert) * beta.ppf(U[:,25], a2, a3)
direct = 1 - divert - keep
```

Failure mode eliminated structurally, not by assertion. Costs 2 dims not 3.

**Do not use `rng.dirichlet`** — it ignores LHS positions entirely.

---

## 4. Corrections to the source model

The published equations do not work as printed. Three corrections, all verified
numerically. Each needs a methods sentence.

### 4.1 Equation (3) is quadratic in time

As printed: `f_t = t · S(T) · S(SOC) · S(t)` with `S(t) = a_t · t` — that is
`a_t · t²`. At `t = 5.256e6` min over 10 years, `f_t ≈ 690,000` and SOH = 0
within year one.

| Reading | f_t at 10 yr, 25 °C | SOH |
|---|---|---|
| t², minutes | 690,000 | 0.00 |
| t², days | 0.331 | 0.72 |
| linear, days | 0.00009 | 1.00 |
| **linear, minutes** | **0.131** | **0.88** |

Only linear-in-minutes leaves room for cycle damage to reach the published 0.80.
Use the linear form of the underlying Xu et al. model. Established by elimination.

### 4.2 T_ref = 298.15 K

Paper states 293 K and calls it 25 °C. 293.15 K is 20 °C; 25 °C is 298.15 K.
Use the temperature they meant. A 5 K shift propagates through every `S(T)`.

*(Paper also prints R as 8.314 kJ/mol·K — it's J. But they computed with J:
33000/8.314 = 3969 ≈ their fitted a_T2 = 3860.7. Cosmetic.)*

### 4.3 a_d1 recalibrated — the important one

Table 2 gives `a_d1 = 4.69e-4`. One coefficient set (not one per temperature
band), no third DOD constant. Transcription and equation form are both correct.
It still cannot reproduce the paper's own headline result.

At 25 °C over 10 years, calendar supplies `f_d ≈ 0.131`. To reach SOH 0.80,
cycling must supply ≈ 0.099 across 3,652 cycles, requiring `S(DOD) ≈ 2.8e-5`.
Equation (12) with the published value gives **6.7e-4** at DOD 0.8 — ~24× too
large.

Solving backwards: **the published coefficients reproduce the anchors at
DOD ≈ 0.06.** Their BESS does grid firming — many shallow partial cycles. The
coefficients were fitted to that duty. The stated DOD *range* was 0–95%, but the
typical interval was shallow.

Residential deep cycling at DOD 0.6–0.8 is an order of magnitude outside the
fitted regime, and Equation (12) is exponential — extrapolating an exponential
fit outside its range is exactly where empirical models break.

**Calibration procedure** (Cell 4). `f_d` is linear in `a_d1`, so this is
closed-form least squares, not an optimiser:

```
anchors:   25 °C → 0.80,  40 °C → 0.60,  60 °C → 0.40  at 10 years
duty:      CAL_SOC = 0.45 (their SOC_ref), CAL_DOD = 0.80, CAL_N = 1.0 cyc/day
a_T2:      3860.7 (paper's fitted value, not a drawn E_A)

f_d(T) = c1(T) + c2(T)·a_d1
a_d1   = Σ c2·(−ln(SOH_target) − c1) / Σ c2²
```

**Expected result: `a_d1 ≈ 2.2e-5`**, inside the `[1.5e-5, 3.0e-5]` band.

Expected fit quality — one `a_d1` serves three temperatures and the Arrhenius
curvature is fixed, so it cannot be exact:

| Anchor | Target | Model | Error |
|---|---|---|---|
| 25 °C | 0.80 | ~0.79 | −1% |
| 40 °C | 0.60 | ~0.64 | **+7%** |
| 60 °C | 0.40 | ~0.39 | −3% |

**If `a_d1` lands outside the band, STOP.** Do not widen the band to make the
assertion pass. It would mean `E_A` is centred wrong or a coefficient is
mistyped.

`CAL_DOD = 0.80` is a stated choice, not derived. Different `CAL_DOD` gives a
different `a_d1`. The value belongs in the methods paragraph.

---

## 5. Sampling

### 5.1 LHS for the band

```python
U = qmc.LatinHypercube(d=29, seed=SEED).random(n=2048)
P = transform(U)
W = run_batch(P)
```

Random sampling clumps: with 29 dimensions and a few thousand draws, some
regions get sampled repeatedly and others missed — and P10/P90 are computed from
exactly the sparse tails where clumping hurts most. LHS puts exactly one point
in each equal-probability bin of each parameter.

The model is smooth (exponentials and products, no thresholds), so LHS is near
its best case. LHS at 2,048 should beat random at 10,000.

**LHS is fixed-N.** Stratification is defined by N — you cannot run 2,048 and
append 1,000. Regenerate at the larger N. Do not write incremental-append logic.

Convergence ladder: 512 / 1024 / 2048 / 4096, compared against plain random at
matched N. Report the N settled on and the evidence. Drift in P10–P90 width
below 2% from 2048 → 4096 is the pass criterion.

### 5.2 Saltelli for Sobol — a different design

Sobol variance decomposition is defined only on the A / B / AB cross-sampled
design. **Feeding LHS or uniform draws to `sobol.analyze` returns numbers that
look like indices and are meaningless.** This is the easiest way to produce a
confidently wrong result in this project.

```python
X = sobol_sample.sample(problem, 1024, calc_second_order=False)   # 1024×31 ≈ 31,744
```

`problem` bounds are all `[0,1]` — the mapping to real values happens in
`transform()`, which **must be the same function Cell 7 uses**. If they diverge,
the band and the indices describe different models and nothing errors.

### 5.3 Reading Sobol output

- `S1` = parameter acting alone. `ST` = including interactions.
- `ST >> S1` means the parameter matters mainly through coupling.
- **Expect `ST >> S1` for temperature** — it sits in both the calendar and cycle
  terms and multiplies against SOC and DOD.
- **The 12 `w` columns split temperature-position influence twelve ways.** Each
  looks individually small even if temperature collectively dominates. Sum them
  and report the group.
- Expect timing and magnitude to separate: `T_offset`, `w`, defection params move
  `D_annual` → lifetime → slides the whole wave along time. `p` and `q` only
  scale its height.

Optional but strong: run Sobol once with everything uniform as a baseline, then
again with the real distributions. The difference between rankings is itself a
result about what the answer depends on.

---

## 6. Known bugs and fixes applied

### 6.1 HORIZON_END truncation — FIXED

**Symptom:** `AssertionError: mass not conserved: 3.35e-02 relative error,
3.352% fell past 2070`.

**Cause:** longest path is `y + L_res + L_tel`. A 2036 cohort under a cool,
shallow-cycling draw gives `L_res ≈ 10`, `L_tel ≈ 50` → arrival ~2096. Worst
case (coolest `w`, `T_offset` = 2, `a_d1` at floor, `soh_retire` 0.82 vs
`soh_eol_tel` 0.38) reaches ~2099.

**Fix:** `HORIZON_END = 2120` in Cell 2. Analysis still reports to 2050; extra
bins cost nothing.

**Also:** `_deposit()` now returns `(over, furthest_arrival)` so the assertion
message names the year needed:

```python
assert rel < 1e-9, (
    f"mass not conserved: {rel:.2e} relative error, "
    f"{lost/expected:.3%} fell past {HORIZON_END}. "
    f"Furthest arrival {furthest:.0f} — set HORIZON_END >= {furthest+5:.0f}")
```

**This is a finding, not just a bug.** A meaningful slice of the fleet, under
favourable thermal and cycling conditions routed through telecom second life,
does not become waste until the 2080s–2090s. That is the reuse-first thesis
stated quantitatively — put it in the results. It is also downstream of the
missing knee (§8), so these very long second lives are optimistic.

### 6.2 Literal `...` in the cohort loop — FIXED

A `...` placeholder was pasted into the loop body. `Ellipsis` is valid Python, so
it ran silently and left `L_res` undefined. Complete loop body:

```python
for j, y in enumerate(COHORT_YEARS):
    d = defect_frac(float(y), P["defect_2018"], P["defect_2036"], P["y_mid"])
    n_daily = np.minimum(DEFECT_MAP["n_base"] + DEFECT_MAP["n_slope"]*d,
                         DEFECT_MAP["n_cap"])
    dod     = DEFECT_MAP["dod_base"] + DEFECT_MAP["dod_slope"]*d
    soc     = DEFECT_MAP["soc_base"] + DEFECT_MAP["soc_slope"]*d
    D_res   = annual_damage(T_cell, soc, dod, n_daily, **kw)
    L_res   = years_between(1.0, P["soh_retire"],   D_res)
    L_keep  = years_between(1.0, P["soh_eol_keep"], D_res)
    m = M[:, j] * P["collection"]
    for key, arr in (("direct", y + L_res),
                     ("keep",   y + L_keep),
                     ("divert", y + L_res + L_tel)):
        o, f = _deposit(W, m * P[key], arr, run_idx)
        lost += o
        furthest = max(furthest, f)
```

---

## 7. Tests — all must pass before trusting output

| # | Cell | Test | Catches |
|---|---|---|---|
| 1 | 4 | Calibrated `a_d1` inside `[1.5e-5, 3.0e-5]` | wrong coefficients, wrong `E_A` centring |
| 2 | 4 | Monthly stepper == `D × t` to 1e-12 | licenses deleting the loop |
| 3 | 4 | Monotone in T, SOC, DOD, n | sign errors; `S(DOD)` hoisted out of month loop |
| 4 | 5 | Strictly positive on a 2000-point dense grid | spline ringing below zero |
| 5 | 5 | High > low everywhere | crossed boundaries |
| 6 | 5 | No overshoot between knots | the property PCHIP guarantees and cubic violates |
| 7 | 5 | Monotone increasing across 2031–2035 | sagging interpolation in the data void |
| 8 | 5 | Share anchors inside band | mis-specified share points |
| 9 | 6 | `divert + keep + direct == 1`, direct > 0 | fork inconsistency |
| 10 | 6 | **Mass conserved to 1e-9** | horizon truncation, any leak |

**Test 10 is load-bearing.** The model only decides *when* a tonne becomes waste,
never how much. Any leak is a bug.

**Test 6 runs on a dense grid, not the 19 cohort years** — deliberate. Cubic
ringing between 2025 and 2026 would be invisible at yearly resolution and would
surface later as a mysterious dip in the waste curve.

### Sanity ranges

- Reference-run `L_res`: **8–10 years** at typical conditions. Under 4 or over 20
  means something upstream is wrong.
- Envelope width ratio: ~2.3× (2018), ~5.7× (2025), ~4.5× (2030), ~4.8× (2036).
- Cell temperature: typical case crosses 45 °C roughly May–August. Hottest case
  is above 45 °C all year. Nothing should reach 65 °C (hardware limit).

---

## 8. Known simplifications — state in the paper, do not bury

1. **The exponential SOH model has no knee.** `SOH = exp(−f_d)` decays smoothly
   forever; real cells fall off a cliff near 70–80%. In a hand dry-run,
   1.00 → 0.78 took 8 years while 0.78 → 0.40 took 21 more at identical stress.
   Second-life durations are optimistic and the wave arrives later than reality.
   **A reviewer will look for this.**
2. **Second life is path-independent.** The telecom leg only knows the SOH it
   starts from, so two cells that reached 0.80 by different routes get identical
   remaining life. Real cells age path-dependently.
3. **Stationary climate.** Monthly profile identical every year 2018–2120. This
   is what buys the closed form. Warming would only strengthen the thesis.
4. **Defection mapping constants are reasoned, not sourced** — 0.85, 0.35, 0.60,
   0.20, 0.75, 0.10 come from sizing logic and BMS convention, not a survey.
5. **`a_d1` extrapolates from DOD ~0.06 to 0.6–0.8.** The sampled band partly but
   not fully covers this.
6. **National scale, no spatial resolution.** Climate zones were dropped;
   `w` and a wide `T_offset` absorb spatial spread. Band spans single-city
   extremes, not a population-weighted composite.
7. **12 independent `w` draws partially cancel** in the annual sum, so the output
   band is somewhat narrower than a coupled draw would give.
8. **Diurnal variation not resolved.** Cell temperature is monthly mean ambient
   plus a sampled rise. Convexity analysis showed the effect is +0.8% on annual
   damage — real but under one percent. The larger unmodelled effect is that
   enclosure heating is solar-driven and peaks *with* ambient, so true cell
   amplitude exceeds ambient amplitude.
9. **`N_TEL = 0.5` EFC/day is hardcoded**, not sampled. Telecom cycling rate was
   never specified. Sampling it would make d = 30.
10. **Single-source degradation model**, itself validated against another model's
    predictions rather than measured capacity fade.

---

## 9. Decisions taken and rejected

| Decision | Chosen | Rejected | Why |
|---|---|---|---|
| Inflow | Envelope with position draw | Point forecast | Cannot forecast Pakistani imports better than published sources |
| Spatial | National, `w` band | Three climate zones | Zone-resolved datasets don't exist cleanly |
| Cycling driver | Grid defection | Load-shedding hours | With PV present the pack cycles daily regardless of outages |
| Defection source | Banded trajectory | Battery/solar import ratio | PV imports need watts not kg; include utility-scale; no matching residential PV scenario |
| `w` coupling | 12 independent | 1 shared | User decision. Note the band-narrowing consequence |
| Temperature floor | Rwp/Islamabad | Quetta | Quetta biased midpoints down 11%; negligible installed base |
| `T_offset` | PERT(2, 12, 22) | TruncNorm(μ10, σ2) | σ=2 put +18 at 4σ — the tail was unreachable |
| DOD ceiling | 0.80 | 0.90 | 20% BMS floor; 0.90 implies discharge to 10% |
| Sampler | LHS | Plain random | Coverage; ~5× fewer runs for the same band stability |
| Fork | Dirichlet stick-breaking | Independent draws | Independent draws can sum > 1 → negative direct waste |
| Conversion | Embedded in envelope | Sampled separately | Forecast rows are already tonnes |
| Envelope caching | Precomputed once | Per-run rebuild | Only needed per-run when `conversion` was sampled |

---

## 10. Outstanding work

### Immediate
- [ ] Verify Cell 6 runs clean after the two fixes in §6
- [ ] Run Cells 7–10 end to end
- [ ] Check the 2031–2035 spline region visually

### Before writing the paper
- [ ] Decide whether `N_TEL` should be sampled (d → 30)
- [ ] Replace the share band if actual boundary data becomes available
- [ ] Run the skewed-`p` robustness variant (PERT mode 0.7, favouring the mirror
      estimate) and report the delta
- [ ] Run the uniform-baseline Sobol comparison
- [ ] Confirm temperature normals against PMD rather than the current
      cross-checked estimates

### Optional improvements
- [ ] Two-block diurnal split (hot 6 h / cool 18 h, mean-preserving). **Closed
      form survives** — damage is additive over time, so it's 24 terms instead of
      12. Effect is only +0.8%, but it converts a limitation into a methods line.
- [ ] Couple `T_offset` amplitude to solar gain (the genuinely unmodelled effect)
- [ ] Small-multiples plot of individual run trajectories to show the zigzag from
      independent `w`

---

## 11. Style and conventions

- Everything reads from Cell 3. No number appears anywhere else.
- Cells 4 and 6 are pure functions — testable in isolation, no I/O, no mutated globals.
- Parquet for tabular outputs; JSON for the ragged config.
- One `transform()`, called by both samplers. Never duplicate it.
- Figures saved to `FIG_DIR` at 150 dpi via `savefig(name)`.
- Directory selection via `pick_dir()` — tkinter with headless fallback to
  `data/` and `out/`.

## 12. Source

Ketjoy, N., Mensin, Y., Mensin, P., Kaewpanha, M., Khakhu, S.,
Chantarapongphan, C., Sulaiman, S.I. (2025). *Development of a Degradation Model
for Lifespan Prediction: A Case Study on Grid-Scale Battery Energy Storage
Systems in Thailand.* Batteries, 11(11), 429. https://doi.org/10.3390/batteries11110429

Underlying framework: Xu, B. et al. (2018). *Modeling of Lithium-Ion Battery
Degradation for Cell Life Assessment.* IEEE Trans. Smart Grid.
