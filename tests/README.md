# Model checks

This folder holds 36 automated checks, written for
[pytest](https://docs.pytest.org). They confirm that the model does what the
paper says it does: mass is conserved, the battery-ageing maths matches a
month-by-month simulation, the input data is read correctly, and the sampling
uses every uncertain input exactly once. Three more confirm that the
notebook gives the same answers as the scripts.

Run them from the repository root:

```bash
pytest
```

They take about three seconds and need no saved results. A passing run ends
with `36 passed`. Terms are explained in the glossary in the main README.

## What each file checks

| File | Part of the model | Checks | What is confirmed |
|---|---|---:|---|
| `test_kernel.py` | The cohort model | 6 | Every tonne imported comes out exactly once, as waste or as material still in service at 2120 (to 1e-9). The 2120 horizon is long enough, and a 2070 horizon would not be. The same inputs always give the same outputs. Importing the package runs nothing and writes no files. |
| `test_degradation.py` | Battery ageing | 8 | The one-step formula for battery life (see `docs/METHODS.md`, Section 3) matches a month-by-month calculation. Lifetime and state of health are exact inverses. Ageing gets faster with heat, charge level, depth of discharge and cycling. The refitted ageing coefficient lies inside its sampled range, and service lives are plausible. |
| `test_envelope.py` | Import data | 8 | The interpolated imports pass through every data point and do not overshoot between them. The upper bound stays above the lower bound. Imports keep rising across the 2031–2035 gap in the data. The reported residential shares lie inside the share band. `data/import_envelope.csv` matches the numbers in the code. |
| `test_sampling.py` | Uncertain inputs | 11 | There are 32 uncertain inputs, each with a distribution and each reading its own column of the sample. The end-of-life fractions (second life, kept at home, discarded) sum to one and have the intended averages. Every distribution stays inside its bounds. |
| `test_notebook.py` | Notebook vs scripts | 3 | The notebook draws the same input values, gives the same waste curves and the same Sobol indices as the `lfp_waste` package. If you edit one copy of the model and not the other, these fail. |

`conftest.py` is pytest's shared setup file: it makes the `lfp_waste` package
importable for the checks.

## If a check fails

Each check's docstring says in one sentence what it protects. A failure after
a change to the model usually means the change alters the paper's results, so
compare against the reference results before going further
(see the main README, "Reproducing the paper").
