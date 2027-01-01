"""Which part of the import envelope matters? Sobol decomposition of total mass.

The envelope position bundles three sources of uncertainty: the customs vs
mirror record (2018-2025), the choice between forecast scenarios (2026-2036)
and the pack mass per kWh. This script separates them (28,672 evaluations).

    python scripts/decompose_envelope.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from lfp_waste.sensitivity import envelope_decomposition, envelope_total_mass  # noqa: E402

LABELS = {"p_rec": "Import record 2018-2025", "p_fcst": "Forecast scenario",
          "p_conv": "Pack mass per kWh", "q_resid": "Residential share residual",
          "zeta": "Reporting-noise amplitude"}


def at(pr, pf, pc):
    return envelope_total_mass(np.array([pr]), np.array([pf]), np.array([pc]),
                               np.array([0.5]), np.array([0.0]))[0]


print("One source at a time, the others at their centre (cumulative mass, kt):")
for name, f in (("Import record 2018-2025", lambda v: at(v, .5, .5)),
                ("Forecast scenario", lambda v: at(.5, v, .5)),
                ("Pack mass per kWh", lambda v: at(.5, .5, v))):
    lo, hi = f(0.0), f(1.0)
    print(f"  {name:26} {lo:7,.0f} -> {hi:7,.0f}   swing {hi - lo:6,.0f}")

idx, n = envelope_decomposition()
print(f"\nSobol indices of cumulative mass ({n:,} evaluations):")
print(f"  {'source':28}{'S1':>8}{'ST':>8}")
for _, r in idx.iterrows():
    print(f"  {LABELS[r.param]:28}{r.S1:8.3f}{r.ST:8.3f}")
