"""Run settings shared by every module: seed, sample sizes and time axes."""

import numpy as np

SEED = 20260101          # one seed for the whole pipeline
N_RUNS = 2048            # Latin hypercube runs for the uncertainty bands
N_SOBOL = 4096           # Saltelli base sample (power of two); N_SOBOL * (N_DIM + 2) runs
N_DIM = 32               # sampled inputs: 30 scalar parameters + 2 fork coordinates

# Waste is booked into calendar years 2018-2120. Packs kept at home or given a second life in
# telecom sites can reach end of life in the 2080s-2090s under long-life draws;
# a shorter horizon would cut that mass off and break mass conservation.
HORIZON_START = 2018
HORIZON_END = 2120
YEAR_AXIS = np.arange(HORIZON_START, HORIZON_END + 1)
N_YEARS = len(YEAR_AXIS)

COHORT_YEARS = np.arange(2018, 2037)     # 19 import cohorts, 2018-2036

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
