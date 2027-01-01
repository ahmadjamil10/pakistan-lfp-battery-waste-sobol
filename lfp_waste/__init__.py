"""lfp_waste: end-of-life waste from residential LFP home batteries in Pakistan.

A cohort-based material flow model with Latin hypercube uncertainty
propagation and Sobol sensitivity analysis.

Modules
-------
config       seed, sample sizes, time axes
inputs       every input number and its source
sampling     unit hypercube -> parameters (`transform`, `lhs`)
degradation  battery ageing and closed-form service life
envelope     yearly import and residential-share curves
kernel       cohorts -> end-of-life fork -> waste by year (`run_batch`)
results      percentiles, headline metrics, convergence study
sensitivity  Sobol indices (`sobol_indices`, `envelope_decomposition`)
pipeline     the full analysis written to disk (`run`)
plotting     figure style and the paper's figures
"""

__version__ = "1.0.0"
