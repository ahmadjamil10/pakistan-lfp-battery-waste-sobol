"""
FORGE 2026 — Cell 2: imports, directory pickers, config, transform

The transform() function defined here is called by BOTH the LHS Monte Carlo
and the Saltelli Sobol design. One definition, two callers. If they ever
diverge, the uncertainty band and the sensitivity indices describe two
different models and nothing will raise an error.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import beta, norm, truncnorm, triang, qmc
from scipy.interpolate import PchipInterpolator
import matplotlib.pyplot as plt

# ══ RUN CONFIG ════════════════════════════════════════════════════════
SEED          = 20260101
N_RUNS        = 2048
N_DIM         = 29            # 15 scalar + 12 monthly w + 2 fork
HORIZON_START = 2018
HORIZON_END   = 2070          # NOT 2050 — keep and telecom streams land past 2060

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ══ DIRECTORY PICKERS ═════════════════════════════════════════════════
def pick_dir(title, default):
    """tkinter directory picker. Falls back to `default` when there is no
    display (Colab, SSH, CI) or when the user cancels."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askdirectory(title=title, initialdir=str(Path.cwd()))
        root.destroy()
        if path:
            return Path(path)
        print(f"  cancelled  ->  {default}")
    except Exception as exc:
        print(f"  tkinter unavailable ({type(exc).__name__})  ->  {default}")
    return Path(default)


IN_DIR  = pick_dir("Select INPUT directory", "data")
OUT_DIR = pick_dir("Select OUTPUT directory", "out")
FIG_DIR = OUT_DIR / "fig"
for _d in (IN_DIR, OUT_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

print(f"IN   {IN_DIR.resolve()}")
print(f"OUT  {OUT_DIR.resolve()}")


# ══ I/O HELPERS ═══════════════════════════════════════════════════════
def save(df, name):
    df.to_parquet(OUT_DIR / f"{name}.parquet")
    return df


def load(name):
    return pd.read_parquet(OUT_DIR / f"{name}.parquet")


def savefig(name):
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


# ══ INVERSE-CDF MAPPERS ═══════════════════════════════════════════════
# LHS and Saltelli both emit points in [0,1]^d. Every parameter must be
# mapped through its PPF, never re-sampled with an RNG — re-sampling
# discards the stratification that LHS exists to provide.

def _uniform(u, lo, hi, mode=None):
    return lo + u * (hi - lo)


def _pert(u, lo, hi, mode):
    a = 1.0 + 4.0 * (mode - lo) / (hi - lo)
    b = 1.0 + 4.0 * (hi - mode) / (hi - lo)
    return lo + (hi - lo) * beta.ppf(u, a, b)


def _triang(u, lo, hi, mode):
    return triang.ppf(u, c=(mode - lo) / (hi - lo), loc=lo, scale=hi - lo)


def _truncnorm(u, lo, hi, mode, sigma):
    a, b = (lo - mode) / sigma, (hi - mode) / sigma
    return truncnorm.ppf(u, a, b, loc=mode, scale=sigma)


def _normal(u, lo, hi, mode, sigma):
    return np.clip(norm.ppf(u, loc=mode, scale=sigma), lo, hi)


_DISPATCH = {"uniform": _uniform, "pert": _pert, "triang": _triang}


def map_unit(u, spec):
    """spec = (lo, hi, dist, mode[, sigma])"""
    lo, hi, dist, mode = spec[0], spec[1], spec[2], spec[3]
    if dist == "truncnorm":
        return _truncnorm(u, lo, hi, mode, spec[4])
    if dist == "normal":
        return _normal(u, lo, hi, mode, spec[4])
    return _DISPATCH[dist](u, lo, hi, mode)


# ══ TRANSFORM ═════════════════════════════════════════════════════════
# Reads BANDS / PARAM_ORDER / W_COLS / FORK_COLS / FORK_ALPHA / R_GAS
# from Cell 3. Only *called* from Cell 9 onward, so notebook order is fine.

def transform(U):
    """(n, 29) unit hypercube  ->  dict of parameter arrays."""
    U = np.atleast_2d(np.asarray(U, dtype=float))
    assert U.shape[1] == N_DIM, f"expected {N_DIM} columns, got {U.shape[1]}"
    U = np.clip(U, 1e-9, 1 - 1e-9)          # keep PPFs off the infinities
    P = {}

    for name, col in PARAM_ORDER.items():
        P[name] = map_unit(U[:, col], BANDS[name])

    # 12 independent monthly temperature positions, plain uniform on [0,1]
    P["w"] = U[:, W_COLS]                                    # (n, 12)

    # Three-way fork by stick-breaking -> exact Dirichlet(a1, a2, a3).
    # Guarantees divert + keep + direct == 1, so `direct` can never go
    # negative. This removes the failure mode structurally rather than by
    # assertion or rejection sampling.
    a1, a2, a3 = FORK_ALPHA
    divert = beta.ppf(U[:, FORK_COLS[0]], a1, a2 + a3)
    keep   = (1.0 - divert) * beta.ppf(U[:, FORK_COLS[1]], a2, a3)
    P["divert"] = divert
    P["keep"]   = keep
    P["direct"] = 1.0 - divert - keep

    # a_T2 is DERIVED, not drawn: Arrhenius slope = E_A / R
    P["a_T2"] = P["E_A"] * 1000.0 / R_GAS
    return P


print(f"Cell 2 OK — seed {SEED}, {N_RUNS} runs, d = {N_DIM}")
