"""Draw Figures 2-6 from the saved results.

    python scripts/run_model.py        # first, once
    python scripts/make_figures.py     # writes results/figures/

    python scripts/make_figures.py --docs    # also refresh docs/figures/ (README images)
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from lfp_waste import plotting as pl  # noqa: E402
from lfp_waste.config import N_RUNS  # noqa: E402
from lfp_waste.sampling import lhs  # noqa: E402

FIGURES = {
    "fig2_import_envelope": "Figure 2",
    "fig3_cell_temperature": "Figure 3",
    "fig4_second_life": "Figure 4",
    "fig5_distributions": "Figure 5",
    "fig6_sobol_heatmap": "Figure 6",
}


def main(results="results", docs=False):
    res = pathlib.Path(results)
    if not (res / "summary.parquet").exists():
        sys.exit(f"No results in {res}/. Run  python scripts/run_model.py  first.")
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)

    _, P = lhs(N_RUNS)                     # cheap: regenerates the sampled draws
    W = pd.read_parquet(res / "arisings_by_run.parquet").to_numpy()
    W_cf = pd.read_parquet(res / "arisings_no_second_life.parquet").to_numpy()
    metrics = pd.read_parquet(res / "run_metrics.parquet")
    sobol = {k: pd.read_parquet(res / f"sobol_{k}.parquet")
             for k in ("arisings_2050", "peak_year", "collected")}

    figs = {
        "fig2_import_envelope": pl.fig_import_envelope(P),
        "fig3_cell_temperature": pl.fig_cell_temperature(P),
        "fig4_second_life": pl.fig_second_life(W, W_cf),
        "fig5_distributions": pl.fig_distributions(metrics),
        "fig6_sobol_heatmap": pl.fig_sobol_heatmap(sobol),
    }
    for name, fig in figs.items():
        fig.savefig(out / f"{name}.png")
        if docs:
            (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
            fig.savefig(ROOT / "docs" / "figures" / f"{name}.png", dpi=130)
        print(f"{FIGURES[name]:9} -> {out / name}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Draw Figures 2-6 from saved results.")
    ap.add_argument("--results", default="results", help="results folder")
    ap.add_argument("--docs", action="store_true", help="also write docs/figures/")
    a = ap.parse_args()
    main(a.results, a.docs)
