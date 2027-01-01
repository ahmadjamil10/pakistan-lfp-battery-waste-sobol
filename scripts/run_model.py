"""Run the full analysis and write the results tables.

    python scripts/run_model.py                 # writes results/
    python scripts/run_model.py --out my_dir    # somewhere else

Takes under a minute on a laptop.
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from lfp_waste.pipeline import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results", help="output folder (default: results)")
    run(ap.parse_args().out)
