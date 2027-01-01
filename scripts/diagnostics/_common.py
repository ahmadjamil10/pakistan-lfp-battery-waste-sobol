"""Shared setup for the diagnostic scripts."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "diagnostics"


def out_path(name):
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / f"{name}.png"
