"""Shared test setup: make the package importable and provide a sampler."""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lfp_waste.sampling import lhs  # noqa: E402,F401  (re-exported for the tests)
