"""
FORGE 2026 — Cell 1: install
Run once per environment.
"""

# In a notebook, run this as a cell:
#   !pip install -q pandas numpy scipy matplotlib SALib pyarrow

import subprocess, sys

PKGS = ["pandas", "numpy", "scipy", "matplotlib", "SALib", "pyarrow"]

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *PKGS])
print("Cell 1 OK —", ", ".join(PKGS))
