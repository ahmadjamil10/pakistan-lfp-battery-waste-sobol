"""The notebook and the package must give the same answers.

notebooks/lfp_waste_model.ipynb holds its own copy of the model code. These
checks run the notebook's definition cells (not the heavy "run" cells) and
compare the results with the lfp_waste package on a small sample. If someone
edits one copy and not the other, these checks fail.
"""

import json
import pathlib

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from lfp_waste import kernel, sampling, sensitivity  # noqa: E402

NOTEBOOK = pathlib.Path(__file__).resolve().parents[1] / "notebooks" / "lfp_waste_model.ipynb"
N_SMALL = 64


@pytest.fixture(scope="module")
def nb():
    """Namespace holding everything the notebook defines."""
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    ns = {}
    for c in cells:
        if c["cell_type"] == "code" and "run" not in c.get("metadata", {}).get("tags", []):
            exec("".join(c["source"]), ns)
    return ns


def test_notebook_draws_the_same_input_values(nb):
    """Same seed, same sample, same input values."""
    _, P_nb = nb["lhs"](N_SMALL, nb["SEED"])
    _, P_pkg = sampling.lhs(N_SMALL)
    assert P_nb.keys() == P_pkg.keys()
    for k in P_pkg:
        np.testing.assert_array_equal(P_nb[k], P_pkg[k], err_msg=k)


def test_notebook_gives_the_same_waste_curves(nb):
    """The cohort model in the notebook books the same mass into the same years."""
    _, P = sampling.lhs(N_SMALL)
    np.testing.assert_array_equal(nb["run_batch"](P), kernel.run_batch(P))


def test_notebook_gives_the_same_sobol_indices(nb):
    """The Sobol analysis in the notebook gives the same indices (small design)."""
    idx_nb, n_nb = nb["sobol_indices"](n_base=N_SMALL)
    idx_pkg, n_pkg = sensitivity.sobol_indices(n_base=N_SMALL)
    assert n_nb == n_pkg
    for out in idx_pkg:
        np.testing.assert_array_equal(idx_nb[out][["S1", "ST"]].to_numpy(),
                                      idx_pkg[out][["S1", "ST"]].to_numpy(), err_msg=out)
