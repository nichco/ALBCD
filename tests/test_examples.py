"""Run the small ALBCD example scripts and compare each solution with the known optimum.

Skipped unless matplotlib, modopt (LSDOlab) and the example's autodiff backend (jax or torch)
are installed, so these run locally but not on GitHub.
"""

import runpy
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
R = np.sqrt(2) / 4  # x1^2 + x2^2 - 1.5 x1 x2 on the circle of radius 0.5 is minimized at x1 = x2 = +-R

# example file -> solution reached from the example's x0
SOLUTIONS = {
    "quadratic_global_linear.py": [0, 0, 0],
    "quadratic_global_circle.py": [R, 0, R],
    "quadratic_consensus_circle.py": [R, R, R, R],
    "quadratic_consensus_linear.py": [0, 0, 0, 0],
    "rosenbrock_consensus.py": [-0.4536, 0.2105] * 2,  # a local minimum; the global one is (1, 1)
}


@pytest.mark.parametrize("backend, folder", [("jax", "jax"), ("torch", "pytorch")])
@pytest.mark.parametrize("name", SOLUTIONS)
def test_example(name, backend, folder):
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("modopt")
    pytest.importorskip(backend)
    matplotlib.use("Agg")  # plt.show() returns immediately; set after modopt, which selects TkAgg

    opt = runpy.run_path(str(EXAMPLES / folder / name))["opt"]
    matplotlib.pyplot.close("all")
    assert opt.success
    np.testing.assert_allclose(opt.x, SOLUTIONS[name], atol=5e-3)
