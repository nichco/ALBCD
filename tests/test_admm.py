"""Test of ADMM on the two-block problem of test_albcd.py."""

import numpy as np

from albcd import ADMM
from test_albcd import A, B, blocks


def test_converges_to_known_solution():
    opt = ADMM(blocks(), np.zeros(2), 1.0, n_con=1, feas_tol=1e-9, opt_tol=1e-9, verbose=False).solve()
    assert opt.success
    np.testing.assert_allclose(opt.x, [(A + B) / 2] * 2, atol=1e-6)
    np.testing.assert_allclose(opt.y, [A - B], atol=1e-6)
