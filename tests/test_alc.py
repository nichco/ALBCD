"""Tests of ALC on the two-block problem of test_albcd.py."""

import numpy as np

from albcd import ALC, initial_penalty
from test_albcd import A, B, blocks


def objective(x, data):
    return (x[0] - A) ** 2 + (x[1] - B) ** 2


def test_converges_to_known_solution():
    opt = ALC(blocks(), np.zeros(2), np.ones(1), objective, phi0=np.zeros(1), feas_tol=1e-8,
              inner_tol=1e-14, verbose=False).solve()
    assert opt.success
    np.testing.assert_allclose(opt.x, [(A + B) / 2] * 2, atol=1e-5)
    np.testing.assert_allclose(opt.y, [A - B], atol=1e-5)


def test_initial_penalty():
    # with v = 0 and a tiny penalty the blocks go to their targets, so q_hat = A - B
    mu0 = initial_penalty(blocks(), np.zeros(2), 1, objective, phi0=np.zeros(1), mu_small=1e-8,
                          inner_tol=1e-14, alpha=0.1)
    np.testing.assert_allclose(mu0, 2 * 0.1 * objective(np.zeros(2), {}) / (A - B) ** 2, rtol=1e-6)
