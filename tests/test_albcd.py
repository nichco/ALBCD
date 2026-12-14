"""Tests of the ALBCD core on a two-block problem with closed-form block solves.

    min (x0 - a)^2 + (x1 - b)^2  s.t.  phi = x0 - x1 = 0

has the solution x0 = x1 = (a + b) / 2 with multiplier y = a - b.
"""

import numpy as np

from albcd import ALBCD, Subproblem

A, B = 1.0, 3.0


class Block(Subproblem):
    """Minimizes (v - target)^2 + y * phi + mu / 2 * phi^2 over this block's entry v."""

    def __init__(self, index, target):
        self.target = target
        self.sign = 1.0 if index == 0 else -1.0  # d(phi)/dv
        super().__init__(index)

    def solve(self, x, y, mu, data, outputs):
        v = (2 * self.target - self.sign * y[0] + mu[0] * self.other(x)[0]) / (2 + mu[0])
        outputs["x"] = self.recompose(x, v)
        outputs["phi"] = np.array([outputs["x"][0] - outputs["x"][1]])

    def gradient(self, x, y, mu, data):
        phi = x[0] - x[1]
        return np.atleast_1d(2 * (x[self.index] - self.target) + self.sign * (y[0] + mu[0] * phi))


def blocks():
    return [Block(0, A), Block(1, B)]


def make_solver(**kwargs):
    return ALBCD(blocks(), np.zeros(2), mu0=np.ones(1), feas_tol=1e-8, opt_tol=1e-10,
                 max_inner_iter=100, verbose=False, **kwargs)


def test_converges_to_known_solution():
    opt = make_solver().solve()
    assert opt.success
    np.testing.assert_allclose(opt.x, [(A + B) / 2] * 2, atol=1e-6)
    np.testing.assert_allclose(opt.y, [A - B], atol=1e-6)


def test_reports_failure():
    assert not make_solver(max_outer_iter=2).solve().success


def test_subproblem_helpers():
    sub = Subproblem(slice(1, 3))
    x = np.array([0.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(sub.decompose(x), [1, 2])
    np.testing.assert_array_equal(sub.other(x), [0, 3])
    np.testing.assert_array_equal(sub.recompose(x, [5, 6]), [0, 5, 6, 3])
