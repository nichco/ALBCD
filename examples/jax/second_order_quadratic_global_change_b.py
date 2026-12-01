"""Quadratic objective with a nonlinear equality coupling two blocks, solved with ALBCD and a
second-order multiplier update whose curvature comes from a dual secant:

    min x1^2 + x2^2 - 1.5 x1 x2  s.t.  x1^2 + x2^2 = 0.25

Block 1 owns x1 and block 2 owns x2. Same problem and blocks as second_order_quadratic_global.py.

That script takes the multiplier part of a primal-dual Newton step, dl = S^-1 (P^T B^-1 q - phi)
with S = -P^T B^-1 P, where B is a quasi-Newton approximation of the Hessian of the augmented
Lagrangian over all of x. With local constraints or bounds in the blocks, B over all of x is the
wrong model for S. This script ("Change B") replaces it with the m x m curvature the block solves
measure directly, so the local constraints are accounted for inside the solves:

    If x minimizes L_mu(., y), then (x, v) with v = y + mu phi is a KKT pair of
    min f s.t. phi(x) = u (and the blocks' local constraints), u = phi(x). So v = -grad p(u),
    where p(u) is the optimal value of that problem: every converged inner loop gives a sample
    (phi, v) of a fixed, mu-independent map, and the multipliers of the original problem are
    v(0). The update is the Newton step on that map toward phi = 0,

        y  <-  v + delta,     delta = A phi,     A = SR1 approximation of grad^2 p = -dv/dphi,

    with A updated from the pairs (s, y) = (phi_k - phi_{k-1}, -(v_k - v_{k-1})) of successive
    samples. With an exact A this is y - (dphi/dy)^-1 phi, the same dual Newton step as the
    original with q = 0. A approximates grad^2 p rather than dv/dphi because SciPy's first
    scaling is positive and grad^2 p is positive definite near a solution, so directions no pair
    has explored start with curvature of the right sign.

What goes with B: the inexactness correction P^T B^-1 q and the theta acceptance test (it scores
the trial point x + du, du = -B^-1 (q + P dl)) both need an x-space model, so both are dropped,
and with them the gradient() call after every solve and the JAX phi function and its Jacobian.
The step now uses only what solve() returns. Since the step is only valid where x minimizes L_mu,
these safeguards replace the theta test:

    gate   A pair is recorded, and a step taken, only if the inner loop ended with
           optimality <= opt_tol * max(1, gate * feas / feas_tol). gate = kappa (default) accepts
           every inner loop that met its own tolerance; gate = 0 asks for the final opt_tol.
    cap    The step is taken only if ||delta|| <= cap * ||mu * phi||.
    undo   If the next inner loop ends with a larger violation, x, data, phi and y return to what
           the first-order update would have left, mu is not updated for that iteration, and the
           next steps are postponed (1, 2, 4, ... outer iterations).

The inner loop and the penalty update are ALBCD's. Run this file to solve the problem and plot
the iterates.
"""

import time
from collections import defaultdict
import numpy as np
from scipy.optimize import SR1
import modopt as mo
import jax
jax.config.update("jax_enable_x64", True) # jax defaults to float32
import jax.numpy as jnp
import matplotlib.pyplot as plt
from albcd import Subproblem
import warnings
warnings.filterwarnings("ignore")


class SecondOrderALBCD():
    """ALBCD with a dual-secant (SR1) second-order multiplier update (Change B of the standalone
    SecondOrderALBCD in second_order_quadratic_global.py). Standalone: not albcd's class.

    Parameters
    ----------
    subproblems : list of Subproblem
        One subproblem per block, solved in list order during each sweep.
    x0 : array_like
        Initial design vector.
    mu0 : array_like
        Initial penalty parameters, one per coupling constraint.
    gate : float
        Inner-loop exactness required for a pair (see the module docstring); defaults to kappa.
    cap : float
        Largest step accepted, relative to the first-order step mu * phi.
    """

    def __init__(self, subproblems, x0, mu0, max_mu=1e3, rho=1.2, tau=0.5, feas_tol=1e-3,
                 opt_tol=1e-4, max_y=1e6, max_outer_iter=100, max_inner_iter=100, kappa=10.0,
                 gate=None, cap=2.0, verbose=True):
        self.subproblems = subproblems
        self.x = np.array(x0, dtype=float)
        self.mu = np.array(mu0, dtype=float)
        self.y = np.zeros_like(self.mu)
        self.phi = None
        self.data = {}
        self.max_mu = max_mu
        self.rho = rho
        self.tau = tau
        self.feas_tol = feas_tol
        self.opt_tol = opt_tol
        self.max_y = max_y
        self.max_outer_iter = max_outer_iter
        self.max_inner_iter = max_inner_iter
        self.kappa = kappa
        self.gate = kappa if gate is None else gate
        self.cap = cap
        self.verbose = verbose
        self.success = False
        self.tf = None
        self.history = defaultdict(list)
        self.history["x"].append(self.x.copy())

        self.dual = SR1() # approximation of grad^2 p = -dv/dphi
        self.dual.initialize(self.mu.size, 'hess')
        self._last = None  # (phi, v) of the latest outer iteration that passed the gate
        self._saved = None # state to return to if the latest second-order step fails
        self._wait = 0     # outer iterations left before the next second-order step
        self._backoff = 0

    def _log(self, msg):
        if self.verbose: print(msg)

    def update_y(self):
        """Returns the new y and whether the latest second-order step was undone."""
        phi = self.phi
        v = self.y + self.mu * phi # first-order update
        feas = np.max(np.abs(phi))

        # did the latest second-order step reduce the violation?
        if self._saved is not None:
            saved, self._saved = self._saved, None
            if not feas <= max(saved["feas"], self.feas_tol):
                self.x, self.data, self.phi = saved["x"], saved["data"], saved["phi"]
                self._backoff = max(1, 2 * self._backoff)
                self._wait = self._backoff
                self.history["update"].append("undone")
                self._log(f'      second-order step undone: feasibility {feas:.3e} > {saved["feas"]:.3e}')
                return saved["y"], True
            self._backoff = 0

        y_new = v
        if self.history["optimality"][-1] <= self.opt_tol * max(1.0, self.gate * feas / self.feas_tol):
            if self._last is not None:
                self.dual.update(phi - self._last[0], self._last[1] - v)
                if self._wait > 0:
                    self._wait -= 1
                else:
                    delta = self.dual.dot(phi)
                    if np.linalg.norm(delta) <= self.cap * np.linalg.norm(self.mu * phi): # False for NaN
                        self._saved = dict(x=self.x.copy(), data=dict(self.data), phi=phi.copy(),
                                           y=np.clip(v, -self.max_y, self.max_y), feas=feas)
                        y_new = v + delta
                    else:
                        self._log(f'      step rejected: |delta| {np.linalg.norm(delta):.3e} > {self.cap} * |mu phi|, '
                                  f'first-order multiplier update')
            self._last = (phi.copy(), v.copy())

        self.history["update"].append("first_order" if self._saved is None else "second_order")
        return np.clip(y_new, -self.max_y, self.max_y), False

    def update_mu(self, phi_old):
        grow = np.abs(self.phi) > np.maximum(self.tau * np.abs(phi_old), self.feas_tol)
        return np.minimum(np.where(grow, self.rho * self.mu, self.mu), self.max_mu)

    def inner_loop(self):
        for i in range(self.max_inner_iter):
            for sub in self.subproblems:
                outputs = {}
                sub.solve(self.x, self.y, self.mu, self.data, outputs)
                self.x = outputs.pop("x")
                self.phi = np.array(outputs.pop("phi"), dtype=float).reshape(self.mu.shape)
                self.data.update(outputs)
                self.history["x"].append(self.x.copy())

            opt = max(np.linalg.norm(sub.gradient(self.x, self.y, self.mu, self.data), ord=np.inf)
                      for sub in self.subproblems)
            feas = np.max(np.abs(self.phi))
            self.history["optimality"].append(opt)
            self.history["feasibility"].append(feas)

            # inexact inner loop: loose while infeasible, opt_tol once feas reaches feas_tol
            if opt <= self.opt_tol * max(1.0, self.kappa * feas / self.feas_tol):
                break
        return opt, feas

    def solve(self):
        t0 = time.perf_counter()
        phi_old = np.full_like(self.mu, np.inf)

        for k in range(1, self.max_outer_iter + 1):
            opt, feas = self.inner_loop()
            self._log(f'outer {k:4d} | sweeps {len(self.history["optimality"]):4d} | feasibility {feas:.3e} '
                      f'| optimality {opt:.3e} | mu {np.max(self.mu):.3e}')

            if feas <= self.feas_tol and opt <= self.opt_tol:
                self.success = True
                break

            self.y, undone = self.update_y()
            if not undone: # an undone iteration has already had its penalty update
                self.mu = self.update_mu(phi_old)
            phi_old = self.phi

        self.tf = time.perf_counter() - t0
        self._log(f"{'SecondOrderALBCD converged' if self.success else 'SecondOrderALBCD failed'} after "
                  f"{k} outer iterations, {len(self.history['optimality'])} sweeps ({self.tf:.2f} s)")
        return self


class Subproblem1(Subproblem):

    def objective(self, v, other, y, mu):
        x1 = v[0]
        x2 = other[0]
        obj = jnp.squeeze(x1**2 + x2**2 - 1.5 * x1 * x2)

        g0 = -1 * (x1**2 + x2**2) + 0.5**2

        return obj + jnp.sum(y * g0) + 0.5 * jnp.sum(mu * g0**2)

    def solve(self, x, y, mu, data, outputs) -> None:
        v0 = np.asarray(self.decompose(x), dtype=float)
        other = jnp.asarray(self.other(x))

        jax_obj = lambda v: self.objective(v, other, y, mu)

        jaxprob = mo.JaxProblem(x0=v0, jax_obj=jax_obj)

        optimizer = mo.SLSQP(jaxprob, solver_options={'maxiter': 100, 'ftol': 1e-8}, turn_off_outputs=True)
        optimizer.solve()
        v_new = optimizer.results['x']

        x_new = self.recompose(x, v_new)

        # coupling constraint at the new x
        x1, x2 = x_new
        g0 = -1 * (x1**2 + x2**2) + 0.5**2

        outputs["x"] = x_new
        outputs["phi"] = np.array([g0])

    def gradient(self, x, y, mu, data) -> np.ndarray:
        # no bounds or local constraints: the residual is the gradient of the block's augmented Lagrangian
        v = jnp.asarray(self.decompose(x))
        other = jnp.asarray(self.other(x))
        return np.asarray(jax.grad(self.objective)(v, other, y, mu))


class Subproblem2(Subproblem):

    def objective(self, v, other, y, mu):
        x2 = v[0]
        x1 = other[0]
        obj = jnp.squeeze(x1**2 + x2**2 - 1.5 * x1 * x2)

        g0 = -1 * (x1**2 + x2**2) + 0.5**2

        return obj + jnp.sum(y * g0) + 0.5 * jnp.sum(mu * g0**2)

    def solve(self, x, y, mu, data, outputs) -> None:
        v0 = np.asarray(self.decompose(x), dtype=float)
        other = jnp.asarray(self.other(x))

        jax_obj = lambda v: self.objective(v, other, y, mu)

        jaxprob = mo.JaxProblem(x0=v0, jax_obj=jax_obj)

        optimizer = mo.SLSQP(jaxprob, solver_options={'maxiter': 100, 'ftol': 1e-8}, turn_off_outputs=True)
        optimizer.solve()
        v_new = optimizer.results['x']

        x_new = self.recompose(x, v_new)

        # coupling constraint at the new x
        x1, x2 = x_new
        g0 = -1 * (x1**2 + x2**2) + 0.5**2

        outputs["x"] = x_new
        outputs["phi"] = np.array([g0])

    def gradient(self, x, y, mu, data) -> np.ndarray:
        # no bounds or local constraints: the residual is the gradient of the block's augmented Lagrangian
        v = jnp.asarray(self.decompose(x))
        other = jnp.asarray(self.other(x))
        return np.asarray(jax.grad(self.objective)(v, other, y, mu))


v_init = np.array([-0.5, 1.0])

opt = SecondOrderALBCD(subproblems=[Subproblem1(index=slice(0, 1)), # owns x1
                                    Subproblem2(index=slice(1, 2))], # owns x2
                       x0=np.array(v_init),
                       mu0=np.array([1.0]),
                       max_mu=1e3,
                       rho=1.2,
                       tau=0.5,
                       feas_tol=1e-3,
                       opt_tol=1e-4,
                       max_y=1e6,
                       max_outer_iter=100,
                       max_inner_iter=100)

opt.solve()


history = np.array(opt.history["x"])
x1_history = history[:, 0]
x2_history = history[:, 1]


plt.rcParams.update({'font.size': 14})

x = np.linspace(-1.5, 1.5, 200)
y = np.linspace(-1.5, 1.5, 200)
X, Y = np.meshgrid(x, y)
Z = X**2 + Y**2 - 1.5 * X * Y
levels = np.linspace(0, max(Z.flatten()), 30)
plt.contour(X, Y, Z, levels=levels, cmap='Blues_r', alpha=0.4, linewidths=0.5)
plt.contourf(X, Y, Z, levels=levels, cmap='Blues_r', alpha=0.5)

plt.plot(x1_history, x2_history, 's-', color='tab:orange', linewidth=2.5, markersize=6, zorder=10, mec='k', label=r'$(x, y)$')
plt.plot(x1_history[-1], x2_history[-1], 's', color='#D462AD', markersize=8, zorder=11, mec='k')
plt.xlim(-1.5, 1.5)
plt.ylim(-1.5, 1.5)
plt.xlabel('x')
plt.ylabel('y')

theta = np.linspace(0, 2*np.pi, 100)
circle_x = 0.5 * np.cos(theta)
circle_y = 0.5 * np.sin(theta)
plt.plot(circle_x, circle_y, '--', color='black', linewidth=2, alpha=0.5)
plt.fill(circle_x, circle_y, color='black', alpha=0.3)

ticks = [-1, 0, 1]
plt.xticks(ticks)
plt.yticks(ticks)
plt.gca().set_aspect('equal')

plt.show()
