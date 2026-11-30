# Distribution Statement A. Approved for public release: distribution is unlimited. Approved AFRL-2026-1671 28-09-2026.

"""Consensus form of min x1^2 + x2^2 - 1.5 x1 x2  s.t.  x1^2 + x2^2 >= 0.25, solved with QNALBCD.

Each block owns a copy of (x1, x2) and handles the circle constraint locally; the
coupling constraints force the two copies to agree.

QNALBCD is ALBCD (a block coordinate descent inner loop, then a multiplier update and ALBCD's
penalty update) with the multiplier update replaced by a combined primal-dual Newton step; when
the step is rejected, the iteration is ALBCD's. QNALBCD never touches the local constraints: the Newton step
sees only the objective and the coupling constraints, and the circle reaches it only
through the blocks' gradient() (each block's residual includes its constraint term).

Gradients and Hessians come from JAX. Run this file to solve the problem and plot the iterates.
"""

import time
from collections import defaultdict
import numpy as np
import modopt as mo
import jax
jax.config.update("jax_enable_x64", True) # jax defaults to float32
import jax.numpy as jnp
import matplotlib.pyplot as plt
from albcd import Subproblem
import warnings
warnings.filterwarnings("ignore")


class QNALBCD():
    """ALBCD with its multiplier update replaced by a combined primal and dual (Newton) update.

    Each outer iteration runs ALBCD's inner loop: Gauss-Seidel sweeps over the blocks until the
    optimality is below opt_tol * max(1, kappa * feasibility / feas_tol). The update is then a
    Newton step on grad_u L = 0, phi(u) = 0,

        [B   P] [du]     [q  ]
        [P^T 0] [dl] = - [phi],

    solved through the Schur complement S = -P^T B^-1 P:

        dl = S^-1 (P^T B^-1 q - phi),    du = -B^-1 (q + P dl).

    L is the augmented Lagrangian f + y^T phi + 1/2 sum(mu phi^2). q = grad_u L at the x where the
    inner loop ends, assembled from the blocks' gradient() (which include any local constraint
    terms, so QNALBCD never needs the blocks' local constraints). B = Hessian of L, with each
    eigenvalue replaced by its absolute value, floored at eig_tol * max|eigenvalue|, so that it is
    positive definite (B is unchanged where it is already positive definite). P is the transposed
    Jacobian of phi.

    After each outer iteration the penalty is updated as in ALBCD: mu grows by rho for each
    constraint whose violation did not drop below max(tau * previous violation, feas_tol), up to
    max_mu. The multipliers are clipped to [-max_y, max_y], as in ALBCD.

    globalization() accepts the full step if it reduces theta = max(|blocks' gradient() at zero
    penalty|, |phi|) by the factor accept; otherwise x is kept and y takes ALBCD's first-order
    update y + mu phi. Since the inner loop has converged, a rejected step makes the outer
    iteration exactly ALBCD's, so the method falls back to ALBCD whenever the Newton step fails.

    Parameters
    ----------
    subproblems : list of Subproblem
        One subproblem per block, solved in list order during each sweep.
    x0 : array_like
        Initial design vector.
    mu0 : array_like
        Initial penalty parameters, one per coupling constraint.
    f : callable
        JAX function of the full x: the objective.
    phi : callable
        JAX function of the full x: the coupling constraints.
    """

    def __init__(self, subproblems, x0, mu0, f, phi, max_mu=1e3, rho=1.2, tau=0.5, feas_tol=1e-3,
                 opt_tol=1e-4, max_y=1e6, max_outer_iter=100, max_inner_iter=100, kappa=10.0,
                 eig_tol=1e-6, accept=0.9, verbose=True):
        self.subproblems = subproblems
        self.x = np.array(x0, dtype=float)
        self.mu = np.array(mu0, dtype=float)
        self.y = np.zeros_like(self.mu)
        self.f = f
        self.phi_fun = phi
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
        self.eig_tol = eig_tol
        self.accept = accept
        self.verbose = verbose
        self.success = False
        self.tf = None
        self.history = defaultdict(list)
        self.history["x"].append(self.x.copy())

    def lagrangian(self, x, y):
        phi = self.phi_fun(x)
        return self.f(x) + y @ phi + 0.5 * jnp.sum(self.mu * phi**2)

    def hessian(self, x, y):
        """Exact Hessian of the augmented Lagrangian w.r.t. x (to be replaced by an approximation)."""
        return np.asarray(jax.hessian(self.lagrangian)(x, y))

    def step(self):
        x, y = jnp.asarray(self.x), jnp.asarray(self.y)

        q = np.zeros(self.x.size)
        for sub in self.subproblems: # each block's Lagrangian gradient at the end of the inner loop
            q[sub.index] = sub.gradient(self.x, self.y, self.mu, self.data)

        # make B positive definite: flip negative eigenvalues to |eig|, floored at eig_tol * max|eig|
        B = self.hessian(x, y)
        eig, V = np.linalg.eigh(B)
        floor = self.eig_tol * np.max(np.abs(eig))
        eig_pd = np.maximum(np.abs(eig), floor)
        self.history["min_eig"].append(eig.min())
        if eig.min() < floor and self.verbose:
            print(f'      flipping eigenvalues of B: min {eig.min():.3e} -> {eig_pd.min():.3e}')
        B = (V * eig_pd) @ V.T

        phi = np.asarray(self.phi_fun(x))
        P = np.asarray(jax.jacobian(self.phi_fun)(x)).T

        Binv_q = np.linalg.solve(B, q)
        Binv_P = np.linalg.solve(B, P)
        S = -P.T @ Binv_P
        dl = np.linalg.solve(S, P.T @ Binv_q - phi)
        du = -(Binv_q + Binv_P @ dl)
        return du, dl

    def globalization(self, du, dy):
        """Accept/reject test for the Newton step (du, dy), using only the blocks' gradient() and phi.

        theta(x, lam) = max(|r|_inf, |phi(x)|_inf), where r stacks the blocks' stationarity residuals
        gradient(x, lam, 0) with the penalty set to zero. That is the residual of the original problem:
        a full step leaves an O(|du|^2) error in a curved constraint, and with mu > 0 the residual
        would multiply it by mu. The current point is measured with yhat = y + mu phi, for which
        gradient(x, yhat, 0) = gradient(x, y, mu); the trial point with y + dy. The step is accepted
        if theta(x + du, y + dy) <= accept * theta(x, yhat) (a NaN step is rejected).
        """
        def theta(x, lam):
            r = [sub.gradient(x, lam, np.zeros_like(self.mu), self.data) for sub in self.subproblems]
            return np.max(np.abs(np.concatenate(r + [np.asarray(self.phi_fun(jnp.asarray(x)))])))

        theta_old = theta(self.x, self.y + self.mu * self.phi)
        theta_new = theta(self.x + du, self.y + dy)
        accepted = theta_new <= self.accept * theta_old
        self.history["accepted"].append(accepted)
        if not accepted and self.verbose:
            print(f'      step rejected: theta {theta_new:.3e} > {self.accept} * {theta_old:.3e}, '
                  f'first-order multiplier update')
        return accepted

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
        log = print if self.verbose else lambda *args: None
        phi_old = np.full_like(self.mu, np.inf)

        for k in range(1, self.max_outer_iter + 1):
            opt, feas = self.inner_loop()
            self.history["mu"].append(self.mu.copy())
            log(f'outer {k:4d} | sweeps {len(self.history["optimality"]):4d} | feasibility {feas:.3e} '
                f'| optimality {opt:.3e} | mu {np.max(self.mu):.3e}')

            if feas <= self.feas_tol and opt <= self.opt_tol:
                self.success = True
                break

            du, dy = self.step()
            if self.globalization(du, dy):
                self.x = self.x + du
                self.y = np.clip(self.y + dy, -self.max_y, self.max_y)
            else: # ALBCD's first-order update, no primal update: the outer iteration is ALBCD's
                self.y = np.clip(self.y + self.mu * self.phi, -self.max_y, self.max_y)
            self.mu = self.update_mu(phi_old) # ALBCD's penalty update, after the multiplier update
            phi_old = self.phi
            self.history["x"].append(self.x.copy())

        self.tf = time.perf_counter() - t0
        log(f"{'QNALBCD converged' if self.success else 'QNALBCD failed'} after {k} outer iterations, "
            f"{len(self.history['optimality'])} sweeps ({self.tf:.2f} s)")
        return self


class Subproblem1(Subproblem):

    cl = 0.5**2 # lower bound of the local constraint

    def objective(self, v, other, y, mu):
        x1_1, x2_1 = v[0], v[1]
        x1_2, x2_2 = other[0], other[1]
        obj = jnp.squeeze(x1_1**2 + x2_1**2 - 1.5 * x1_1 * x2_1)

        c_1 = x1_1 - x1_2
        c_2 = x2_1 - x2_2
        c = jnp.array([c_1, c_2])

        return obj + y.T @ c + 0.5 * c.T @ jnp.diag(mu) @ c

    def local_constraints(self, v):
        x1_1, x2_1 = v[0], v[1]
        con = x1_1**2 + x2_1**2
        return con.flatten()

    def solve(self, x, y, mu, data, outputs) -> None:
        v0 = np.asarray(self.decompose(x), dtype=float)
        other = jnp.asarray(self.other(x))

        jax_obj = lambda v: self.objective(v, other, y, mu)

        jaxprob = mo.JaxProblem(x0=v0, jax_obj=jax_obj, jax_con=self.local_constraints, cl=self.cl, cu=np.inf, order=1)

        optimizer = mo.SLSQP(jaxprob, solver_options={'maxiter': 100, 'ftol': 1e-8}, turn_off_outputs=True)
        optimizer.solve()
        v_new = optimizer.results['x']

        # Cache SLSQP's own converged multipliers and this block's (other-
        # independent) constraint Jacobian at the solution, so gradient() can reuse them
        self._multipliers = optimizer.results['multipliers']
        self._jac_con = jax.jacobian(self.local_constraints)(jnp.asarray(v_new))

        x_new = self.recompose(x, v_new)

        # coupling constraints at the new x
        x1_1, x2_1, x1_2, x2_2 = x_new
        c_1 = x1_1 - x1_2
        c_2 = x2_1 - x2_2

        outputs["x"] = x_new
        outputs["phi"] = np.array([c_1, c_2])

    def gradient(self, x, y, mu, data) -> np.ndarray:

        v = jnp.asarray(self.decompose(x))
        other = jnp.asarray(self.other(x))
        grad_f = jax.grad(self.objective)(v, other, y, mu)

        grad_f = np.asarray(grad_f)
        jac_con = np.atleast_2d(np.asarray(self._jac_con))
        multipliers = np.asarray(self._multipliers)
        resid = grad_f - jac_con.T @ multipliers
        return resid


class Subproblem2(Subproblem):

    cl = 0.5**2 # lower bound of the local constraint

    def objective(self, v, other, y, mu):
        x1_2, x2_2 = v[0], v[1]
        x1_1, x2_1 = other[0], other[1]
        obj = jnp.squeeze(x1_2**2 + x2_2**2 - 1.5 * x1_2 * x2_2)

        c_1 = x1_1 - x1_2
        c_2 = x2_1 - x2_2
        c = jnp.array([c_1, c_2])

        return obj + y.T @ c + 0.5 * c.T @ jnp.diag(mu) @ c

    def local_constraints(self, v):
        x1_2, x2_2 = v[0], v[1]
        con = x1_2**2 + x2_2**2
        return con.flatten()

    def solve(self, x, y, mu, data, outputs) -> None:
        v0 = np.asarray(self.decompose(x), dtype=float)
        other = jnp.asarray(self.other(x))

        jax_obj = lambda v: self.objective(v, other, y, mu)

        jaxprob = mo.JaxProblem(x0=v0, jax_obj=jax_obj, jax_con=self.local_constraints, cl=self.cl, cu=np.inf, order=1)

        optimizer = mo.SLSQP(jaxprob, solver_options={'maxiter': 100, 'ftol': 1e-8}, turn_off_outputs=True)
        optimizer.solve()
        v_new = optimizer.results['x']

        # Cache SLSQP's own converged multipliers and this block's (other-
        # independent) constraint Jacobian at the solution, so gradient() can reuse them
        self._multipliers = optimizer.results['multipliers']
        self._jac_con = jax.jacobian(self.local_constraints)(jnp.asarray(v_new))

        x_new = self.recompose(x, v_new)

        # coupling constraints at the new x
        x1_1, x2_1, x1_2, x2_2 = x_new
        c_1 = x1_1 - x1_2
        c_2 = x2_1 - x2_2

        outputs["x"] = x_new
        outputs["phi"] = np.array([c_1, c_2])

    def gradient(self, x, y, mu, data) -> np.ndarray:

        v = jnp.asarray(self.decompose(x))
        other = jnp.asarray(self.other(x))
        grad_f = jax.grad(self.objective)(v, other, y, mu)

        grad_f = np.asarray(grad_f)
        jac_con = np.atleast_2d(np.asarray(self._jac_con))
        multipliers = np.asarray(self._multipliers)
        resid = grad_f - jac_con.T @ multipliers
        return resid


def objective(x):
    # sum of the two blocks' objectives
    x1_1, x2_1, x1_2, x2_2 = x[0], x[1], x[2], x[3]
    return (x1_1**2 + x2_1**2 - 1.5 * x1_1 * x2_1) + (x1_2**2 + x2_2**2 - 1.5 * x1_2 * x2_2)


def phi(x):
    x1_1, x2_1, x1_2, x2_2 = x[0], x[1], x[2], x[3]
    return jnp.array([x1_1 - x1_2, x2_1 - x2_2])


v_init = np.array([-0.5, 1.0, -0.5, 1.0])

opt = QNALBCD(subproblems=[Subproblem1(index=slice(0, 2)), # owns [x1_1, x2_1]
                           Subproblem2(index=slice(2, 4))], # owns [x1_2, x2_2]
              x0=np.array(v_init),
              mu0=np.array([10.0, 10.0]),
              max_mu=1e3,
              rho=1.2,
              tau=0.5,
              f=objective,
              phi=phi,
              feas_tol=1e-3,
              opt_tol=1e-4,
              max_y=1e6,
              max_outer_iter=100,
              max_inner_iter=100)

opt.solve()


history = np.array(opt.history["x"])
x1_1_history = history[:, 0]
x2_1_history = history[:, 1]
x1_2_history = history[:, 2]
x2_2_history = history[:, 3]

plt.rcParams.update({'font.size': 14})

x = np.linspace(-1.5, 1.5, 200)
y = np.linspace(-1.5, 1.5, 200)
X, Y = np.meshgrid(x, y)
Z = X**2 + Y**2 - 1.5 * X * Y
levels = np.linspace(0, max(Z.flatten()), 30)
plt.contour(X, Y, Z, levels=levels, cmap='Blues_r', alpha=0.4, linewidths=0.5)
plt.contourf(X, Y, Z, levels=levels, cmap='Blues_r', alpha=0.5)

plt.plot(x1_1_history, x2_2_history, 's-', color='tab:orange', linewidth=2.5, markersize=6, zorder=10, mec='k', label=r'$(x_1, y_2)$')
plt.plot(x1_2_history, x2_1_history, 'o-', color='tab:purple', linewidth=2.5, markersize=6, zorder=10, mec='k', label=r'$(x_2, y_1)$')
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
plt.legend()
plt.gca().set_aspect('equal')

plt.show()
