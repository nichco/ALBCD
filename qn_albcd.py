"""Quasi-Newton ALBCD (QNALBCD), after qn_albcd_theory.tex.

ALBCD's first-order multiplier update lambda <- lambda + M phi is replaced by a quasi-Newton step in both the
primal variables u and the multipliers lambda (x and y in the code), globalized by a trust region on the dual
function d(lambda), the augmented Lagrangian at the inner solution. ALBCD's Gauss-Seidel inner loop is kept as the
corrector. Whenever the quasi-Newton model fails, ALBCD's own step is taken.

Notation. The coupling constraints are phi(u) = 0, with multipliers lambda and penalties mu (M = diag(mu)); the
active local constraints of the blocks are psi(u) = 0, with multipliers sigma. Each block's solve() returns, with
its solution (the only additions to the block interface),
  outputs["active"]  a mask over its local constraints in a fixed order,
  outputs["sigma"]   the multipliers of the active ones, in the convention L_i = AL - sigma^T c_i,
  outputs["hess"]    the Hessian H_i of L_i in the block's own variables (the augmented Lagrangian AL included),
  outputs["jac"]     the Jacobian G_i of its active constraints c_i.

Secant pairs. An inner solution v = (u, sigma) at (lambda, mu) satisfies grad f + grad phi^T yhat + grad psi^T sigma
= 0 and psi = 0, where yhat = lambda + M phi(u) is ALBCD's next multiplier. Two inner solutions with the same
active set therefore satisfy (exactly for quadratic programs)

    A0 s = y,    s = v+ - v_k,    y = (-grad phi(u_k)^T (yhat+ - yhat_k), 0),

with the penalty-free KKT matrix A0 = [[grad^2 L0, grad psi^T], [grad psi, 0]], L0 = f + yhat^T phi + sigma^T psi.
B approximates A0, and B + P^T M P the subproblem's KKT matrix A = A0 + P^T M P. B starts from the blocks,

    B0 = blockdiag([[H_i - P_i^T M P_i, -G_i^T], [-G_i, 0]]),    P_i = grad phi restricted to block i,

so B0 + P^T M P holds each block's own KKT matrix on its diagonal and the exact penalty coupling P_i^T M P_j off
it; only the curvature of f + yhat^T phi across blocks is missing. A symmetric-rank-one (SR1) update with each pair
of accepted inner solutions supplies it. A reset (a change of active set, or a rejection) rebuilds B0 at the next
accepted point. Because lambda and mu enter only through yhat, v is also the inner solution at
(lambda - (mu+ - mu) phi, mu+): when ALBCD's penalty rule raises mu, the current point is re-expressed at the new
penalty, and B stays valid.

Step. With P = [grad phi(u_k), 0], the Newton system [[A, P^T], [P, 0]] (dv, dlam) = -(0, phi) gives

    dlam_N = -S^-1 phi,    dv = -A^-1 P^T dlam,    S = -P A^-1 P^T,

or equivalently lambda_k + dlam_N = yhat_k + (P A0^-1 P^T)^-1 phi: ALBCD's update plus a penalty-free Newton
correction. S models the Hessian of d, which is <= 0 at an inner minimizer and >= -M^-1 if grad^2 L0 is positive
semidefinite on null(grad psi). The eigenvalues of M^1/2 S M^1/2 are clipped to [-1, -eps] (giving S_hat), which
keeps the predicted increase of d, pred = phi_k^T dlam + 1/2 dlam^T S_hat dlam, positive (before the max_y
projection). The multiplier step interpolates between ALBCD's update dlam_F = M phi and the clipped Newton step
dlam_N = -S_hat^-1 phi,

    dlam = dlam_F + alpha (dlam_N - dlam_F),    alpha = min(1, Delta / |dlam_N - dlam_F|),

and the trial inner solve at lambda_k + dlam is warm-started at u_k + du. Without B (S_hat = -M^-1, du = 0), the
step is ALBCD's outer iteration.

Trust region. The actual increase of d is the trapezoid rule on grad d = phi, ared = 1/2 (phi_k + phi+)^T dlam,
exact for a quadratic d. A model step is accepted if ared / pred > eta. The radius Delta (initially |M phi_0|; if
phi_0 = 0 it stays 0 and every step keeps ALBCD's multiplier update) shrinks by 4 if the ratio is below 1/4, and
doubles if it is above 3/4 on a step that it limited. A rejection discards B, so the next step is ALBCD's, which
is accepted untested (and B0 is rebuilt at its solution). Every iteration costs one inner solve.

Departures from the description:
  * B learns A0 from pairs in yhat, and a penalty change re-expresses the current point. The description resets B
    and skips the ratio test at every change of mu, which with ALBCD's penalty rule was nearly every iteration.
  * Steps without B (ALBCD's) are accepted untested and keep Delta; a rejection discards B, whose pair is unused.
    The description tests every step and keeps and updates B, which led to endless rejections with inexact inner
    solves or a nonconvex dual.
  * No radius cap (the description's 1e3 Delta_0): it held the Newton correction far below what large multipliers
    need.
  * ared uses the trapezoid rule instead of d+ - d_k, which needs f and loses its digits to cancellation. Its error
    is first order in the inner-solve error, so kappa opt_tol / feas_tol > 1 makes the ratio noisy. The noise rule
    is dropped: a noisy rejection costs one inner solve and falls back to ALBCD's step.
  * B starts from the blocks' Hessians instead of a multiple of the identity. Learning A0 from pairs alone needs
    about as many pairs as A0 has rows; on the ranger2 wing (99 variables, 83 coupling constraints) every step from
    a one-pair B was rejected, while B0 gives Newton steps from the first outer iteration (25 sweeps vs ALBCD's 75).
  * The clip acts on M^1/2 S M^1/2, one penalty per constraint. Blocks also return the active mask, since equal
    sizes of sigma do not imply the same active set. sigma has no warm start (the interface cannot pass one).
"""
import time
from types import SimpleNamespace
import numpy as np
import modopt as mo
import jax
jax.config.update("jax_enable_x64", True)  # jax defaults to float32
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from albcd import ALBCD, Subproblem


class QNALBCD(ALBCD):
    """ALBCD with a trust-region quasi-Newton primal-dual outer update; see the module docstring.

    Parameters are those of ALBCD, plus
    phi : callable
        JAX function of the full x: the coupling constraints (the outer loop needs their Jacobian).
    eta : float
        Acceptance threshold of the trust-region ratio.
    eps : float
        The eigenvalues of M^1/2 S M^1/2 are clipped to [-1, -eps], which keeps S_hat invertible.
    history records every inner solve (sweeps of rejected trials included); history["accepted"] has one entry
    per step (outer iterations 2 to k).
    """

    def __init__(self, subproblems, x0, mu0, phi, eta=0.01, eps=1e-8, **kwargs):
        super().__init__(subproblems, x0, mu0, **kwargs)  # tolerances, penalty rule, y (= lambda), data, history
        self.jac, self.eta, self.eps = jax.jacobian(phi), eta, eps

    def inner_solve(self, x, y, mu, data):
        """ALBCD's inner loop at fixed (y, mu): Gauss-Seidel sweeps over the blocks until the optimality is below
        opt_tol * max(1, kappa * feasibility / feas_tol). Returns the inner solution."""
        data = dict(data)
        for i in range(self.max_inner_iter):
            active, sigma, hess, jac = [], [], [], []
            for sub in self.subproblems:
                outputs = {}
                sub.solve(x, y, mu, data, outputs)
                x = outputs.pop("x")
                phi = np.array(outputs.pop("phi"), dtype=float).reshape(mu.shape)
                active.append(np.atleast_1d(outputs.pop("active")))
                sigma.append(np.atleast_1d(outputs.pop("sigma")))
                hess.append(outputs.pop("hess"))
                jac.append(outputs.pop("jac"))
                data.update(outputs)
                self.history["x"].append(x.copy())
            opt = max(np.linalg.norm(sub.gradient(x, y, mu, data), np.inf) for sub in self.subproblems)
            feas = np.max(np.abs(phi))
            self.history["optimality"].append(opt)
            self.history["feasibility"].append(feas)
            if opt <= self.opt_tol * max(1.0, self.kappa * feas / self.feas_tol):
                break
        return SimpleNamespace(x=x, y=y, mu=mu, data=data, phi=phi, active=np.concatenate(active),
                               sigma=np.concatenate(sigma), hess=hess, jac=jac, opt=opt, feas=feas)

    def block_B0(self, pt):
        """B0 ~ A0 from the blocks' Hessians and active-constraint Jacobians at the inner solution pt, whose
        penalty pt.mu is the one the blocks' Hessians include; v = (u, sigma), sigma ordered block by block"""
        n, p = pt.x.size, pt.sigma.size
        P = np.asarray(self.jac(jnp.asarray(pt.x)))
        B0, j = np.zeros((n + p, n + p)), n
        for sub, H, G in zip(self.subproblems, pt.hess, pt.jac):
            i = np.arange(n)[sub.index]  # this block's u
            G = np.reshape(G, (-1, i.size))
            k = np.arange(j, j + len(G))  # this block's sigma
            B0[np.ix_(i, i)] = H - P[:, i].T @ (pt.mu[:, None] * P[:, i])
            B0[np.ix_(i, k)], B0[np.ix_(k, i)] = -G.T, -G
            j += len(G)
        return B0

    def solve(self):
        t0 = time.perf_counter()
        cur = self.inner_solve(self.x, self.y, self.mu, self.data)  # current point; ALBCD's first outer iteration
        B = self.block_B0(cur)  # approximation of A0; None after a reset until the next accepted point
        Delta = np.linalg.norm(cur.mu * cur.phi)
        k = 1
        while not (cur.feas <= self.feas_tol and cur.opt <= self.opt_tol) and k < self.max_outer_iter:
            k += 1
            M, n, p = cur.mu, cur.x.size, cur.sigma.size
            P = np.hstack([self.jac(jnp.asarray(cur.x)), np.zeros((M.size, p))])  # (grad phi(u_k), 0)

            # ALBCD's step, or the trust-region step towards the Newton step once B has curvature
            first_order, ratio = B is None, np.nan
            dlam_F = M * cur.phi
            dlam, AiPt = dlam_F, np.zeros((n + p, M.size))
            if not first_order:
                try:
                    AiPt = np.linalg.solve(B + P.T @ (M[:, None] * P), P.T)  # A^-1 P^T
                    r = np.sqrt(M)
                    e, Q = np.linalg.eigh(-r[:, None] * (P @ AiPt) * r)  # eigenvalues of M^1/2 S M^1/2
                    S_hat = (Q * np.clip(e, -1.0, -self.eps)) @ Q.T / np.outer(r, r)
                    dlam_N = -np.linalg.solve(S_hat, cur.phi)
                    gap = np.linalg.norm(dlam_N - dlam_F)
                    alpha = min(1.0, Delta / gap) if gap > 0 else 1.0
                    dlam = dlam_F + alpha * (dlam_N - dlam_F)
                except np.linalg.LinAlgError:  # singular A: take ALBCD's step
                    B, first_order, AiPt = None, True, np.zeros((n + p, M.size))
            dlam = np.clip(cur.y + dlam, -self.max_y, self.max_y) - cur.y
            dv = -AiPt @ dlam

            # trial inner solve (corrector), warm-started at the predicted u_k + du
            trial = self.inner_solve(cur.x + dv[:n], cur.y + dlam, M, cur.data)

            # ratio of the actual (trapezoid rule) to the predicted increase of d; ALBCD's step is accepted untested
            accept = first_order
            if not first_order:
                pred = cur.phi @ dlam + 0.5 * dlam @ S_hat @ dlam
                ratio = 0.5 * (cur.phi + trial.phi) @ dlam / pred
                if ratio < 0.25:
                    Delta /= 4
                elif ratio > 0.75 and alpha < 1:
                    Delta *= 2
                accept = bool(ratio > self.eta)

            # SR1 update with the pair of accepted inner solutions with the same active set; otherwise discard B
            if accept and B is not None and np.array_equal(trial.active, cur.active):
                s = np.concatenate([trial.x - cur.x, trial.sigma - cur.sigma])
                r = -P.T @ (dlam + M * (trial.phi - cur.phi)) - B @ s  # y - B s, y = (-grad phi^T dyhat, 0)
                if abs(r @ s) > 1e-8 * np.linalg.norm(r) * np.linalg.norm(s):  # the usual SR1 skip rule
                    B = B + np.outer(r, r) / (r @ s)
            else:
                B = None

            self.history["accepted"].append(accept)
            self._log(f"outer {k:4d} | sweeps {len(self.history['optimality']):4d} | feasibility {trial.feas:.3e} "
                      f"| optimality {trial.opt:.3e} | ratio {ratio:9.3e} | {'accepted' if accept else 'rejected'} "
                      f"| mu {np.max(M):.3e}")

            # on acceptance: ALBCD's penalty rule, and the trial re-expressed at the new penalty (same yhat and phi)
            if accept:
                B = self.block_B0(trial) if B is None else B  # rebuilt before re-expression: trial.mu is the blocks'
                mu, cur = self._update_mu(M, trial.phi, cur.phi), trial
                cur.y, cur.mu = cur.y - (mu - M) * cur.phi, mu

        self.success = bool(cur.feas <= self.feas_tol and cur.opt <= self.opt_tol)
        self.x, self.y, self.mu, self.phi, self.data = cur.x, cur.y, cur.mu, cur.phi, cur.data
        self.tf = time.perf_counter() - t0
        self._log(f"{'QNALBCD converged' if self.success else 'QNALBCD failed'} after {k} outer iterations, "
                  f"{len(self.history['optimality'])} sweeps ({self.tf:.2f} s)")
        return self








def f(x):
    zA, zB = x[:2], x[2:]
    return 100 * (zA[1] - zA[0]**2)**2 + (1 - zB[0])**2


def phi(x):
    return x[:2] - x[2:]


def parabola(v):
    return jnp.array([(1 + v[0]**2) / 4 - v[1]])  # c(x) >= 0


L = jax.jit(lambda x, y, mu: f(x) + y @ phi(x) + 0.5 * jnp.sum(mu * phi(x)**2))  # augmented Lagrangian
grad_L, hess_L = jax.jit(jax.grad(L)), jax.jit(jax.hessian(L))


class Block(Subproblem):
    """Minimizes the augmented Lagrangian over x[index], subject to con(x[index]) >= 0 if con is given, with the
    other entries fixed."""

    def __init__(self, index, con=None):
        self.con = con
        self.con_jac = None if con is None else jax.jit(jax.jacfwd(con))
        self.con_hess = None if con is None else jax.jit(jax.hessian(con))
        super().__init__(index)

    def solve(self, x, y, mu, data, outputs):
        constraints = {} if self.con is None else dict(con=lambda v: np.asarray(self.con(v)),
                                                       jac=lambda v: np.asarray(self.con_jac(v)), cl=0.0)
        problem = mo.ProblemLite(x0=self.decompose(x), obj=lambda v: float(L(self.recompose(x, v), y, mu)),
                                 grad=lambda v: np.asarray(grad_L(self.recompose(x, v), y, mu))[self.index],
                                 **constraints)
        optimizer = mo.OpenSQP(problem, maxiter=200, opt_tol=1e-12, turn_off_outputs=True)
        optimizer.solve()
        v, c, self.pi = (np.asarray(optimizer.results[key]) for key in ("x", "c", "pi"))

        outputs["x"] = self.recompose(x, v)
        outputs["phi"] = np.asarray(phi(outputs["x"]))
        outputs["active"] = c <= 1e-10  # active constraints, in OpenSQP's (fixed) order
        outputs["sigma"] = self.pi[outputs["active"]]
        # Hessian of the block's Lagrangian AL - pi^T c and the Jacobian of its active constraints
        i = np.arange(x.size)[self.index]
        outputs["hess"] = np.asarray(hess_L(outputs["x"], y, mu))[np.ix_(i, i)]
        outputs["jac"] = np.zeros((0, i.size))
        if self.con is not None:
            outputs["hess"] -= np.tensordot(self.pi, np.asarray(self.con_hess(v)), axes=1)
            outputs["jac"] = np.asarray(self.con_jac(v))[outputs["active"]]

    def gradient(self, x, y, mu, data):
        # gradient of the block's Lagrangian (OpenSQP's sign: L - pi^T c): zero iff x[index] is a KKT point
        g = np.asarray(grad_L(x, y, mu))[self.index]
        return g if self.con is None else g - np.asarray(self.con_jac(self.decompose(x))).T @ self.pi


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    x0, mu0 = np.tile([-1.2, 1.0], 2), np.ones(2)  # Rosenbrock's classical start, in both copies
    x_star = np.tile([0.58283410, 0.33492390], 2)  # unique minimizer (lambda* = (-0.834332, 0))
    blocks = lambda: [Block(slice(0, 2), parabola), Block(slice(2, 4))]
    settings = dict(max_mu=1e3, rho=1.2, tau=0.5, max_y=1e6, max_outer_iter=100, max_inner_iter=100, verbose=False)

    runs = {}
    for feas_tol, opt_tol in [(1e-3, 1e-4), (1e-8, 1e-8)]:  # ALBCD's default tolerances, and tight tolerances
        tol = dict(feas_tol=feas_tol, opt_tol=opt_tol)
        runs["ALBCD", feas_tol] = ALBCD(blocks(), x0, mu0.copy(), **tol, **settings).solve()
        runs["QNALBCD", feas_tol] = QNALBCD(blocks(), x0, mu0.copy(), phi, **tol, **settings).solve()
        print(f"\nfeas_tol {feas_tol:.0e}, opt_tol {opt_tol:.0e}")
        for method in ["ALBCD", "QNALBCD"]:
            opt = runs[method, feas_tol]
            print(f"  {method:8s} {'converged' if opt.success else 'failed':9s} | "
                  f"sweeps {len(opt.history['optimality']):3d} | |x - x*| {np.max(np.abs(opt.x - x_star)):.1e} | "
                  f"y ({opt.y[0]: .6f}, {opt.y[1]: .6f})")

    # iterates (tight tolerances) on the contour plot, and convergence against sweeps
    plt.rcParams.update({'font.size': 14})
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
    X, Y = np.meshgrid(np.linspace(-1.5, 1.5, 300), np.linspace(-0.5, 1.5, 200))
    Z = (1 - X)**2 + 100 * (Y - X**2)**2
    levels = np.geomspace(1e-2, Z.max(), 30)
    norm = LogNorm()
    ax[0].contour(X, Y, Z, levels=levels, cmap='Blues_r', norm=norm, alpha=0.4, linewidths=0.5)
    ax[0].contourf(X, Y, Z, levels=levels, cmap='Blues_r', norm=norm, alpha=0.5)
    x1 = X[0]
    ax[0].plot(x1, (1 + x1**2) / 4, '--', color='black', linewidth=2, alpha=0.5)
    ax[0].fill_between(x1, 1.5, (1 + x1**2) / 4, color='black', alpha=0.4)  # infeasible region above the parabola
    ax[0].plot(1, 1, 'x', color='k', markersize=9, mew=2)  # unconstrained minimizer (infeasible)
    for (method, color, width) in [("ALBCD", 'tab:purple', 5), ("QNALBCD", 'tab:orange', 2)]:
        history = np.array(runs[method, 1e-8].history["x"])  # block A's copy zA after every block solve
        ax[0].plot(history[:, 0], history[:, 1], 's-', color=color, linewidth=width, markersize=2 * width + 2,
                   mec='k', label=method)
        merit = np.maximum(runs[method, 1e-8].history["feasibility"], runs[method, 1e-8].history["optimality"])
        ax[1].semilogy(np.arange(1, merit.size + 1), merit, 'o-', color=color, markersize=4, label=method)
    ax[0].plot(*x_star[:2], 's', color='#D462AD', markersize=8, zorder=11, mec='k')
    ax[0].set(xlim=(-1.5, 1.5), ylim=(-0.5, 1.5), xlabel='$x_1$', ylabel='$x_2$', aspect='equal',
              xticks=[-1, 0, 1], yticks=[0, 1])
    ax[0].legend()
    ax[1].axhline(1e-8, color='k', linestyle='--', linewidth=1)
    ax[1].set(xlabel='sweep', ylabel='max(feasibility, optimality)')
    ax[1].legend()
    fig.tight_layout()
    plt.show()
