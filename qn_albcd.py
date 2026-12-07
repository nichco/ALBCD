"""Quasi-Newton ALBCD (QNALBCD), after qn_albcd_theory.tex. The class is self-contained (numpy and jax); the example
also needs modopt and matplotlib, and albcd for the comparison with ALBCD.

ALBCD alternates an inner loop (Gauss-Seidel sweeps over the blocks at fixed multipliers lambda and penalties mu)
with the multiplier update lambda <- yhat = lambda + M phi, M = diag(mu). QNALBCD keeps the inner loop and adds a
Newton correction to that update, globalized by a trust region on the dual function d (the augmented Lagrangian at
the inner solution, whose gradient is phi). Outer iteration k, from the inner solution (u_k, yhat_k), lambda and u
being y and x in the code:

  1. step       lambda = yhat_k + alpha (dlam_N - M phi_k),  dlam_N = -S^-1 phi_k,  S = -P A^-1 P^T,
                alpha = min(1, Delta / |dlam_N - M phi_k|)   (Delta_0 = |M phi_0|);
  2. corrector  the inner loop at (lambda, M), warm-started at u_k + du, du = -A^-1 P^T dlam;
  3. test       accept if ared / pred > eta, with the trapezoid rule on grad d = phi, ared = (phi_k + phi+)^T dlam / 2,
                and pred = phi_k^T dlam + dlam^T S dlam / 2; Delta /= 4 if the ratio is below 1/4, Delta *= 2 if it
                is above 3/4 on a step that Delta limited;
  4. update     on acceptance, the model A (below) and mu (ALBCD's rule); a rejection makes the next step ALBCD's
                (alpha = 0), which is accepted untested.

Here dlam = lambda - lambda_k, P = (grad phi(u_k), 0), and A ~ A0 + P^T M P is the KKT matrix of the inner problem in
v = (u, sigma), with sigma the multipliers of the blocks' active local constraints psi and the penalty-free

  A0 = [[grad^2 L0, grad psi^T], [grad psi, 0]],   L0 = f + yhat^T phi + sigma^T psi.

Model. A = B + P^T M P with B ~ A0. Besides x and phi, each block's solve() returns outputs["active"] (a mask over its
local constraints in a fixed order), outputs["sigma"] (their multipliers, in the convention L_i = AL - sigma^T c_i),
outputs["hess"] (the Hessian H_i of L_i in its own variables) and outputs["jac"] (the Jacobian G_i of its active c_i).
B starts from B0 = blockdiag([[H_i - P_i^T M P_i, -G_i^T], [-G_i, 0]]), so that B0 + P^T M P has each block's KKT
matrix on its diagonal and the exact penalty coupling P_i^T M P_j off it; only the curvature of f + yhat^T phi across
blocks is missing. Two inner solutions with the same active set satisfy A0 s = y, s = v+ - v_k,
y = (-grad phi(u_k)^T (yhat+ - yhat_k), 0), exactly for quadratic programs: after an accepted model step this pair
updates B by symmetric rank one (SR1); after an ALBCD step or a change of active set, B0 is rebuilt at the new point.
Since lambda and mu enter the inner problem only through yhat, an inner solution at (lambda, mu) is also the one at
(yhat - mu+ phi, mu+), so a penalty change needs no reset.

Safeguards. S is <= 0 at an inner minimizer and >= -M^-1 if grad^2 L0 is positive semidefinite on null(grad psi);
S is used with the eigenvalues of M^1/2 S M^1/2 clipped to [-1, -eps], which keeps pred > 0. lambda is projected on
[-max_y, max_y] as in ALBCD. Without a model (alpha = 0, du = 0) every outer iteration is ALBCD's.

Departures from the description:
  * B learns A0 from pairs in yhat, so a penalty change needs no reset. The description resets B and skips the ratio
    test whenever mu changes, which with ALBCD's penalty rule is nearly every iteration.
  * ALBCD's steps are accepted untested, and a rejection makes the next step ALBCD's. The description tests every
    step and keeps B, which led to endless rejections with inexact inner solves or a nonconvex dual.
  * No radius cap: the description's 1e3 Delta_0 held the Newton correction far below what large multipliers need.
  * ared uses the trapezoid rule instead of d+ - d_k, which needs f and loses its digits to cancellation. Its error is
    first order in the inner-solve error, so kappa opt_tol / feas_tol > 1 makes the ratio noisy.
  * B starts from the blocks' Hessians instead of a multiple of the identity. From pairs alone, B needs about as many
    pairs as A0 has rows: on the ranger2 wing (99 variables, 83 coupling constraints) every step from a one-pair B was
    rejected, while B0 gives Newton steps from the first outer iteration (25 sweeps vs ALBCD's 75).
  * The clip acts on M^1/2 S M^1/2, one penalty per constraint, and blocks return an active mask, since equal sizes of
    sigma do not imply the same active set.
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


class QNALBCD:
    """ALBCD with a trust-region Newton correction of its multiplier update; see the module docstring.

    Parameters
    ----------
    subproblems : list
        The blocks, swept in this order. A block has the attribute index (its entries of x) and the methods
          solve(x, y, mu, data, outputs)  minimizes the augmented Lagrangian f + y^T phi + 1/2 sum(mu phi^2) over
                                          x[index], subject to the block's local constraints and with the other
                                          entries fixed, and sets outputs["x"] (the new x), outputs["phi"] (phi at
                                          it) and the model outputs "active", "sigma", "hess" and "jac"; any other
                                          outputs are added to data, which every block receives;
          gradient(x, y, mu, data)        the gradient of the block's Lagrangian in x[index], zero at a KKT point.
    x0, mu0 : array
        Initial point, and initial penalties (one per coupling constraint). The multipliers start at zero.
    phi : callable
        JAX function of the full x: the coupling constraints (the outer loop needs their Jacobian).
    data0 : dict, optional
        Initial data shared by the blocks.
    feas_tol, opt_tol : float
        Convergence: max |phi| <= feas_tol and the largest block gradient (infinity norm) <= opt_tol.
    kappa : float
        The inner loop stops when the optimality is below opt_tol * max(1, kappa * feasibility / feas_tol).
    rho, tau, max_mu : float
        ALBCD's penalty rule: mu_j <- min(rho mu_j, max_mu) where |phi_j| > max(tau |phi_j previous|, feas_tol).
    max_y : float
        Bound on |lambda|.
    max_outer_iter, max_inner_iter : int
        Limits on the outer iterations (one inner loop each) and on the sweeps of each inner loop.
    eta : float
        Acceptance threshold of the trust-region ratio.
    eps : float
        The eigenvalues of M^1/2 S M^1/2 are clipped to [-1, -eps], which keeps S_hat invertible.
    verbose : bool
        Print a line per outer iteration.

    solve() sets x, y (= lambda), mu, phi and data of the last inner solution, success, tf (wall time) and history:
    "x" after every block solve, "optimality" and "feasibility" after every sweep (rejected trials included), and
    "accepted" per step (outer iterations 2 to k).
    """

    def __init__(self, subproblems, x0, mu0, phi, data0=None, feas_tol=1e-3, opt_tol=1e-4, kappa=10.0, rho=1.2,
                 tau=0.5, max_mu=1e3, max_y=1e6, max_outer_iter=100, max_inner_iter=10,
                 eta=0.01, eps=1e-8, verbose=True):
        self.subproblems, self.grad_phi = subproblems, jax.jacobian(phi)
        self.x, self.mu, self.data = np.array(x0, dtype=float), np.array(mu0, dtype=float), dict(data0 or {})
        self.y, self.phi = np.zeros_like(self.mu), None
        self.feas_tol, self.opt_tol, self.kappa = feas_tol, opt_tol, kappa
        self.rho, self.tau, self.max_mu, self.max_y = rho, tau, max_mu, max_y
        self.max_outer_iter, self.max_inner_iter = max_outer_iter, max_inner_iter
        self.eta, self.eps, self.verbose = eta, eps, verbose
        self.success, self.tf = False, None
        self.history = dict(x=[self.x.copy()], optimality=[], feasibility=[], accepted=[])

    def inner_solve(self, x, y, mu, data):
        """ALBCD's inner loop at fixed (y, mu): Gauss-Seidel sweeps over the blocks until the optimality is below
        opt_tol * max(1, kappa * feasibility / feas_tol). Returns the inner solution, with yhat = y + mu phi and
        the blocks' model outputs of the last sweep."""
        data = dict(data)
        for _ in range(self.max_inner_iter):
            blocks = []
            for sub in self.subproblems:
                outputs = {}
                sub.solve(x, y, mu, data, outputs)
                x, phi = outputs.pop("x"), np.asarray(outputs.pop("phi"), dtype=float).reshape(mu.shape)
                blocks.append({key: outputs.pop(key) for key in ("active", "sigma", "hess", "jac")})
                data.update(outputs)
                self.history["x"].append(x.copy())
            opt = max(np.linalg.norm(sub.gradient(x, y, mu, data), np.inf) for sub in self.subproblems)
            feas = np.max(np.abs(phi))
            self.history["optimality"].append(opt)
            self.history["feasibility"].append(feas)
            if opt <= self.opt_tol * max(1.0, self.kappa * feas / self.feas_tol):
                break
        stack = lambda key: np.concatenate([np.atleast_1d(b[key]) for b in blocks])
        return SimpleNamespace(x=x, y=y, mu=mu, yhat=y + mu * phi, phi=phi, data=data, opt=opt, feas=feas,
                               blocks=blocks, active=stack("active"), sigma=stack("sigma"))

    def model(self, pt):
        """P = (grad phi(u), 0) and B0 = blockdiag([[H_i - P_i^T M P_i, -G_i^T], [-G_i, 0]]) ~ A0 at the inner
        solution pt, whose penalty pt.mu is the one the blocks' Hessians include; v = (u, sigma), sigma ordered
        block by block"""
        n, p = pt.x.size, pt.sigma.size
        P = np.hstack([self.grad_phi(jnp.asarray(pt.x)), np.zeros((pt.mu.size, p))])
        B0, j = np.zeros((n + p, n + p)), n
        for sub, b in zip(self.subproblems, pt.blocks):
            i = np.arange(n)[sub.index]  # this block's u
            G = np.reshape(b["jac"], (-1, i.size))
            k = np.arange(j, j + len(G))  # this block's sigma
            B0[np.ix_(i, i)] = b["hess"] - P[:, i].T @ (pt.mu[:, None] * P[:, i])
            B0[np.ix_(i, k)], B0[np.ix_(k, i)] = -G.T, -G
            j += len(G)
        return P, B0

    def solve(self):
        t0 = time.perf_counter()
        converged = lambda pt: pt.feas <= self.feas_tol and pt.opt <= self.opt_tol
        M = self.mu
        cur = self.inner_solve(self.x, self.y, M, self.data)  # current point; ALBCD's first outer iteration
        P, B = self.model(cur)
        Delta, fallback, k = np.linalg.norm(M * cur.phi), False, 1
        while not converged(cur) and k < self.max_outer_iter:
            k += 1
            # 1. multiplier step: ALBCD's next multiplier yhat_k plus a fraction alpha of the Newton correction
            #    dlam_N - M phi, where dlam_N = -S_hat^-1 phi and S = -P A^-1 P^T, A = B + P^T M P
            correction, AiPt, ratio = np.zeros(M.size), np.zeros(P.T.shape), np.nan
            if not fallback:
                try:
                    AiPt = np.linalg.solve(B + P.T @ (M[:, None] * P), P.T)  # A^-1 P^T
                    r = np.sqrt(M)
                    e, Q = np.linalg.eigh(-r[:, None] * (P @ AiPt) * r)  # eigenvalues of M^1/2 S M^1/2
                    S_hat = (Q * np.clip(e, -1.0, -self.eps)) @ Q.T / np.outer(r, r)
                    correction = -np.linalg.solve(S_hat, cur.phi) - M * cur.phi
                except np.linalg.LinAlgError:  # singular A: take ALBCD's step
                    fallback, correction, AiPt = True, np.zeros(M.size), np.zeros(P.T.shape)
            gap = np.linalg.norm(correction)
            alpha = min(1.0, Delta / gap) if gap > 0 else 1.0
            y = np.clip(cur.yhat + alpha * correction, -self.max_y, self.max_y)
            dlam = y - (cur.yhat - M * cur.phi)  # from lambda_k, the multiplier of the current point at penalty M

            # 2. corrector: ALBCD's inner loop at (y, M), warm-started at the predicted u_k + du, du = -A^-1 P^T dlam
            trial = self.inner_solve(cur.x - (AiPt @ dlam)[:cur.x.size], y, M, cur.data)

            # 3. trust region: actual (trapezoid rule) vs predicted increase of d; ALBCD's step is accepted untested
            accept = fallback
            if not fallback:
                ratio = 0.5 * (cur.phi + trial.phi) @ dlam / (cur.phi @ dlam + 0.5 * dlam @ S_hat @ dlam)
                Delta *= 0.25 if ratio < 0.25 else 2.0 if ratio > 0.75 and alpha < 1 else 1.0
                accept = bool(ratio > self.eta)
            self.history["accepted"].append(accept)
            if self.verbose:
                print(f"outer {k:4d} | sweeps {len(self.history['optimality']):4d} | feasibility {trial.feas:.3e} "
                      f"| optimality {trial.opt:.3e} | ratio {ratio:9.3e} | {'accepted' if accept else 'rejected'} "
                      f"| mu {np.max(M):.3e}")

            # 4. on acceptance: SR1 update of B with the pair of model-step inner solutions with the same active set,
            #    y = (-grad phi^T dyhat, 0); otherwise B0 at the new point. Then ALBCD's penalty rule: the new point
            #    keeps its yhat, so it is the inner solution at (yhat - mu+ phi, mu+). A rejection makes the next step
            #    ALBCD's.
            if accept:
                P_new, B0 = self.model(trial)
                if not fallback and np.array_equal(trial.active, cur.active):
                    s = np.concatenate([trial.x - cur.x, trial.sigma - cur.sigma])
                    r = -P.T @ (trial.yhat - cur.yhat) - B @ s
                    if abs(r @ s) > 1e-8 * np.linalg.norm(r) * np.linalg.norm(s):  # the usual SR1 skip rule
                        B = B + np.outer(r, r) / (r @ s)
                else:
                    B = B0
                grow = np.abs(trial.phi) > np.maximum(self.tau * np.abs(cur.phi), self.feas_tol)
                M = np.minimum(np.where(grow, self.rho * M, M), self.max_mu)
                cur, P = trial, P_new
            fallback = not accept

        self.success = bool(converged(cur))
        self.x, self.y, self.mu, self.phi, self.data = cur.x, cur.y, cur.mu, cur.phi, cur.data
        self.tf = time.perf_counter() - t0
        if self.verbose:
            print(f"{'QNALBCD converged' if self.success else 'QNALBCD failed'} after {k} outer iterations, "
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


class Block:
    """Minimizes the augmented Lagrangian over x[index], subject to con(x[index]) >= 0 if con is given, with the
    other entries fixed."""

    def __init__(self, index, con=None):
        self.index, self.con = index, con
        self.con_jac = None if con is None else jax.jit(jax.jacfwd(con))
        self.con_hess = None if con is None else jax.jit(jax.hessian(con))

    def full(self, x, v):
        """x with v in this block's entries"""
        x = np.array(x, dtype=float)
        x[self.index] = v
        return x

    def solve(self, x, y, mu, data, outputs):
        constraints = {} if self.con is None else dict(con=lambda v: np.asarray(self.con(v)),
                                                       jac=lambda v: np.asarray(self.con_jac(v)), cl=0.0)
        problem = mo.ProblemLite(x0=x[self.index], obj=lambda v: float(L(self.full(x, v), y, mu)),
                                 grad=lambda v: np.asarray(grad_L(self.full(x, v), y, mu))[self.index],
                                 **constraints)
        optimizer = mo.OpenSQP(problem, maxiter=200, opt_tol=1e-12, turn_off_outputs=True)
        optimizer.solve()
        v, c, self.pi = (np.asarray(optimizer.results[key]) for key in ("x", "c", "pi"))

        outputs["x"] = self.full(x, v)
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
        return g if self.con is None else g - np.asarray(self.con_jac(x[self.index])).T @ self.pi


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    from albcd import ALBCD  # only for the comparison

    x0, mu0 = np.tile([-1.2, 1.0], 2), np.ones(2)  # Rosenbrock's classical start, in both copies
    x_star = np.tile([0.58283410, 0.33492390], 2)  # unique minimizer (lambda* = (-0.834332, 0))
    blocks = lambda: [Block(slice(0, 2), parabola), Block(slice(2, 4))]
    settings = dict(max_mu=1e3, rho=1.2, tau=0.5, max_y=1e6, max_outer_iter=100, max_inner_iter=100, verbose=False)

    runs = {}
    for feas_tol, opt_tol in [(1e-3, 1e-4), (1e-8, 1e-8)]:  # ALBCD's default tolerances, and tight tolerances
        tol = dict(feas_tol=feas_tol, opt_tol=opt_tol)
        runs["ALBCD", feas_tol] = ALBCD(blocks(), x0, mu0, **tol, **settings).solve()
        runs["QNALBCD", feas_tol] = QNALBCD(blocks(), x0, mu0, phi, **tol, **settings).solve()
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
