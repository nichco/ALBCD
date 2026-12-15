import time
from typing import Callable, Optional, Sequence
import numpy as np
from collections import defaultdict
from scipy.linalg import block_diag
from scipy.optimize import SR1

class QNC():


    def __init__(self,
                 subproblems: Sequence,
                 x0: np.ndarray,
                 mu0: Optional[np.ndarray] = None,
                 data0: Optional[dict] = None,
                 max_mu: float = 1e3,
                 rho: float = 1.2,
                 tau: float = 0.5,
                 feas_tol: float = 1e-3,
                 opt_tol: float = 1e-4,
                 max_outer_iter: int = 100,
                 max_inner_iter: int = 10,
                 max_y: float = 1e6,
                 kappa: float = 10.0,
                 verbose: bool = True,
                 num_hess_probes: int = 6):

        self.subproblems = subproblems
        self.x = np.array(x0, dtype=float) # copy, so the caller's x0 is never modified
        self.data = {} if data0 is None else dict(data0) # other quantities shared between subproblems; never holds x, y, mu or phi
        self.tf = None

        self.mu = np.asarray(mu0, dtype=float) # penalty parameter(s)
        self.max_mu = max_mu
        self.rho = rho
        self.tau = tau
        self.feas_tol = feas_tol
        self.opt_tol = opt_tol
        self.success = False

        self.max_outer_iter = max_outer_iter
        self.max_inner_iter = max_inner_iter
        self.max_y = max_y
        self.kappa = kappa
        self.verbose = verbose
        self.y = np.zeros_like(self.mu) # Lagrange multipliers, one per coupling constraint

        self.phi = None # coupling constraints at the current x, from the latest subproblem solve
        self.jac_phi_blocks = [None] * len(subproblems)
        self.jac_active_blocks = [None] * len(subproblems)

        self.sr1 = SR1()
        self.sr1.initialize(self.x.size, "hess")

        # globalization setup
        self.num_hess_probes = num_hess_probes

        # new glob setup
        self._prev = None
        self._prev_ok = False

        # history dictionary
        self.history = defaultdict(list)
        self.history["x"].append(self.x.copy())
        # self.history["mu"].append(self.mu.copy())
        # self.history["y"].append(self.y.copy())

    def _log(self, msg: str) -> None:
        if self.verbose: print(msg)

    def _update_mu(self, mu, phi_new, phi_old) -> np.ndarray:
        # increase the penalty parameter of each scalar constraint if
        # it is infeasible and its feasibility is not decreasing fast enough.
        
        grow = np.abs(phi_new) > np.maximum(self.tau * np.abs(phi_old), self.feas_tol)
        mu_new = np.where(grow, self.rho * mu, mu)

        return np.minimum(mu_new, self.max_mu)

    def _update_y(self, y, mu, phi) -> np.ndarray:

        y_new = y + mu * phi
        y_new = np.clip(y_new, -self.max_y, self.max_y)

        return y_new

    def _glob(self):

        first_order_y = self._update_y(self.y, self.mu, self.phi)

        try:
            dx, dy = self._newton_step()
            
        except np.linalg.LinAlgError: # singular KKT matrix: first-order update, restart the test
            self._prev, self._prev_ok = None, False
            return self.x, first_order_y

        X, Y = self.x + dx, self.y + dy
        ok = False

        if self._prev is not None:
            X0, Y0, dx0, dy0 = self._prev # where the last prediction was made

            rel = lambda a, b: np.linalg.norm(a) / max(np.linalg.norm(b), np.finfo(float).eps)

            rho = max(rel(X - X0, dx0), rel(Y - Y0, dy0))    # did the predicted solution stay put?

            ok = rho <= 0.5

        newton, self._prev, self._prev_ok = ok and self._prev_ok, (X, Y, dx, dy), ok
        return (X, Y) if newton else (self.x, first_order_y)

    def _newton_step(self):

        jac_phi = np.hstack(self.jac_phi_blocks)

        # grad = self._aug_lag_grad(self.x)
        grad = self._grad(self.x)

        A = block_diag(*self.jac_active_blocks)
        C = np.vstack([jac_phi, A])
        c = np.concatenate([self.phi, np.zeros(A.shape[0])])

        nx, nc, nphi = self.x.size, c.size, len(self.phi)

        # H = B + mu J'J: the penalty's Gauss-Newton term is exact, SR1 learns the rest
        gn = jac_phi.T @ (self.mu[:, None] * jac_phi)
        
        def _step():

            K = np.block([[self.sr1.get_matrix() + gn, C.T], 
                          [C, np.zeros((nc, nc))]])

            ans = np.linalg.solve(K, -np.concatenate([grad, c]))
            return ans[:nx], ans[nx:nx + nphi]

        # # augmented-Lagrangian Hessian: forward differences of the full gradient at the current x, y, mu, z, w,
        # # one column per variable (n gradient evaluations), symmetrized
        # H = approx_fprime(self.x, self._aug_lag_grad)
        # H = 0.5 * (H + H.T)

        # nx, n_phi, n_g, n_h = self.x.size, len(self.phi), len(gi), len(hi)
        # O = np.zeros

        # # unknowns: dx, dy, dz_active, dw
        # A = np.block([
        #     [H,              jac_phi.T,         jac_gi.T,          jac_hi.T],
        #     [jac_phi,        O((n_phi, n_phi)), O((n_phi, n_g)),   O((n_phi, n_h))],
        #     [jac_gi,         O((n_g, n_phi)),   O((n_g, n_g)),     O((n_g, n_h))],
        #     [jac_hi,         O((n_h, n_phi)),   O((n_h, n_g)),     O((n_h, n_h))]
        # ])

        # F = np.concatenate([grad, phi, gi, hi])
        # ans = np.linalg.solve(A, -F)

        # i = np.cumsum([nx, n_phi, n_g])
        # dx = ans[:i[0]]
        # dy = ans[i[0]:i[1]]


        # for _ in range(self.num_probes):

        #     dx = step[0]
        #     t = np.sqrt(np.finfo(float).eps) * (1.0 + np.linalg.norm(self.x)) / max(np.linalg.norm(dx), 1e-300)
        #     self._secant(dx, (self._grad(self.x + t * dx) - r) / t, J @ dx)
        #     step = solve(self.B + gn)

        # secant probes: difference the gradient along the current step (its exact curvature), update B by SR1,
        # and recompute the step; each probe costs one gradient evaluation of every block
        dx, dy = _step()

        h = np.sqrt(np.finfo(float).eps) * (1.0 + np.linalg.norm(self.x))
        # h = 1e-6 # too sensitive to bad scaling...
        
        for _ in range(self.num_hess_probes):

            u = dx / max(np.linalg.norm(dx), 1e-300) # unit step direction

            # Hu = (self._aug_lag_grad(self.x + h * u) - grad) / h
            Hu = (self._grad(self.x + h * u) - grad) / h

            self.sr1.update(u, Hu - gn @ u)

            dx, dy = _step()

        return dx, dy

    def _grad(self, x, refit=False):
    
        # assemble the full Lagrangian gradient
        # grad = grad_L_mu + jac_phi.T @ (y + mu * phi) + jac_gi.T @ z + jac_hi.T @ w
    
        grad = np.zeros_like(x)

        for sp in self.subproblems:
            grad[sp.idx] = sp.residual(x, self.y, self.mu, self.data, refit=refit)
    
        return grad

    def _block_coordinate_descent(self, opt_tol):

        for i in range(self.max_inner_iter):

            for j, subproblem in enumerate(self.subproblems):

                outputs = {}
                subproblem.solve(self.x, self.y, self.mu, self.data, outputs)
                self.x = outputs.pop("x")
                # phi at the new x; none when unconstrained. A missing or wrong-sized phi fails the reshape
                self.phi = np.array(outputs.pop("phi", []), dtype=float).reshape(self.mu.shape)

                # local constraints and their Jacobians may be zero-length
                self.jac_phi_blocks[j] = np.atleast_2d(outputs.pop("jac_phi"))
                self.jac_active_blocks[j] = np.atleast_2d(outputs.pop("jac_active"))

                self.data.update(outputs)  # any other output is shared through data

                self.history["x"].append(self.x.copy())

            optimality = np.linalg.norm(self._grad(self.x, refit=True), ord=np.inf)
            self.history["optimality"].append(optimality)

            feas = np.max(np.abs(self.phi), initial=0.0)
            self.history["feasibility"].append(feas)

            # inexact inner loop: the tolerance is loose while feasibility is large
            # and tightens to opt_tol as feasibility approaches feas_tol
            tol = opt_tol * max(1.0, self.kappa * feas / self.feas_tol)

            if optimality <= tol:
                self._log(f"inner loop converged with optimality {optimality:.3e} (tol. {tol:.3e}) in {i + 1} iterations")
                break

        else: self._log(f"inner loop failed with optimality {optimality:.3e} in {i + 1} iterations")

        return optimality

    def solve(self) -> "QNC":

        t0 = time.perf_counter()
        feas_tol = self.feas_tol
        opt_tol = self.opt_tol

        phi_old = np.full_like(self.mu, np.inf)
                
        k = 0
        while k < self.max_outer_iter:
            k += 1
        
            optimality = self._block_coordinate_descent(opt_tol)
        
            feas = np.max(np.abs(self.phi))
        
            # the inner tolerance can be looser than opt_tol, so stop only once the iterate is
            # both feasible and optimal to the final tolerance; otherwise keep iterating
            if feas <= feas_tol and optimality <= opt_tol:
                self.success = True
                break

            x_new, y_new = self._glob()

            # full primal-dual update
            self.x = x_new
            self.y = y_new

            self.history["x"].append(self.x.copy())


            self.mu = self._update_mu(self.mu, self.phi, phi_old)
            phi_old = self.phi

        self.tf = time.perf_counter() - t0
        self._log(f"{'converged' if self.success else 'failed'} ({self.tf:.2f} s)")

        return self















if __name__ == "__main__":

    import modopt as mo
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    import warnings
    warnings.filterwarnings("ignore")


    class Subproblem1():

        idx = slice(0, 2) # owns x1, s

        def merit_fun(self, v, other, y, mu):
            x1 = v[0]
            s = v[1]
            x2 = other[0]
            obj = jnp.squeeze(x1**2 + x2**2 - 1.5 * x1 * x2)

            g0 = -1 * (x1**2 + x2**2) + 0.5**2 + s

            return obj + jnp.sum(y * g0) + 0.5 * jnp.sum(mu * g0**2)

        def solve(self, x, y, mu, data, outputs) -> None:
            v0 = np.asarray(x[:2], dtype=float)
            other = jnp.asarray(x[2:])

            xl = np.array([-np.inf, 0])
            xu = np.array([np.inf, np.inf])

            jax_obj = lambda v: self.merit_fun(v, other, y, mu)

            jaxprob = mo.JaxProblem(x0=v0, jax_obj=jax_obj, xl=xl, xu=xu)

            optimizer = mo.OpenSQP(jaxprob, maxiter=100, opt_tol=1e-8, turn_off_outputs=True)
            optimizer.solve()
            # optimizer.print_results()
            v_new = optimizer.results['x']

            x_new = np.concatenate([v_new, x[2:]])

            # coupling constraint and its jacobian w.r.t. this block's variables (x1, s) at the new x
            v_new = jnp.asarray(v_new)
            phi = self.phi(v_new, other)
            jac_phi = jax.jacfwd(self.phi)(v_new, other)

            outputs["x"] = x_new
            outputs["phi"] = np.asarray(phi)
            outputs["jac_phi"] = np.asarray(jac_phi)
            # local inequality constraints gi <= 0: one per finite bound, all of them every time
            # (no active set). Lower bounds gi_k = xl_k - v_k (jacobian row -e_k) first, then upper
            # bounds gi_k = v_k - xu_k (row e_k); gi_fn() in __main__ uses the same order.
            v_np = np.asarray(v_new)
            has_lower, has_upper = np.isfinite(xl), np.isfinite(xu)
            eye = np.eye(v_np.size)

            jac_gi = np.vstack([-eye[has_lower], eye[has_upper]]) # (n_bounds, n_block)
            jac_hi = np.zeros((0, v_np.size)) # no local equality constraints
            gi = np.concatenate([(xl - v_np)[has_lower], (v_np - xu)[has_upper]])
            active = gi >= -1e-8 # or: self.z > 0, the solver's own active set
            outputs["jac_active"] = np.vstack([jac_gi[active], jac_hi])

            # local multipliers, one per gi / hi. OpenSQP writes a lower bound as v - xl >= 0 with
            # Lagrangian f - pi^T c, so pi is z for gi = xl - v <= 0 directly; its pi lists the
            # (finite) lower then upper bounds, the same order as gi (no general constraints here)
            self.z = np.asarray(optimizer.results['pi'], dtype=float)[:gi.size]
            self.jac_gi = jac_gi

            self.bound_offset = np.concatenate([-xl[has_lower], xu[has_upper]])   # gi = jac_gi @ v - bound_offset

        def phi(self, v, other):
            x1, s = v[0], v[1]
            x2 = other[0]
            return jnp.atleast_1d(-1 * (x1**2 + x2**2) + 0.5**2 + s)

        # def residual(self, x, y, mu, data) -> np.ndarray:

        #     # returns the gradient of the subproblem's Lagrangian L = L_mu + w^T h_i + z^T g_i
        #     # L_mu is the augmented Lagrangian merit function f + y^T phi + mu/2 |phi|^2
        #     # The gradient of L is: grad_f + J_phi^T (y + mu phi) + J_gi^T z + J_hi^T w

        #     # bounds should be treated as local constraints for this residual

        #     v = jnp.asarray(x[:2])
        #     other = jnp.asarray(x[2:])

        #     grad_L_mu = np.asarray(jax.grad(self.merit_fun)(v, other, y, mu))

        #     # return grad_L_mu + jac_gi.T @ self.z + jac_hi.T @ w
        #     return grad_L_mu + self.jac_gi.T @ self.z # no local equality constraints

        def residual(self, x, y, mu, data, refit=False) -> np.ndarray:
            v = jnp.asarray(x[:2]); other = jnp.asarray(x[2:])
            grad_L_mu = np.asarray(jax.grad(self.merit_fun)(v, other, y, mu))
            if refit:   # multipliers minimizing the residual: z >= 0 on active bounds, 0 elsewhere
                active = self.jac_gi @ np.asarray(v) - self.bound_offset >= -1e-8
                self.z = np.where(active, np.maximum(0.0, -self.jac_gi @ grad_L_mu), 0.0)
            return grad_L_mu + self.jac_gi.T @ self.z


    class Subproblem2():

        idx = slice(2, 3) # owns x2

        def merit_fun(self, v, other, y, mu):
            x2 = v[0]
            x1, s = other[0], other[1]
            obj = jnp.squeeze(x1**2 + x2**2 - 1.5 * x1 * x2)

            g0 = -1 * (x1**2 + x2**2) + 0.5**2 + s
            
            return obj + jnp.sum(y * g0) + 0.5 * jnp.sum(mu * g0**2)

        def solve(self, x, y, mu, data, outputs) -> None:
            v0 = np.asarray(x[2:], dtype=float)
            other = jnp.asarray(x[:2])

            jax_obj = lambda v: self.merit_fun(v, other, y, mu)

            jaxprob = mo.JaxProblem(x0=v0, jax_obj=jax_obj)

            optimizer = mo.OpenSQP(jaxprob, maxiter=100, opt_tol=1e-8, turn_off_outputs=True)
            optimizer.solve()
            # optimizer.print_results()
            v_new = optimizer.results['x']

            x_new = np.concatenate([x[:2], v_new])

            # coupling constraint and its jacobian w.r.t. this block's variable (x2) at the new x
            v_new = jnp.asarray(v_new)
            phi = self.phi(v_new, other)
            jac_phi = jax.jacfwd(self.phi)(v_new, other)

            outputs["x"] = x_new
            outputs["phi"] = np.asarray(phi)
            outputs["jac_phi"] = np.asarray(jac_phi)
            outputs["jac_active"] = np.zeros((0, v_new.size)) # no local constraints

        def phi(self, v, other):
            x2 = v[0]
            x1, s = other[0], other[1]
            return jnp.atleast_1d(-1 * (x1**2 + x2**2) + 0.5**2 + s)

        def residual(self, x, y, mu, data, refit=False) -> np.ndarray:
        
            # returns the gradient of the subproblem's Lagrangian L = L_mu + w^T h_i + z^T g_i
            # L_mu is the augmented Lagrangian merit function f + y^T phi + mu/2 |phi|^2
            # The gradient of L is: grad_f + J_phi^T (y + mu phi) + J_gi^T z + J_hi^T w
        
            # bounds should be treated as local constraints for this residual
        
            v = jnp.asarray(x[2:])        # x2, this block's variable
            other = jnp.asarray(x[:2])    # x1, s
        
            grad_L_mu = np.asarray(jax.grad(self.merit_fun)(v, other, y, mu))
        
            # return grad_L_mu + jac_gi.T @ self.z + jac_hi.T @ w
            return grad_L_mu # no local constraints



        

    v_init = np.array([-0.5, 0.0, 1.0])

    opt = QNC(subproblems=[Subproblem1(), # owns x1 and s
                            Subproblem2()], # owns x2
                x0=np.array(v_init),
                mu0=np.array([1.0]),
                max_mu=1e3,
                rho=1.2,
                tau=0.5,
                feas_tol=1e-4,
                opt_tol=1e-5,
                max_y=1e6,
                max_outer_iter=100,
                max_inner_iter=100,
                )

    opt.solve()


    x_history = np.array(opt.history["x"])
    x1_history = x_history[:, 0]
    s_history = x_history[:, 1]
    x2_history = x_history[:, 2]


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