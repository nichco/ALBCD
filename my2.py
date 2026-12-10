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
                #  hessian: Optional[Callable] = None,
                 ):

        self.subproblems = subproblems
        # self.hessian = hessian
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
        self.jac_phi_blocks = [None] * len(subproblems) # d phi / d (block i variables), one per subproblem
        self.gi_blocks = [None] * len(subproblems) # local inequality constraints gi <= 0 of each block; zero-length if none
        self.jac_gi_blocks = [None] * len(subproblems) # d gi / d (block i variables); (0, n_i) if none
        self.hi_blocks = [None] * len(subproblems) # local equality constraints hi = 0 of each block; zero-length if none
        self.jac_hi_blocks = [None] * len(subproblems) # d hi / d (block i variables); (0, n_i) if none
        # each block's own multipliers of its local inequalities (z >= 0) and equalities (w),
        # from its latest solve, in the order of its gi / hi outputs
        self.z_blocks = [None] * len(subproblems)
        self.w_blocks = [None] * len(subproblems)
        # multipliers of all local inequalities (z) and local equalities (w) in block order:
        # the blocks' multipliers, then corrected by an accepted Newton step
        self.z = None
        self.w = None

        # Hessian approximation setup
        self.sr1_blocks = [SR1() for _ in subproblems] # per-subproblem SR1 of the Lagrangian Hessian
        for sr1, sp in zip(self.sr1_blocks, subproblems):
            sr1.initialize(len(self.x[sp.idx]), "hess") # sp.idx: the slice of x the subproblem owns

        # globalization setup
        self._trial = None # (x, first-order y, z, w, theta) before the last Newton step, judged after the next sweep
        self.alpha = 0.0 # trust fraction of _globalize_tr_revert: 0 is the first-order (ALBCD) update, 1 the full Newton step
        self._target = None # (x + dx, y + dy, |dx|, |dy|) of the last Newton step, for _globalize_tr_revert
        self.alpha_tr = 1 / 16 # trust fraction of _globalize_tr_simple, in [1/16, 1]
        self.switch = 1e3 # _globalize_2_phase: Newton once feas <= switch * feas_tol and opt <= switch * opt_tol

        # history of the iterates, functionals, and the residuals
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

    # def _pd_ify(self, A, eps=1e-8):
    #     lam, V = np.linalg.eigh(0.5 * (A + A.T)) # symmetrize first just in case
    #     return (V * np.maximum(np.abs(lam), eps)) @ V.T

    def _globalize(self, dx, dy, dz, dw, first_order_y):

        # Test: the Newton step is taken and judged by the subsequent block coordinate descent loop
        # If optimality did not decrease, the step is reverted
        # x returns to the point before the step and
        # y takes the first-order multiplier update there

        theta = max(self.history["feasibility"][-1] / self.feas_tol, 
                    self.history["optimality"][-1] / self.opt_tol)

        if self._trial is not None:
            x0, y0, z0, w0, theta0 = self._trial
            self._trial = None
            if not theta < theta0: # no decrease (or nan): undo the last Newton step
                self._log(f"newton step rejected")
                return x0, y0, z0, w0

        self._trial = (self.x.copy(), first_order_y, self.z, self.w, theta)
        return self.x + dx, self.y + dy, self.z + dz, self.w + dw

    def _trust_region(self, dx, dy, dz, dw, first_order_y):

        # Trust fraction alpha in [1/16, 1] between the first-order update and the Newton step:
        #     x+ = x + alpha dx,   y+ = (1 - alpha) first_order_y + alpha (y + dy)
        # The last step is judged after the block coordinate descent that followed it:
        #     good  <=>  theta decreased and the Newton target computed now agrees with the one predicted last time
        #                (rho = |target shift| / |last Newton step| <= 1/2)
        #     alpha <- clip(2 alpha if good else alpha / 4, 1/16, 1)
        # and a step after which theta did not decrease is undone (x back, y = first-order update there)

        theta = max(self.history["feasibility"][-1] / self.feas_tol,
                    self.history["optimality"][-1] / self.opt_tol)
        target, step = np.concatenate([self.x + dx, self.y + dy]), np.concatenate([dx, dy])

        if self._trial is not None:
            x0, y0, theta0, target0, step0 = self._trial
            self._trial = None
            rho = np.linalg.norm(target - target0) / np.linalg.norm(step0)
            self.alpha_tr = np.clip(self.alpha_tr * (2 if (rho <= 0.5 and theta < theta0) else 1 / 4), 1 / 16, 1.0)
            if not theta < theta0: # no decrease (or nan): undo the last step
                self._log(f"step rejected, alpha {self.alpha_tr:.3g}")
                return x0, y0, self.z, self.w

        a = self.alpha_tr
        self._log(f"step fraction alpha {a:.3g}")
        self._trial = (self.x.copy(), first_order_y, theta, target, step)
        
        return self.x + a * dx, (1 - a) * first_order_y + a * (self.y + dy), self.z + a * dz, self.w + a * dw

    def _globalize_2_phase(self):

        # Chosen at every outer iteration (no latch), from theta = max(feas / feas_tol, opt / opt_tol):
        #   theta >  switch: first-order multiplier update (ALBCD), x unchanged; no Newton step is computed
        #   theta <= switch: full primal-dual Newton step
        # theta <= switch means feas <= switch * feas_tol and opt <= switch * opt_tol

        theta = max(self.history["feasibility"][-1] / self.feas_tol,
                    self.history["optimality"][-1] / self.opt_tol)

        if theta > self.switch:
            return self.x, self._update_y(self.y, self.mu, self.phi), self.z, self.w

        dx, dy, dz, dw = self._newton_step()
        return self.x + dx, self.y + dy, self.z + dz, self.w + dw

    # def _newton_step(self):

    #     # Primal-dual Newton step on the KKT conditions of the full problem, assembled from the blocks' latest outputs
    #     # Squared slacks on the local inequalities so active-set tracking isn't required:
    #     # every gi <= 0 is written as the equality gi + t^2 = 0 with a free slack t

    #     # local constraints of all blocks; their Jacobians are block-diagonal since each is local
    #     gi = np.concatenate(self.gi_blocks) # (n_g,), every local inequality gi <= 0, can be (0,)
    #     jac_gi = block_diag(*self.jac_gi_blocks) # (n_g, n)
    #     hi = np.concatenate(self.hi_blocks) # (n_h,), every local equality hi = 0, can be (0,)
    #     jac_hi = block_diag(*self.jac_hi_blocks) # (n_h, n)
    #     jac_phi = np.hstack(self.jac_phi_blocks) # (n_phi, n)
    #     phi = self.phi # (n_phi,)

    #     # local constraint multipliers from the blocks' latest solves
    #     self.z = np.concatenate(self.z_blocks) # (n_g,)
    #     self.w = np.concatenate(self.w_blocks) # (n_h,)

    #     # augmented-Lagrangian gradient
    #     grad = np.concatenate([sp.gradient(self.x, self.y, self.mu, self.data) for sp in self.subproblems]) # (n,)

    #     # augmented-Lagrangian Hessian
    #     # exact:
    #     # H = np.asarray(self.hessian(self.x, self.y, self.z, self.w, self.mu), dtype=float) # (n, n)
    #     # approximate: each subproblem's SR1 approximation of f + (y + mu phi)^T phi + z^T gi + w^T hi on its own
    #     # block, plus the penalty's exact Gauss-Newton term J^T diag(mu) J (couples the blocks)
    #     H = np.zeros((self.x.size, self.x.size)) # (n, n)
    #     for sp, sr1 in zip(self.subproblems, self.sr1_blocks):
    #         H[sp.idx, sp.idx] = sr1.get_matrix()
    #     H += jac_phi.T @ (self.mu[:, None] * jac_phi)

    #     x, z, w = self.x, self.z, self.w
    #     nx, n_phi, n_g, n_h = x.size, len(phi), len(gi), len(hi)

    #     t = np.sqrt(np.maximum(-gi, 0.0)) # slack of each local inequality
    #     z_t = np.maximum(z, 1e-10) # floor

    #     # unknowns, in order: dx, dt, dy, dz, dw
    #     O = np.zeros
    #     A = np.block([[H,              O((nx, n_g)),     jac_phi.T,         jac_gi.T,          jac_hi.T],
    #                   [O((n_g, nx)),   np.diag(2 * z_t), O((n_g, n_phi)),   np.diag(2 * t),    O((n_g, n_h))],
    #                   [jac_phi,        O((n_phi, n_g)),  O((n_phi, n_phi)), O((n_phi, n_g)),   O((n_phi, n_h))],
    #                   [jac_gi,         np.diag(2 * t),   O((n_g, n_phi)),   O((n_g, n_g)),     O((n_g, n_h))],
    #                   [jac_hi,         O((n_h, n_g)),    O((n_h, n_phi)),   O((n_h, n_g)),     O((n_h, n_h))]])

    #     F = np.concatenate([grad, 2 * z * t, phi, gi + t**2, hi])

    #     ans = np.linalg.solve(A, -F)

    #     i = np.cumsum([nx, n_g, n_phi, n_g])
    #     dx = ans[:i[0]]
    #     # dt = ans[i[0]:i[1]] # slack step; not needed, t is recomputed from x
    #     dy = ans[i[1]:i[2]] # delta y newton multiplier update
    #     dz = ans[i[2]:i[3]] # delta z local inequality multiplier update
    #     dw = ans[i[3]:] # delta w local equality multiplier update

    #     return dx, dy, dz, dw

    def _newton_step(self):

        # local constraints
        gi = np.concatenate(self.gi_blocks)
        jac_gi = block_diag(*self.jac_gi_blocks)
        hi = np.concatenate(self.hi_blocks)
        jac_hi = block_diag(*self.jac_hi_blocks)
        jac_phi = np.hstack(self.jac_phi_blocks)
        phi = self.phi

        # local constraint multipliers
        self.z = np.concatenate(self.z_blocks)
        self.w = np.concatenate(self.w_blocks)

        # retain only active inequalities
        active = gi >= -1e-8
        gi = gi[active]
        jac_gi = jac_gi[active, :]

        # augmented-Lagrangian gradient
        grad = np.concatenate([
            sp.gradient(self.x, self.y, self.mu, self.data)
            for sp in self.subproblems
        ])

        # augmented-Lagrangian Hessian
        H = np.zeros((self.x.size, self.x.size))
        for sp, sr1 in zip(self.subproblems, self.sr1_blocks):
            H[sp.idx, sp.idx] = sr1.get_matrix()
        H += jac_phi.T @ (self.mu[:, None] * jac_phi)

        nx, n_phi, n_g, n_h = self.x.size, len(phi), len(gi), len(hi)
        O = np.zeros

        # unknowns: dx, dy, dz_active, dw
        A = np.block([
            [H,              jac_phi.T,         jac_gi.T,          jac_hi.T],
            [jac_phi,        O((n_phi, n_phi)), O((n_phi, n_g)),   O((n_phi, n_h))],
            [jac_gi,         O((n_g, n_phi)),   O((n_g, n_g)),     O((n_g, n_h))],
            [jac_hi,         O((n_h, n_phi)),   O((n_h, n_g)),     O((n_h, n_h))]
        ])

        F = np.concatenate([grad, phi, gi, hi])
        ans = np.linalg.solve(A, -F)

        i = np.cumsum([nx, n_phi, n_g])
        dx = ans[:i[0]]
        dy = ans[i[0]:i[1]]
        dz_active = ans[i[1]:i[2]]
        dw = ans[i[2]:]

        # restore the original multiplier vector shape
        dz = np.zeros_like(self.z)
        dz[active] = dz_active

        return dx, dy, dz, dw

    def _block_coordinate_descent(self, opt_tol):

        for i in range(self.max_inner_iter):

            for j, subproblem in enumerate(self.subproblems):

                outputs = {}
                x_before = self.x.copy() # for the SR1 pair across this solve
                subproblem.solve(self.x, self.y, self.mu, self.data, outputs)
                self.x = outputs.pop("x")
                # phi at the new x; none when unconstrained. A missing or wrong-sized phi fails the reshape
                self.phi = np.array(outputs.pop("phi", []), dtype=float).reshape(self.mu.shape)

                # local constraints and their Jacobians may be zero-length
                self.jac_phi_blocks[j] = np.atleast_2d(outputs.pop("jac_phi"))
                self.gi_blocks[j] = np.atleast_1d(outputs.pop("gi"))
                self.jac_gi_blocks[j] = np.atleast_2d(outputs.pop("jac_gi"))
                self.hi_blocks[j] = np.atleast_1d(outputs.pop("hi"))
                self.jac_hi_blocks[j] = np.atleast_2d(outputs.pop("jac_hi"))

                # the block's own local multipliers, one per gi (z) and per hi (w)
                self.z_blocks[j] = np.atleast_1d(np.asarray(outputs.pop("z"), dtype=float))
                self.w_blocks[j] = np.atleast_1d(np.asarray(outputs.pop("w"), dtype=float))

                # SR1 secant pair across this solve (the other blocks stay fixed during it): the block's augmented-Lagrangian
                # gradient before and after, at the solve's final multipliers. Evaluated at y + mu phi and mu = 0, it leaves
                # out the penalty's curvature J^T diag(mu) J, which the Newton step adds exactly
                args = (self.y + self.mu * self.phi, np.zeros_like(self.mu), self.z_blocks[j], self.w_blocks[j], self.data)
                g_before = subproblem.aug_lag_grad(x_before, *args)
                g_after = subproblem.aug_lag_grad(self.x, *args)
                self.sr1_blocks[j].update(self.x[subproblem.idx] - x_before[subproblem.idx], g_after - g_before)

                self.data.update(outputs)  # any other output is shared through data

                self.history["x"].append(self.x.copy())

            optimality = max(np.linalg.norm(sp.gradient(self.x, self.y, self.mu, self.data), ord=np.inf)
                                for sp in self.subproblems)
            self.history["optimality"].append(optimality)

            feas = np.max(np.abs(self.phi), initial=0.0)
            self.history["feasibility"].append(feas)

            # inexact inner loop: the tolerance is loose while feasibility is large
            # and tightens to opt_tol as feasibility approaches feas_tol
            tol = opt_tol * max(1.0, self.kappa * feas / self.feas_tol)

            if optimality <= tol:
                self._log(f"inner loop converged with optimality {optimality:.3e} (tolerance {tol:.3e}) in {i + 1} iterations")
                break

            # exact albcd
            # if opt <= opt_tol:
            #     self._log(f"inner loop converged with optimality {opt:.3e} in {i + 1} iterations")
            #     break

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

            # old: stop as soon as the iterate is feasible
            # if feas <= feas_tol:
            #     self.success = optimality <= opt_tol
            #     break

            first_order_y = self._update_y(self.y, self.mu, self.phi)

            # primal-dual Newton step, assembled from the blocks' latest outputs
            dx, dy, dz, dw = self._newton_step()

            # accept the full Newton step, or fall back to first_order_y with x unchanged
            # x_new, y_new, z_new, w_new = self._globalize(dx, dy, dz, dw, first_order_y)
            x_new, y_new, z_new, w_new = self._trust_region(dx, dy, dz, dw, first_order_y)

            # primal-dual update
            self.x = x_new
            self.y = y_new
            self.z = z_new # kept for the Hessian and the slack rows of the next step (unchanged on rejection)
            self.w = w_new # kept for the Hessian of the next step (unchanged on rejection)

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

        def objective(self, v, other, y, mu):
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

            jax_obj = lambda v: self.objective(v, other, y, mu)

            jaxprob = mo.JaxProblem(x0=v0, jax_obj=jax_obj, xl=xl, xu=xu)

            optimizer = mo.OpenSQP(jaxprob, maxiter=100, opt_tol=1e-8, turn_off_outputs=True)
            optimizer.solve()
            # optimizer.print_results()
            v_new = optimizer.results['x']

            # No general (in)equality constraints at the block level -- only box
            # bounds -- so cache the bounds for the projected-gradient stationarity
            # check in residual() instead of constraint multipliers/Jacobian.
            self._xl = xl
            self._xu = xu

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
            outputs["gi"] = np.concatenate([(xl - v_np)[has_lower], (v_np - xu)[has_upper]])
            outputs["jac_gi"] = np.vstack([-eye[has_lower], eye[has_upper]]) # (n_bounds, n_block)
            # no local equality constraints: 0 rows, one column per block variable
            outputs["hi"] = np.zeros(0)
            outputs["jac_hi"] = np.zeros((0, v_np.size))
            # local multipliers, one per gi / hi. OpenSQP writes a lower bound as v - xl >= 0 with
            # Lagrangian f - pi^T c, so pi is z for gi = xl - v <= 0 directly; its pi lists the
            # (finite) lower then upper bounds, the same order as gi (no general constraints here)
            outputs["z"] = np.asarray(optimizer.results['pi'], dtype=float)[:outputs["gi"].size]
            outputs["w"] = np.zeros(0)

        def phi(self, v, other):
            x1, s = v[0], v[1]
            x2 = other[0]
            return jnp.atleast_1d(-1 * (x1**2 + x2**2) + 0.5**2 + s)

        # def gradient(self, x, y, mu, data) -> np.ndarray:
        def gradient(self, x, y, mu, data, project: bool = True) -> np.ndarray:

            # return the subproblem's Lagrangian gradient

            v = jnp.asarray(x[:2])
            other = jnp.asarray(x[2:])
            grad_f = jax.grad(self.objective)(v, other, y, mu)

            v = np.asarray(v)
            grad_f = np.asarray(grad_f)

            # raw gradient of the augmented Lagrangian w.r.t. this block's variables
            if not project:
                return grad_f

            # projected-gradient stationarity residual for box-constrained v:
            # zero iff v satisfies the KKT conditions for xl <= v <= xu
            proj = np.clip(v - grad_f, self._xl, self._xu)
            grad = v - proj
            return grad

        def aug_lag_grad(self, x, y, mu, z, w, data) -> np.ndarray:

            # raw (unprojected) gradient w.r.t. this block's variables (x1, s) of its Lagrangian
            #     objective(v; y, mu) + z^T gi(v) + w^T hi(v)
            # at the given local multipliers. gi = [0 - s] (the bound s >= 0, in solve's order), no hi

            v = jnp.asarray(x[:2])
            other = jnp.asarray(x[2:])
            grad_f = np.asarray(jax.grad(self.objective)(v, other, y, mu))
            jac_gi = np.array([[0.0, -1.0]])

            return grad_f + jac_gi.T @ np.asarray(z, dtype=float)


    class Subproblem2():

        idx = slice(2, 3) # owns x2

        def objective(self, v, other, y, mu):
            x2 = v[0]
            x1, s = other[0], other[1]
            obj = jnp.squeeze(x1**2 + x2**2 - 1.5 * x1 * x2)

            g0 = -1 * (x1**2 + x2**2) + 0.5**2 + s
            
            return obj + jnp.sum(y * g0) + 0.5 * jnp.sum(mu * g0**2)

        def solve(self, x, y, mu, data, outputs) -> None:
            v0 = np.asarray(x[2:], dtype=float)
            other = jnp.asarray(x[:2])

            jax_obj = lambda v: self.objective(v, other, y, mu)

            jaxprob = mo.JaxProblem(x0=v0, jax_obj=jax_obj)

            optimizer = mo.OpenSQP(jaxprob, maxiter=100, opt_tol=1e-8, turn_off_outputs=True)
            optimizer.solve()
            # optimizer.print_results()
            v_new = optimizer.results['x']

            # No box bounds on this block either -- record unbounded limits so
            # residual() can use the same projected-gradient check.
            self._xl = np.full_like(v_new, -np.inf)
            self._xu = np.full_like(v_new, np.inf)

            x_new = np.concatenate([x[:2], v_new])

            # coupling constraint and its jacobian w.r.t. this block's variable (x2) at the new x
            v_new = jnp.asarray(v_new)
            phi = self.phi(v_new, other)
            jac_phi = jax.jacfwd(self.phi)(v_new, other)

            outputs["x"] = x_new
            outputs["phi"] = np.asarray(phi)
            outputs["jac_phi"] = np.asarray(jac_phi)
            # no local constraints: 0 rows, one column per block variable
            outputs["gi"] = np.zeros(0)
            outputs["jac_gi"] = np.zeros((0, v_new.size))
            outputs["hi"] = np.zeros(0)
            outputs["jac_hi"] = np.zeros((0, v_new.size))
            outputs["z"] = np.zeros(0)
            outputs["w"] = np.zeros(0)

        def phi(self, v, other):
            x2 = v[0]
            x1, s = other[0], other[1]
            return jnp.atleast_1d(-1 * (x1**2 + x2**2) + 0.5**2 + s)

        # def gradient(self, x, y, mu, data) -> np.ndarray:
        def gradient(self, x, y, mu, data, project: bool = True) -> np.ndarray:

            # return the subproblem's Lagrangian gradient

            v = jnp.asarray(x[2:])
            other = jnp.asarray(x[:2])
            grad_f = jax.grad(self.objective)(v, other, y, mu)

            v = np.asarray(v)
            grad_f = np.asarray(grad_f)

            # raw gradient of the augmented Lagrangian w.r.t. this block's variables
            if not project:
                return grad_f

            # projected-gradient stationarity residual for box-constrained v:
            # zero iff v satisfies the KKT conditions for xl <= v <= xu
            proj = np.clip(v - grad_f, self._xl, self._xu)
            grad = v - proj
            return grad

        def aug_lag_grad(self, x, y, mu, z, w, data) -> np.ndarray:

            # raw (unprojected) gradient w.r.t. this block's variable (x2) of its Lagrangian
            # objective(v; y, mu) + z^T gi(v) + w^T hi(v); this block has no local constraints

            v = jnp.asarray(x[2:])
            other = jnp.asarray(x[:2])

            return np.asarray(jax.grad(self.objective)(v, other, y, mu))

    """
    # problem-level functions of the full x = [x1, s, x2] (block order)
    def f_fn(x):
        x1, x2 = x[0], x[2]
        return x1**2 + x2**2 - 1.5 * x1 * x2

    def phi_fn(x):
        x1, s, x2 = x[0], x[1], x[2]
        return jnp.atleast_1d(-1 * (x1**2 + x2**2) + 0.5**2 + s)

    def gi_fn(x):
        # every local inequality gi <= 0, in the order the subproblems output them:
        # Subproblem1's finite bounds (lower then upper: just 0 - s <= 0), then Subproblem2's (none)
        s = x[1]
        return jnp.atleast_1d(0.0 - s)

    def hi_fn(x):
        # every local equality hi = 0, in the order the subproblems output them (none here)
        return jnp.zeros(0)

    def augmented_lagrangian(x, y, z, w, mu):

        phi = phi_fn(x)

        return (f_fn(x) + jnp.sum(y * phi) + 0.5 * jnp.sum(mu * phi**2) + jnp.sum(z * gi_fn(x)) + jnp.sum(w * hi_fn(x)))

    # exact Hessian of the (augmented) Lagrangian w.r.t. x (argument 0)
    hessian = jax.jit(jax.hessian(augmented_lagrangian, argnums=0))
    """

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
                # hessian=hessian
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