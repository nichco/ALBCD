# Copy of my2.py with a Fischer-Burmeister (semismooth Newton) primal-dual step in place of
# my2.py's squared-slack step; everything else is the same.
import time
from typing import Callable, Optional, Sequence
import numpy as np
from collections import defaultdict
from scipy.linalg import block_diag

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
                 hessian: Optional[Callable] = None,
                 kkt_terms: Optional[Callable] = None,
                 ):

        self.subproblems = subproblems
        # hessian(x, y, z) -> (n, n) Hessian of the Lagrangian L = f + y^T phi - z^T psi
        # w.r.t. all of x, used in the Newton step. psi(x) >= 0 lists every local inequality
        # constraint, in the order the subproblems' psi outputs are concatenated (block order).
        if hessian is None: raise ValueError("QNC needs hessian(x, y, z) for the Newton step")
        self.hessian = hessian
        # kkt_terms(x) -> (grad f, phi, jac phi, psi, jac psi) at any x, all w.r.t. the full x.
        # Used only by the line search, to evaluate the KKT residual at trial points.
        if kkt_terms is None: raise ValueError("QNC needs kkt_terms(x) for the Newton step line search")
        self.kkt_terms = kkt_terms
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
        self.psi_blocks = [None] * len(subproblems) # all local inequality constraints psi_i >= 0 of each block; zero-length if none
        self.jac_psi_blocks = [None] * len(subproblems) # d psi_i / d (block i variables); (0, n_i) if none
        # multipliers of all local inequality constraints in block order, from the latest
        # Newton step; sized on the first outer iteration
        self.z = None
        self.B_blocks = [None] * len(subproblems) # Hessian approximation of each block's subproblem, (n_i, n_i)
        self.history = defaultdict(list)

        self.history["x"].append(self.x.copy())
        # self.history["mu"].append(self.mu.copy())
        # self.history["y"].append(self.y.copy())
        
        # damped-BFGS approximation of the Hessian of f + y^T phi w.r.t. all variables
        # self.B = BFGS(exception_strategy="damp_update", init_scale="auto")
        # self.B.initialize(self.x.size, "hess")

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

    @staticmethod
    def _fischer_burmeister(a, b):
        # phi_FB(a, b) = sqrt(a^2 + b^2) - a - b; zero iff a >= 0, b >= 0 and a b = 0
        return np.sqrt(a**2 + b**2) - a - b

    @staticmethod
    def _fischer_burmeister_jac(a, b):
        # partial derivatives of phi_FB; at a = b = 0 it is not differentiable, so use an
        # element of its generalized Jacobian there (semismooth Newton)
        r = np.sqrt(a**2 + b**2)
        smooth = r > 1e-14
        r_safe = np.where(smooth, r, 1.0)
        da = np.where(smooth, a / r_safe - 1.0, 1.0 / np.sqrt(2.0) - 1.0)
        db = np.where(smooth, b / r_safe - 1.0, 1.0 / np.sqrt(2.0) - 1.0)
        return da, db

    def _kkt_residual(self, x, y, z) -> np.ndarray:
        # KKT residual at any (x, y, z), from the problem-level kkt_terms:
        #   [grad f + J_phi^T y - J_psi^T z ;  phi ;  phi_FB(psi, z)]
        grad_f, phi, jac_phi, psi, jac_psi = (np.atleast_1d(np.asarray(a, dtype=float)) for a in self.kkt_terms(x))
        jac_phi, jac_psi = jac_phi.reshape(phi.size, x.size), jac_psi.reshape(psi.size, x.size)
        return np.concatenate([grad_f + jac_phi.T @ y - jac_psi.T @ z, phi, self._fischer_burmeister(psi, z)])

    def _line_search(self, x, y, z, dx, dy, dz, max_backtracks: int = 30) -> float:
        # Armijo backtracking on the merit 1/2 |F|^2 of the KKT residual F. The full Newton step
        # can jump far (e.g. to f's unconstrained minimizer when psi is not yet tight), and the
        # merit rejects steps that make the KKT residual worse.
        F0 = self._kkt_residual(x, y, z)
        merit0 = 0.5 * F0 @ F0
        alpha = 1.0
        for _ in range(max_backtracks):
            F = self._kkt_residual(x + alpha * dx, y + alpha * dy, z + alpha * dz)
            # the Newton direction gives d(1/2 |F|^2)/d alpha = -|F0|^2 = -2 merit0
            if np.all(np.isfinite(F)) and 0.5 * F @ F <= (1.0 - 2e-4 * alpha) * merit0:
                break
            alpha *= 0.5
        return alpha

    # def _newton_step(self, H, phi, psi, jac_phi, jac_psi):
    def _newton_step(self, H, phi, psi, jac_phi, jac_psi, grad):
        # Primal-dual semismooth Newton step on the Fischer-Burmeister form of the KKT conditions,
        # so no active set is tracked. With L = f + y^T phi - z^T psi the conditions
        #   grad f + J_phi^T y - J_psi^T z = 0,   phi = 0,   psi >= 0, z >= 0, z psi = 0
        # become the square system F(x, y, z) = 0 with phi_FB(psi, z) = 0 in place of the
        # complementarity conditions, one row per local inequality whichever are active.
        # grad = grad f + J_phi^T y at the current x; H = Hessian of L w.r.t. x at (x, y, z).

        x, y, z = self.x, self.y, self.z
        nx, n_phi, n_psi = x.size, len(phi), len(psi)

        da, db = self._fischer_burmeister_jac(psi, z)

        O = np.zeros
        A = np.block([[H,                       jac_phi.T,         -jac_psi.T],
                      [jac_phi,                 O((n_phi, n_phi)), O((n_phi, n_psi))],
                      [da[:, None] * jac_psi,   O((n_psi, n_phi)), np.diag(db)]])

        F = np.concatenate([grad - jac_psi.T @ z, phi, self._fischer_burmeister(psi, z)])

        ans = np.linalg.solve(A, -F)

        dx = ans[:nx]
        dy = ans[nx:nx + n_phi] # delta y newton multiplier update
        dz = ans[nx + n_phi:] # delta z local multiplier update

        alpha = self._line_search(x, y, z, dx, dy, dz)
        self._log(f"newton step length {alpha:.3g}")

        x_new = x + alpha * dx
        y_new = y + alpha * dy
        z_new = z + alpha * dz

        return x_new, y_new, z_new

    def _block_coordinate_descent(self, opt_tol):

        for i in range(self.max_inner_iter):

            for j, subproblem in enumerate(self.subproblems):

                outputs = {}
                subproblem.solve(self.x, self.y, self.mu, self.data, outputs)
                self.x = outputs.pop("x")
                # phi at the new x; none when unconstrained. A missing or wrong-sized phi fails the reshape
                self.phi = np.array(outputs.pop("phi", []), dtype=float).reshape(self.mu.shape)

                # per-block Jacobians and local constraints; psi may be zero-length
                self.jac_phi_blocks[j] = np.atleast_2d(outputs.pop("jac_phi"))
                self.psi_blocks[j] = np.atleast_1d(outputs.pop("psi"))
                self.jac_psi_blocks[j] = np.atleast_2d(outputs.pop("jac_psi"))
                self.B_blocks[j] = np.atleast_2d(outputs.pop("B"))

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

            psi = np.concatenate(self.psi_blocks) # (n_psi,), every local inequality psi >= 0, can be (0,)
            jac_psi = block_diag(*self.jac_psi_blocks) # (n_psi, n), block-diagonal since psi_i is local
            jac_phi = np.hstack(self.jac_phi_blocks) # (n_phi, n)

            if self.z is None: self.z = np.zeros(psi.size)

            # raw (unprojected) gradient of each block's augmented Lagrangian at the current x,
            # in block order, so earlier blocks see the effect of later ones
            grad_aug = np.concatenate([sp.gradient(self.x, self.y, self.mu, self.data, project=False)
                                       for sp in self.subproblems]) # (n,)
            # grad_x L_A = grad f + J^T (y + mu phi), so the Lagrangian gradient drops the penalty term
            grad = grad_aug - jac_phi.T @ (self.mu * self.phi) # (n,), grad_x L(x, y)

            # exact Hessian of the Lagrangian L = f + y^T phi - z^T psi at the current x, y
            # and z (z from the previous Newton step)
            H = np.asarray(self.hessian(self.x, self.y, self.z), dtype=float) # (n, n)

            # second_order_y = self._newton_step(B, self.phi, psi, jac_phi, jac_psi)
            # second_order_y, z_active = self._newton_step(H, self.phi, psi, jac_phi, jac_psi, grad)
            x_new, y_new, z_new = self._newton_step(H, self.phi, psi, jac_phi, jac_psi, grad)

            # self.y = first_order_y
            # self.y = second_order_y

            # primal-dual Newton step; the next sweep starts its block solves from x_new
            self.x = x_new
            self.y = y_new
            self.z = z_new # kept for the Hessian and the Fischer-Burmeister rows of the next step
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
            # # no local constraints: 0 rows, one column per block variable
            # outputs["psi"] = np.zeros(0)
            # outputs["jac_psi"] = np.zeros((0, v_new.size))
            # local inequality constraints psi >= 0: one per finite bound, all of them every time
            # (no active set). Lower bounds psi_k = v_k - xl_k (jacobian row e_k) first, then upper
            # bounds psi_k = xu_k - v_k (row -e_k); kkt_terms() in __main__ uses the same order.
            v_np = np.asarray(v_new)
            has_lower, has_upper = np.isfinite(xl), np.isfinite(xu)
            eye = np.eye(v_np.size)
            outputs["psi"] = np.concatenate([(v_np - xl)[has_lower], (xu - v_np)[has_upper]])
            outputs["jac_psi"] = np.vstack([eye[has_lower], -eye[has_upper]]) # (n_bounds, n_block)
            # OpenSQP's final damped-BFGS approximation of this block's Lagrangian Hessian
            outputs["B"] = np.array(optimizer.QN.B_k)

        def phi(self, v, other):
            x1, s = v[0], v[1]
            x2 = other[0]
            return jnp.atleast_1d(-1 * (x1**2 + x2**2) + 0.5**2 + s)

        # def gradient(self, x, y, mu, data) -> np.ndarray:
        def gradient(self, x, y, mu, data, project: bool = True) -> np.ndarray:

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


    class Subproblem2():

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
            outputs["psi"] = np.zeros(0)
            outputs["jac_psi"] = np.zeros((0, v_new.size))
            # OpenSQP's final damped-BFGS approximation of this block's Lagrangian Hessian
            outputs["B"] = np.array(optimizer.QN.B_k)

        def phi(self, v, other):
            x2 = v[0]
            x1, s = other[0], other[1]
            return jnp.atleast_1d(-1 * (x1**2 + x2**2) + 0.5**2 + s)

        # def gradient(self, x, y, mu, data) -> np.ndarray:
        def gradient(self, x, y, mu, data, project: bool = True) -> np.ndarray:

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


    # problem-level functions of the full x = [x1, s, x2] (block order)
    def f_fn(x):
        x1, x2 = x[0], x[2]
        return x1**2 + x2**2 - 1.5 * x1 * x2

    def phi_fn(x):
        x1, s, x2 = x[0], x[1], x[2]
        return jnp.atleast_1d(-1 * (x1**2 + x2**2) + 0.5**2 + s)

    def psi_fn(x):
        # every local inequality psi >= 0, in the order the subproblems output them:
        # Subproblem1's finite bounds (lower then upper: just s >= 0), then Subproblem2's (none)
        s = x[1]
        return jnp.atleast_1d(s - 0.0)

    def lagrangian(x, y, z):
        return f_fn(x) + jnp.sum(y * phi_fn(x)) - jnp.sum(z * psi_fn(x))

    # exact Hessian of the Lagrangian w.r.t. x (argument 0)
    hessian = jax.jit(jax.hessian(lagrangian, argnums=0))

    # grad f, phi, jac phi, psi, jac psi at any x, for the line search of the Newton step
    @jax.jit
    def kkt_terms(x):
        return (jax.grad(f_fn)(x), phi_fn(x), jax.jacfwd(phi_fn)(x), psi_fn(x), jax.jacfwd(psi_fn)(x))

    v_init = np.array([-0.5, 0.0, 1.0])

    opt = QNC(subproblems=[Subproblem1(), # owns x1 and s
                            Subproblem2()], # owns x2
                x0=np.array(v_init),
                mu0=np.array([1.0]),
                max_mu=1e3,
                rho=1.2,
                tau=0.5,
                feas_tol=1e-3,
                opt_tol=1e-4,
                max_y=1e6,
                max_outer_iter=100,
                max_inner_iter=100,
                hessian=hessian,
                kkt_terms=kkt_terms)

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