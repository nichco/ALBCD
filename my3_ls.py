import time
from typing import Optional, Sequence
import numpy as np
from collections import defaultdict
from scipy.linalg import block_diag

class QNC():

    # the objective and phi must be additively separable by subproblem
    #
    # each subproblem's solve() returns outputs["hess"]: the Hessian, w.r.t. its own variables (unscaled), of the
    # Lagrangian it minimizes, L_mu + z^T gi + w^T hi, including its penalty term. It can be an approximation
    # (e.g. the subproblem optimizer's BFGS matrix); a more accurate one gives a better Newton step

    def __init__(self,
                 subproblems: Sequence,
                 x0: np.ndarray,                         # initial guess for the full variable vector x
                 mu0: np.ndarray = 10,                   # initial penalty parameter(s) for phi
                 data0: Optional[dict] = None,           # initial data dictionary for the subproblems
                 max_mu: float = 1e3,                    # penalty parameter safeguard
                 rho: float = 1.2,                       # penalty increase factor
                 tau: float = 0.5,                       # penalty increase decision coefficient
                 feas_tol: float = 1e-4,                 # AL tolerance on phi
                 opt_tol: float = 1e-4,                  # KKT stationarity tolerance
                 max_outer_iter: int = 100,              # limits outer loop iterations
                 max_inner_iter: int = 10,               # tlimits inner loop iterations
                 max_y: float = 1e6,                     # safeguard the multipliers
                 kappa: float = 10.0,                    # how fast the inner loop tolerance tightens (large kappa makes early inner loops looser)
                 verbose: bool = True,                   # print intermediate results
                 scale=1,                                # important for the Newton step, globalization, and opt. tol.
                 ):

        self.subproblems = subproblems
        self.x = np.array(x0, dtype=float)
        self.data = {} if data0 is None else dict(data0)
        self.mu = np.asarray(mu0, dtype=float)
        self.max_mu = max_mu
        self.rho = rho
        self.tau = tau
        self.feas_tol = feas_tol
        self.opt_tol = opt_tol
        self.max_outer_iter = max_outer_iter
        self.max_inner_iter = max_inner_iter
        self.max_y = max_y
        self.kappa = kappa
        self.verbose = verbose

        self.tf = None
        self.success = False
        self.y = np.zeros_like(self.mu) # Lagrange multipliers
        self.phi = None
        self.jac_phi_sp = [None] * len(subproblems) # list of jac_phi_i components for each subproblem
        self.jac_active_sp = [None] * len(subproblems) # list of jac_active_i components for each subproblem (active constraints only)
        self.hess_sp = [None] * len(subproblems) # list of Lagrangian Hessians for each subproblem
        self.grad = None # full Lagrangian gradient at the end of the last sweep

        self.scale = np.broadcast_to(scale, x0.shape).astype(float)
        self.x = self.x / self.scale # scale the variables

        self.history = defaultdict(list) # history dictionary
        self.history["x"].append(self.x * self.scale)
        # self.history["mu"].append(self.mu.copy())
        # self.history["y"].append(self.y.copy())

    def _log(self, msg: str) -> None:
        if self.verbose: print(msg)

    def _update_mu(self, mu, phi, phi_old) -> np.ndarray:
        grow = np.abs(phi) > np.maximum(
            self.tau * np.abs(phi_old), self.feas_tol
        )
        return np.minimum(mu * np.where(grow, self.rho, 1.0), self.max_mu)

    def _update_y(self, y, mu, phi) -> np.ndarray:
        return np.clip(y + mu * phi, -self.max_y, self.max_y)

    def _globalize(self):

        # Armijo backtracking line search on the norm of the KKT residual (grad, phi), from the first-order
        # update (a = 0) toward the Newton step (a = 1). If no step length is accepted, take the first-order update

        first_order_y = self._update_y(self.y, self.mu, self.phi)

        try:
            second_order_x, second_order_y, dgrad_local = self._newton_step()
        except np.linalg.LinAlgError: # singular KKT matrix
            return self.x, first_order_y

        merit = np.linalg.norm(np.concatenate([self.grad, self.phi]))

        for a in [1, 1/2, 1/4, 1/8, 1/16]:

            x = self.x + a * (second_order_x - self.x)
            y = first_order_y + a * (second_order_y - first_order_y)
            phi = (1 - a) * self.phi # jac_phi @ dx = -phi

            # y - mu * phi cancels the penalty term; the local multipliers also take a fraction a of their Newton step
            grad = self._grad(x, y - self.mu * phi) + a * dgrad_local

            if np.linalg.norm(np.concatenate([grad, phi])) <= (1 - 1e-4 * a) * merit:
                return x, y

        return self.x, first_order_y

    def _newton_step(self):

        jac_phi = np.hstack(self.jac_phi_sp) # exact for an additively separable phi (see above)

        A = block_diag(*self.jac_active_sp)
        C = np.vstack([jac_phi, A])
        c = np.concatenate([self.phi, np.zeros(A.shape[0])])

        nx, nc, nphi = self.x.size, c.size, len(self.phi)

        # only the penalty couples the subproblems: the off-diagonal blocks of mu J'J are exact,
        # and each diagonal block is the Hessian reported by its subproblem
        H = jac_phi.T @ (self.mu[:, None] * jac_phi)

        for sp, hess in zip(self.subproblems, self.hess_sp):
            H[sp.idx, sp.idx] = hess

        K = np.block([[H, C.T], 
                      [C, np.zeros((nc, nc))]])

        ans = np.linalg.solve(K, -np.concatenate([self.grad, c]))

        x_new = self.x + ans[:nx]
        y_new = self.y + ans[nx:nx + nphi]
        y_new = np.clip(y_new, -self.max_y, self.max_y) # safeguard the multipliers

        dgrad_local = A.T @ ans[nx + nphi:] # change in the gradient from the local multipliers' Newton step

        return x_new, y_new, dgrad_local

    def _grad(self, x, y, refit=False):
    
        # assemble the full Lagrangian gradient
        # grad = grad_L_mu + jac_phi.T @ (y + mu * phi) + jac_gi.T @ z + jac_hi.T @ w
    
        grad = np.zeros_like(x)

        for sp in self.subproblems:
            # grad[sp.idx] = sp.residual(x, self.y, self.mu, self.data, refit=refit)
            grad[sp.idx] = self.scale[sp.idx] * sp.residual(x * self.scale, y, self.mu, self.data, refit=refit)
    
        return grad

    def _block_coordinate_descent(self, opt_tol):

        for i in range(self.max_inner_iter):

            for j, subproblem in enumerate(self.subproblems):

                outputs = {}
                # subproblem.solve(self.x, self.y, self.mu, self.data, outputs)
                subproblem.solve(self.x * self.scale, self.y, self.mu, self.data, outputs)

                # self.x = outputs.pop("x")
                self.x = outputs.pop("x") / self.scale
                self.phi = np.asarray(outputs.pop("phi"), dtype=float).reshape(self.mu.shape) # phi at the new x
                # self.jac_phi_sp[j] = np.atleast_2d(outputs.pop("jac_phi"))
                # self.jac_active_sp[j] = np.atleast_2d(outputs.pop("jac_active"))
                self.jac_phi_sp[j] = np.atleast_2d(outputs.pop("jac_phi")) * self.scale[subproblem.idx]
                self.jac_active_sp[j] = np.atleast_2d(outputs.pop("jac_active")) * self.scale[subproblem.idx]
                self.hess_sp[j] = self.scale[subproblem.idx][:, None] * outputs.pop("hess") * self.scale[subproblem.idx]

                self.data.update(outputs)  # any other output is shared through data

                # self.history["x"].append(self.x.copy())
                self.history["x"].append(self.x * self.scale)

            self.grad = self._grad(self.x, self.y, refit=True)
            optimality = np.linalg.norm(self.grad, ord=np.inf)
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

        for _ in range(self.max_outer_iter):
            optimality = self._block_coordinate_descent(opt_tol)
            feas = np.max(np.abs(self.phi))

            if feas <= feas_tol and optimality <= opt_tol:
                self.success = True
                break

            self.x, self.y = self._globalize() # full primal-dual Newton update (or dual first-order fallback...)
            # self.history["x"].append(self.x.copy())
            self.history["x"].append(self.x * self.scale)

            self.mu = self._update_mu(self.mu, self.phi, phi_old)
            phi_old = self.phi

        self.x = self.x * self.scale # back to the original variables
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

    # Rosenbrock with a linear inequality constraint:
    #   min (1 - x1)^2 + 100 (x2 - x1^2)^2   s.t.   x1 + x2 <= 1      (optimum (0.618796, 0.381204), active)
    #
    # IDF form: x = [x1, x1c, x2], where x1c is subproblem 2's copy of x1. Subproblem 1 owns x1 and
    # evaluates (1 - x1)^2; subproblem 2 owns (x1c, x2), evaluates 100 (x2 - x1c^2)^2, and keeps the
    # linear constraint x1c + x2 <= 1 as a local constraint. Only the consensus is relaxed:
    #   phi = x1c - x1  =  (x1c) + (-x1), additively separable by subproblem like the objective, as QNC requires
    # The Hessian of the Lagrangian is block-diagonal: nothing couples x1 with (x1c, x2) except the linear phi.

    def phi(x):
        x1, x1c, x2 = x
        return jnp.atleast_1d(x1c - x1)


    class Subproblem1():

        idx = slice(0, 1) # owns x1
        B = None          # OpenSQP's BFGS matrix from the last solve: warm-starts the next one, and QNC's Hessian

        def merit_fun(self, v, other, y, mu):
            x1 = v[0]
            c = phi(jnp.concatenate([v, other]))
            return (1 - x1)**2 + jnp.sum(y * c) + 0.5 * jnp.sum(mu * c**2)

        def solve(self, x, y, mu, data, outputs) -> None:
            other = jnp.asarray(x[1:])

            jaxprob = mo.JaxProblem(x0=np.asarray(x[:1], dtype=float),
                                    jax_obj=lambda v: self.merit_fun(v, other, y, mu))

            # warm start: the option seeds BFGS's first update, B_k the first QP (it starts as the identity);
            # squeezed because SciPy's BFGS calls float() on a (1, 1) init matrix, which NumPy 2 rejects
            B0 = None if self.B is None else np.squeeze(self.B)
            optimizer = mo.OpenSQP(jaxprob, maxiter=100, opt_tol=1e-8, turn_off_outputs=True, bfgs_init_lag_hess=B0)
            if self.B is not None: optimizer.QN.B_k = self.B
            optimizer.solve()
            self.B = optimizer.QN.B_k
            v_new = jnp.asarray(optimizer.results['x'])

            x_new = jnp.concatenate([v_new, other])

            outputs["x"] = np.asarray(x_new)
            outputs["phi"] = np.asarray(phi(x_new))
            outputs["jac_phi"] = np.asarray(jax.jacfwd(lambda v: phi(jnp.concatenate([v, other])))(v_new))
            outputs["jac_active"] = np.zeros((0, 1)) # no local constraints
            outputs["hess"] = self.B

        def residual(self, x, y, mu, data, refit=False) -> np.ndarray:
            # gradient of the subproblem's Lagrangian (no local constraints): grad_f + J_phi^T (y + mu phi)
            return np.asarray(jax.grad(self.merit_fun)(jnp.asarray(x[:1]), jnp.asarray(x[1:]), y, mu))


    class Subproblem2():

        idx = slice(1, 3) # owns x1c, x2
        z = np.zeros(1)   # multiplier of the local linear constraint
        B = None          # OpenSQP's BFGS matrix from the last solve: warm-starts the next one, and QNC's Hessian

        def merit_fun(self, v, other, y, mu):
            x1c, x2 = v
            c = phi(jnp.concatenate([other, v]))
            return 100 * (x2 - x1c**2)**2 + jnp.sum(y * c) + 0.5 * jnp.sum(mu * c**2)

        def gi(self, v):
            # local inequality constraint gi <= 0: x1 + x2 <= 1 with the copy x1c
            x1c, x2 = v
            return jnp.atleast_1d(x1c + x2 - 1)

        def solve(self, x, y, mu, data, outputs) -> None:
            other = jnp.asarray(x[:1])

            # OpenSQP takes c(v) = -gi(v) >= 0 with Lagrangian f - pi^T c = f + pi^T gi, so its pi is z directly
            jaxprob = mo.JaxProblem(x0=np.asarray(x[1:], dtype=float), nc=1,
                                    jax_obj=lambda v: self.merit_fun(v, other, y, mu),
                                    jax_con=lambda v: -self.gi(v), cl=np.zeros(1), cu=np.full(1, np.inf))

            optimizer = mo.OpenSQP(jaxprob, maxiter=100, opt_tol=1e-8, turn_off_outputs=True, bfgs_init_lag_hess=self.B)
            if self.B is not None: optimizer.QN.B_k = self.B
            optimizer.solve()
            self.B = optimizer.QN.B_k
            v_new = jnp.asarray(optimizer.results['x'])
            self.z = np.asarray(optimizer.results['pi'], dtype=float)

            x_new = jnp.concatenate([other, v_new])
            active = np.asarray(self.gi(v_new)) >= -1e-8

            outputs["x"] = np.asarray(x_new)
            outputs["phi"] = np.asarray(phi(x_new))
            outputs["jac_phi"] = np.asarray(jax.jacfwd(lambda v: phi(jnp.concatenate([other, v])))(v_new))
            outputs["jac_active"] = np.asarray(jax.jacfwd(self.gi)(v_new))[active] # no local equality constraints
            outputs["hess"] = self.B

        def residual(self, x, y, mu, data, refit=False) -> np.ndarray:
            # gradient of the subproblem's Lagrangian L_mu + z^T gi: grad_f + J_phi^T (y + mu phi) + J_gi^T z
            v = jnp.asarray(x[1:])
            grad_L_mu = np.asarray(jax.grad(self.merit_fun)(v, jnp.asarray(x[:1]), y, mu))
            jac_gi = np.asarray(jax.jacfwd(self.gi)(v))
            if refit: # the z >= 0 minimizing the residual if the constraint is active, 0 otherwise
                a = jac_gi[0]
                active = self.gi(v)[0] >= -1e-8
                self.z = np.atleast_1d(max(0.0, -(a @ grad_L_mu) / (a @ a)) if active else 0.0)
            return grad_L_mu + jac_gi.T @ self.z


    opt = QNC(subproblems=[Subproblem1(), # owns x1
                           Subproblem2()], # owns x1c, x2
              x0=np.array([-0.5, -0.5, 1.0]), # x1, x1c, x2
              mu0=np.array([10.0]),
              max_mu=1e3,
              rho=1.2,
              tau=0.5,
              feas_tol=1e-6,
              opt_tol=1e-6,
              max_y=1e6,
              max_outer_iter=100,
              max_inner_iter=100,
              )

    opt.solve()


    x_history = np.array(opt.history["x"])
    x1_history = x_history[:, 0]
    x1c_history = x_history[:, 1]
    x2_history = x_history[:, 2]


    plt.rcParams.update({'font.size': 14})

    xg = np.linspace(-1.5, 1.5, 200)
    X, Y = np.meshgrid(xg, xg)
    Z = (1 - X)**2 + 100 * (Y - X**2)**2
    levels = np.linspace(0, max(Z.flatten()), 30)
    plt.contour(X, Y, Z, levels=levels, cmap='Blues_r', alpha=0.4, linewidths=0.5)
    plt.contourf(X, Y, Z, levels=levels, cmap='Blues_r', alpha=0.5)

    # plt.plot(x1c_history, x2_history, 'o--', color='tab:gray', linewidth=1.5, markersize=4, zorder=9, alpha=0.7, label=r'$(x_c, y)$')
    plt.plot(x1_history, x2_history, 's-', color='tab:orange', linewidth=2.5, markersize=6, zorder=10, mec='k', label=r'$(x, y)$')
    plt.plot(x1_history[-1], x2_history[-1], 's', color='#D462AD', markersize=8, zorder=11, mec='k')
    plt.xlim(-1.5, 1.5)
    plt.ylim(-1.5, 1.5)
    plt.xlabel('x')
    plt.ylabel('y')

    plt.plot(xg, 1 - xg, '--', color='black', linewidth=2, alpha=0.5) # x + y = 1
    plt.fill_between(xg, 1 - xg, 1.5, color='black', alpha=0.3)        # infeasible side

    ticks = [-1, 0, 1]
    plt.xticks(ticks)
    plt.yticks(ticks)
    plt.gca().set_aspect('equal')
    plt.legend(loc='lower left', fontsize=10)
    plt.show()
