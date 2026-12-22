import contextlib
import io
import os
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import modopt as mo
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from my3 import QNC
import warnings
warnings.filterwarnings("ignore")
from scipy.optimize import lsq_linear

N, s = 3, 24        # arcs, segments
m = s // N          # segments per arc
nv = 5 + 5 * m      # variables per arc
a, yf = 3.0, 1.129  # thrust acceleration, orbit radius
X_initial = jnp.array([0.0, 1.0, 0.0, 0.0])  # [x, y, u, v] on the surface
X_final = jnp.array([yf, np.sqrt(yf), 0.0])  # [y, u, v] in orbit (x is free)

xl, xu = np.full(nv, -np.inf), np.full(nv, np.inf)
xl[4], xu[4] = 1e-4, 1.0  # only dt is bounded
lb, ub = np.where(np.isfinite(xl))[0], np.where(np.isfinite(xu))[0]  # finite bounds


def eom(X, beta):
    return jnp.stack([X[..., 2], X[..., 3], a * jnp.cos(beta), a * jnp.sin(beta) - 1.0], axis=-1)


def unpack(v):
    return v[:4], v[4], v[5:5 + 4 * m].reshape(m, 4), v[5 + 4 * m:]


def states(v):
    """State at the m + 1 segment boundaries of one arc."""
    X0, dt, Xdot, _ = unpack(v)
    return jnp.concatenate([X0[None], X0 + jnp.cumsum(Xdot * dt, axis=0)])


def psi(v, i):
    """Local constraints of arc i (= 0)."""
    _, dt, Xdot, beta = unpack(v)
    X = states(v)
    con = [(Xdot - eom(X[:-1] + 0.5 * dt * Xdot, beta)).ravel()]
    if i == 0:
        con.append(X[0] - X_initial)
    if i == N - 1:
        con.append(X[-1, 1:] - X_final)
    return jnp.concatenate(con)


def gi(v):
    """Local inequality constraints of an arc (<= 0): its finite bounds, lower then upper (OpenSQP's order)."""
    return jnp.concatenate([xl[lb] - v[lb], v[ub] - xu[ub]])


def phi(x):
    """Coupling constraints (= 0): arc j's end state and dt minus arc j + 1's initial state and dt. Additively
    separable by arc, as QNC needs: d phi / d v_j depends on v_j alone (the v_{j+1} terms are linear)."""
    v = x.reshape(N, nv)
    return jnp.concatenate([jnp.append(states(v[j])[-1] - v[j + 1, :4], v[j, 4] - v[j + 1, 4])
                            for j in range(N - 1)])


class Arc:
    """Block i: the variables v of arc i, with local constraints psi(v) = 0 and gi(v) <= 0 (bounds)."""

    def __init__(self, i):
        self.idx = slice(i * nv, (i + 1) * nv)
        phi_v = lambda v, x: phi(x.at[self.idx].set(v))  # phi as a function of this arc's variables

        def merit_fun(v, x, y, mu):
            """L_mu = f_i + y^T phi + mu/2 |phi|^2, with f_i = m dt_i this arc's share of tf."""
            c = phi_v(v, x)
            return m * v[4] + jnp.sum(y * c) + 0.5 * jnp.sum(mu * c**2)

        self.merit_fun = jax.jit(merit_fun)
        self.grad_merit_fun = jax.jit(jax.grad(merit_fun))
        self.psi = jax.jit(lambda v: psi(v, i))
        self.jac_psi = jax.jit(jax.jacfwd(lambda v: psi(v, i)))
        self.phi, self.jac_phi = jax.jit(phi_v), jax.jit(jax.jacfwd(phi_v))
        self.jac_gi = np.vstack([-np.eye(nv)[lb], np.eye(nv)[ub]])  # constant: the bounds are linear
        self.B = None  # OpenSQP's BFGS matrix from the last solve: warm-starts the next one, and QNC's Hessian

    def solve(self, x, y, mu, data, outputs):
        """min_v L_mu(v)  s.t.  psi(v) = 0,  gi(v) <= 0."""
        x, y, mu = jnp.asarray(x), jnp.asarray(y), jnp.asarray(mu)
        prob = mo.ProblemLite(x0=np.array(x[self.idx]),
                              obj=lambda v: float(self.merit_fun(v, x, y, mu)),
                              grad=lambda v: np.asarray(self.grad_merit_fun(v, x, y, mu)),
                              con=lambda v: np.asarray(self.psi(v)),
                              jac=lambda v: np.asarray(self.jac_psi(v)),
                              xl=xl, xu=xu, cl=0., cu=0.)
        # warm start: the option seeds BFGS's first update, B_k the first QP (it starts as the identity)
        optimizer = mo.OpenSQP(prob, maxiter=500, opt_tol=1e-8, feas_tol=1e-10, turn_off_outputs=True,
                               bfgs_init_lag_hess=self.B)
        if self.B is not None: optimizer.QN.B_k = self.B
        with contextlib.redirect_stdout(io.StringIO()):  # OpenSQP prints every iteration
            optimizer.solve()
        self.B = optimizer.QN.B_k
        v = jnp.asarray(optimizer.results["x"])

        # local multipliers of L = L_mu + z^T gi + w^T psi. OpenSQP's Lagrangian is f - pi^T c with
        # c = [psi, v - xl, xu - v], so w = -pi of the equalities and z = pi of the bounds
        pi = np.asarray(optimizer.results["pi"])
        n_psi = pi.size - self.jac_gi.shape[0]
        self.w, self.z = -pi[:n_psi], pi[n_psi:]

        active = np.asarray(gi(v)) >= -1e-8  # active bounds; psi = 0 is always active
        outputs["x"] = np.asarray(x.at[self.idx].set(v))
        outputs["phi"] = np.asarray(self.phi(v, x))  # the full phi at the new x
        outputs["jac_phi"] = np.asarray(self.jac_phi(v, x))  # (n_phi, nv), this arc's columns
        outputs["jac_active"] = np.vstack([self.jac_gi[active], np.asarray(self.jac_psi(v))])  # (n_active, nv)
        outputs["hess"] = self.B  # (nv, nv), this arc's Lagrangian Hessian (BFGS approximation)

    def residual(self, x, y, mu, data, refit=False):
        v = x[self.idx]
        g = np.asarray(self.grad_merit_fun(v, x, y, mu))
        Jpsi = np.asarray(self.jac_psi(v))
        if refit:                                   # multipliers minimizing the residual at x
            act = np.asarray(gi(v)) >= -1e-8
            A = np.vstack([Jpsi, self.jac_gi[act]])
            lo = np.r_[np.full(Jpsi.shape[0], -np.inf), np.zeros(act.sum())]   # w free, z >= 0
            lam = lsq_linear(A.T, -g, bounds=(lo, np.inf)).x if act.any() else np.linalg.lstsq(A.T, -g, rcond=None)[0]
            self.w = lam[:Jpsi.shape[0]]
            self.z = np.zeros(self.jac_gi.shape[0]); self.z[act] = lam[Jpsi.shape[0]:]
        return g + self.jac_gi.T @ self.z + Jpsi.T @ self.w


# initial guess: thrust angle swept linearly from 70 to -50 deg over tf = 0.6, states marched
# explicitly; continuous across the arcs but violates the defects and the final state
dt0 = 0.6 / s
beta0 = np.deg2rad(np.linspace(70.0, -50.0, s + 1))
beta0 = 0.5 * (beta0[:-1] + beta0[1:])
X0, Xdot0 = [np.asarray(X_initial)], []
for k in range(s):
    Xdot0.append(np.asarray(eom(X0[k], beta0[k])))
    X0.append(X0[k] + dt0 * Xdot0[k])
x0 = np.concatenate([np.concatenate([X0[i * m], [dt0], np.ravel(Xdot0[i * m:(i + 1) * m]), beta0[i * m:(i + 1) * m]])
                     for i in range(N)])

scale = np.tile(np.r_[np.ones(4), 0.02, np.ones(5 * m)], N)   # dt ~ 0.02, everything else ~ 1

opt = QNC(subproblems=[Arc(i) for i in range(N)],
          x0=x0,
          mu0=np.full(5 * (N - 1), 10.0),
          max_mu=1e2,
          rho=1,#1.5, # mu stays constant for now
          tau=0.5,
          feas_tol=1e-7,
          opt_tol=1e-7,
          max_outer_iter=200,
          max_inner_iter=10,#100, # ADMM?
          kappa=100,
          scale=scale,)
opt.solve()

v = opt.x.reshape(N, nv)
print(f"tf = {s * v[0, 4]:.6f}, dt per arc = {v[:, 4]}")  # monolithic (SLSQP) optimum: tf = 0.510580
print(f"max |phi| = {np.max(np.abs(opt.phi)):.2e}, "
      f"max |psi| = {max(np.max(np.abs(np.asarray(psi(jnp.asarray(v[i]), i)))) for i in range(N)):.2e}")


# monolithic reference (the gray trajectory in the gif): the same variables and constraints solved with SLSQP
def monolithic_con(x):
    return jnp.concatenate([psi(x[i * nv:(i + 1) * nv], i) for i in range(N)] + [phi(x)])


nc = int(monolithic_con(jnp.asarray(x0)).size)
reference = mo.JaxProblem(x0=x0, jax_obj=lambda x: m * jnp.sum(x.reshape(N, nv)[:, 4]),
                          jax_con=monolithic_con, cl=np.zeros(nc), cu=np.zeros(nc),
                          xl=np.tile(xl, N), xu=np.tile(xu, N))
reference_opt = mo.SLSQP(reference, solver_options={"maxiter": 1000, "ftol": 1e-12}, turn_off_outputs=True)
reference_opt.solve()
x_star = np.asarray(reference_opt.results["x"])
print(f"monolithic tf = {s * x_star[4]:.6f}")

# dimensional conversions, for plotting only
R_nm = 120.0 / (yf - 1.0)  # lunar radius implied by the normalization, nm


def plot_trajectory(ax, x):
    v = x.reshape(N, nv)
    t = np.r_[0, np.cumsum(m * v[:, 4])]
    for i, vi in enumerate(v):
        X = np.asarray(states(jnp.asarray(vi)))
        ax[0].plot(X[:, 0] * R_nm, (X[:, 1] - 1) * R_nm, "o-", ms=4, label=f"Arc {i}")
        ax[1].plot((t[i] + vi[4] * (np.arange(m) + .5)) / t[-1], np.rad2deg(unpack(vi)[3]), "o-", ms=4)
    # ax[0].axhline(120, color="k", ls="--", lw=1)
    ax[0].set(xlabel="Downrange (nm)", ylabel="Altitude (nm)")
    ax[0].legend(loc="lower right")
    ax[1].set(xlabel="time / $t_f$", ylabel=r"Thrust angle $\beta$ (deg)")


# convergence gif: the trajectory at each recorded iterate (subproblem solves and Newton steps,
# at most 200 frames) over the monolithic solution in gray
iterates = np.array(opt.history["x"])
phi_jit = jax.jit(phi)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))


def draw(k):
    for a_ in ax: a_.clear()

    ax[0].plot(*(np.concatenate([np.asarray(states(jnp.asarray(v)))[:, :2] for v in x_star.reshape(N, nv)]) * R_nm - [0, R_nm]).T,
               color="0.8", lw=6, label="solution")
    ax[1].plot((np.arange(s) + .5) / s, np.rad2deg(x_star.reshape(N, nv)[:, -m:].ravel()), color="0.8", lw=6)
    
    plot_trajectory(ax, iterates[k])
    
    ax[0].set(xlim=(-10, 240), ylim=(-10, 150))
    ax[1].set(xlim=(0, 1), ylim=(-90, 90))
    fig.suptitle(f"Iterate {k} of {len(iterates) - 1}, "
                 f"max|phi| = {np.max(np.abs(np.asarray(phi_jit(jnp.asarray(iterates[k]))))):.1e}")
    fig.tight_layout()


frames = np.unique(np.linspace(0, len(iterates) - 1, 200).astype(int))
gif = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lunar_ascent_qnc3.gif")
FuncAnimation(fig, draw, frames=frames).save(gif, writer=PillowWriter(fps=15))
print(f"saved {gif}")

plt.figure()
plt.semilogy(np.arange(1, len(opt.history["optimality"]) + 1), opt.history["optimality"])
plt.xlabel("Cumulative BCD sweeps")
plt.ylabel("Optimality")
plt.show()
