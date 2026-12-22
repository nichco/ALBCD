"""examples/jax/ranger2/ranger.py solved with my3.QNC instead of ALBCD.

The problem, the subproblems and the solver settings are ranger.py's: an aero subproblem owns [twist_cp,
htail_rotation, weight_copy] and minimizes the drag of the trimmed wing + htail, a struct subproblem owns
[thickness_cp, aero_loads_copy] and sizes the tube spar, and the coupling constraints phi match the wing loads and the
weight between them.

The subproblems work in physical units. QNC's scale is 1 / X_SCALER, the typical size of each variable that OpenSQP also
uses inside each subproblem, so QNC's Newton step and the optimality it reports and stops on are in the scaled variables
x / scale: the optimality weights the weight copy 1e3x and the load copies 1e2x relative to the physical gradient
ranger.py's ALBCD uses. The local constraints in QNC's Newton step are scaled by C_SCALER.

Each subproblem returns the full phi at its new x, the Jacobian of phi w.r.t. its own variables, and the Hessian of its
Lagrangian (OpenSQP's BFGS approximation), from which QNC assembles the Hessian of its Newton step. It computes the
quantities it takes from the other subproblem (the weight for aero, the loads for struct) from x itself, so nothing is
shared through QNC's data.
"""
import os
import sys
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import modopt as mo
import matplotlib.pyplot as plt
import pyvista as pv
from scipy.optimize import lsq_linear
import warnings
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
RANGER2 = os.path.join(HERE, "examples", "jax", "ranger2")
sys.path.insert(0, RANGER2)
from my3 import QNC
from jeometry.plotting import set_view
from jvlm import panel_pressure
from jvlm.viz import to_pyvista_mesh
from models import (aero_model_trim, solve_aero_trim, structures_model, twist_cp0, thickness_cp0, htail_rotation0,
                    num_cp_twist, num_cp_thickness, num_nodes, bspline_twist, bspline_thickness, min_gauge,
                    sigma_yield_mpa, y, y_elem, q, thickness_max)
from ranger_geometry_parameterization import twist_ffd, htail_pitch

# x = [twist_cp, htail_rotation, weight_copy | thickness_cp, aero_loads_copy] (physical units), the aero subproblem's
# variables then the struct subproblem's. aero_loads_copy is [drag_0..drag_{num_nodes-1}, lift_0..lift_{num_nodes-1}].
TWIST = slice(0, num_cp_twist)
ROTATION = num_cp_twist
WEIGHT = ROTATION + 1
THICKNESS = slice(WEIGHT + 1, WEIGHT + 1 + num_cp_thickness)
LOADS = slice(THICKNESS.stop, THICKNESS.stop + 2 * num_nodes)
AERO = slice(0, THICKNESS.start)
STRUCT = slice(THICKNESS.start, LOADS.stop)

ACTIVE_TOL = 1e-6   # a scaled local inequality gi >= -ACTIVE_TOL is active (1e-8 m on the thickness bounds)


def coupling(aero_loads, aero_loads_copy, weight, weight_copy):
    """the scaled drag and lift residual at each node, then the weight residual. Additively separable by subproblem, as
    QNC needs: aero_loads and weight_copy depend on the aero variables only, aero_loads_copy and weight on the struct
    variables only, so each subproblem's jacobian of phi depends on its own variables alone."""
    return jnp.concatenate([1e-3 * (aero_loads - aero_loads_copy), 1e-4 * jnp.reshape(weight - weight_copy, 1)])


@jax.jit
def wing_loads(a):
    """the wing's nodal loads from the aero variables a = [twist_cp, htail_rotation, weight_copy]"""
    return aero_model_trim(a[:num_cp_twist], a[num_cp_twist])[1]


@jax.jit
def weight_of(s):
    """the total weight from the struct variables s = [thickness_cp, aero_loads_copy]"""
    return structures_model(s[num_cp_thickness:], s[:num_cp_thickness])[1]


class Subproblem:
    """
    One subproblem, owning the slice idx of x, in QNC's interface: solve() runs OpenSQP on the subproblem's augmented
    Lagrangian merit function and returns its new variables, phi, and the Jacobians of phi (its own columns) and of the
    active local constraints; residual() is the gradient of the subproblem's Lagrangian L_mu + w^T hi + z^T gi w.r.t.
    x[idx] at any x.

    Subclasses define idx (the subproblem's slice of x), X_SCALER, C_SCALER, other(x) (what the merit function takes
    from the rest of x), phi(v, other), merit(v, other, y, mu) and local_constraints(v) (hi = 0, or gi <= 0 for the
    struct subproblem), all in physical units. Local multipliers w and z are those of the constraints scaled by
    C_SCALER.
    """

    def __init__(self):
        self.merit_jit = jax.jit(self.merit)
        self.grad_merit = jax.jit(jax.grad(self.merit))
        self.con, self.jac = jax.jit(self.local_constraints), jax.jit(jax.jacrev(self.local_constraints))
        self.jac_phi_v = jax.jit(jax.jacfwd(self.phi))
        self.B = None   # OpenSQP's BFGS matrix (in its scaled variables) from the last solve, warm-starts the next one

    def split(self, x):
        """the subproblem's variables v and its other from x"""
        x = jnp.asarray(x, dtype=float)
        return x[self.idx], self.other(x)

    def sqp(self, x, y, mu, con, jac, **bounds):
        """OpenSQP on the subproblem's merit function from x's values, subject to con(v) (with cl, cu) and the bounds
        xl, xu in **bounds; the subproblem's new physical v, OpenSQP's pi and the subproblem's other."""
        v0, other = self.split(x)
        y, mu = jnp.asarray(y), jnp.asarray(mu)
        # jnp.asarray: modopt passes numpy arrays, which jax.jit would compile for separately
        prob = mo.ProblemLite(x0=np.asarray(v0),
                              obj=lambda v: np.float64(self.merit_jit(jnp.asarray(v), other, y, mu)),
                              grad=lambda v: np.array(self.grad_merit(jnp.asarray(v), other, y, mu)),
                              con=lambda v: np.array(con(jnp.asarray(v))),
                              jac=lambda v: np.array(jac(jnp.asarray(v))),
                              x_scaler=self.X_SCALER, c_scaler=self.C_SCALER, **bounds)
        # opt_tol 1e-8: tighter tolerances are out of reach for some solves, which then run to maxiter
        # warm start: the option seeds BFGS's first update, B_k the first QP (it starts as the identity)
        optimizer = mo.OpenSQP(prob, maxiter=50, opt_tol=1e-8, feas_tol=1e-9, turn_off_outputs=True,
                               bfgs_init_lag_hess=self.B)
        if self.B is not None: optimizer.QN.B_k = self.B
        optimizer.solve()
        self.B = optimizer.QN.B_k
        # OpenSQP's x is in its scaled variables, and its pi are those of the constraints scaled by C_SCALER
        return jnp.asarray(optimizer.results['x'] / self.X_SCALER), np.asarray(optimizer.results['pi']), other

    def local(self, v):
        """the local constraints at v, scaled by C, and their Jacobian w.r.t. v"""
        return self.C * np.array(self.con(v)), self.C[:, None] * np.array(self.jac(v))

    def residual(self, x, y, mu, data, refit=False):
        v, other = self.split(x)
        g = np.array(self.grad_merit(v, other, jnp.asarray(y), jnp.asarray(mu)))
        c, J = self.local(v)
        if refit:   # the multipliers minimizing the residual at x: w free, z >= 0 on the active gi, 0 elsewhere
            free = self.equality | (c >= -ACTIVE_TOL)
            lo = np.where(self.equality, -np.inf, 0.0)[free]
            lam = lsq_linear(J[free].T, -g, bounds=(lo, np.inf)).x if free.any() else np.zeros(0)
            self.multipliers = np.zeros(c.size)
            self.multipliers[free] = lam
        return g + J.T @ self.multipliers

    def outputs(self, x, v, other, outputs):
        """QNC's outputs for the subproblem's new v: x, phi, jac_phi (this subproblem's columns), jac_active and hess"""
        x_new = np.array(x, dtype=float)
        x_new[self.idx] = np.asarray(v)
        c, J = self.local(v)
        outputs["x"] = x_new
        outputs["phi"] = np.array(self.phi(v, other))   # other is unchanged by this solve: phi at the new x
        outputs["jac_phi"] = np.array(self.jac_phi_v(v, other))
        outputs["jac_active"] = J[self.equality | (c >= -ACTIVE_TOL)]
        outputs["hess"] = self.X_SCALER[:, None] * self.B * self.X_SCALER   # B is in OpenSQP's scaled variables


class AeroSubproblem(Subproblem):
    """Owns [twist_cp, htail_rotation, weight_copy]: minimizes the drag of the wing + htail subject to
    total lift = weight_copy and zero pitching moment (trim)."""

    idx = AERO
    X_SCALER = np.concatenate([np.full(num_cp_twist, 10.0), [10.0], [1e-3]])
    C_SCALER = np.array([1e-2, 1e1])   # lift - weight_copy (N), CM
    C = C_SCALER
    equality = np.array([True, True])

    @staticmethod
    def other(xp):
        """[the struct variables, the weight they give]"""
        s = xp[STRUCT]
        return jnp.concatenate([s, jnp.reshape(weight_of(s), 1)])

    def phi(self, v, other):
        return coupling(wing_loads(v), other[num_cp_thickness:-1], other[-1], v[-1])

    def merit(self, v, other, y, mu):
        CD, aero_loads, _, _ = aero_model_trim(v[:num_cp_twist], v[num_cp_twist])   # one VLM solve for both
        c = coupling(aero_loads, other[num_cp_thickness:-1], other[-1], v[-1])
        return 1e2 * CD + jnp.sum(y * c) + 0.5 * jnp.sum(mu * c**2)

    def local_constraints(self, v):
        _, _, lift, CM = aero_model_trim(v[:num_cp_twist], v[num_cp_twist])
        return jnp.stack([lift - v[-1], CM])

    def solve(self, x, y, mu, data, outputs):
        v, pi, other = self.sqp(x, y, mu, self.con, self.jac, cl=np.zeros(2), cu=np.zeros(2))
        # OpenSQP's Lagrangian is f - pi^T c, so w = -pi for the equalities hi = 0
        self.multipliers = -pi
        self.outputs(x, v, other, outputs)


class StructSubproblem(Subproblem):
    """Owns [thickness_cp, aero_loads_copy]: sizes the spar for stress and minimum gauge.

    Its local inequalities gi <= 0 are, in OpenSQP's order of pi, the thickness lower bounds, the upper bounds,
    then the KS stress. The thickness bounds are the minimum gauge, active over most of the span at the solution,
    and the outer radius of the tube spar, which keeps OpenSQP's iterates where the tube model is physical."""

    idx = STRUCT
    X_SCALER = np.concatenate([np.full(num_cp_thickness, 1e2), np.full(2 * num_nodes, 1e-2)])
    C_SCALER = np.array([1e-2])
    XL = np.concatenate([np.full(num_cp_thickness, min_gauge), np.full(2 * num_nodes, -np.inf)])
    XU = np.concatenate([np.full(num_cp_thickness, thickness_max), np.full(2 * num_nodes, np.inf)])
    LB, UB = np.where(np.isfinite(XL))[0], np.where(np.isfinite(XU))[0]
    C = np.concatenate([X_SCALER[LB], X_SCALER[UB], C_SCALER])   # gi scaled as OpenSQP scales its constraints
    equality = np.zeros(len(LB) + len(UB) + 1, dtype=bool)

    @staticmethod
    def other(xp):
        """[the aero variables, the wing loads they give]"""
        a = xp[AERO]
        return jnp.concatenate([a, wing_loads(a)])

    def phi(self, v, other):
        return coupling(other[AERO.stop:], v[num_cp_thickness:], weight_of(v), other[WEIGHT])

    def merit(self, v, other, y, mu):
        c = self.phi(v, other)
        return jnp.sum(y * c) + 0.5 * jnp.sum(mu * c**2)   # the drag term is constant in this subproblem

    def __init__(self):
        super().__init__()
        self.stress = jax.jit(self.stress_constraint)
        self.jac_stress = jax.jit(jax.jacrev(self.stress_constraint))

    @staticmethod
    def stress_constraint(v):
        max_sigma_mpa, _ = structures_model(v[num_cp_thickness:], v[:num_cp_thickness])
        return jnp.reshape(max_sigma_mpa - sigma_yield_mpa, 1)

    def local_constraints(self, v):
        return jnp.concatenate([self.XL[self.LB] - v[self.LB], v[self.UB] - self.XU[self.UB],
                                self.stress_constraint(v)])

    def solve(self, x, y, mu, data, outputs):
        # OpenSQP gets the stress as its constraint (c <= 0) and the thickness limits as bounds
        v, pi, other = self.sqp(x, y, mu, self.stress, self.jac_stress,
                                cl=np.full(1, -np.inf), cu=np.zeros(1), xl=self.XL, xu=self.XU)
        # OpenSQP's Lagrangian is f - pi^T c with c = [v - xl, xu - v, -stress] >= 0, i.e. c = -gi, so z = pi
        self.multipliers = pi
        self.outputs(x, v, other, outputs)


subproblems = [AeroSubproblem(), StructSubproblem()]

# evaluate both models once at the initial design to initialize the copies
_, aero_loads_init, _, _ = aero_model_trim(twist_cp0, htail_rotation0)
_, weight_init = structures_model(aero_loads_init, thickness_cp0)
x0 = np.concatenate([twist_cp0, [htail_rotation0, float(weight_init)], thickness_cp0, np.array(aero_loads_init)])

# the typical size of each variable, the same scaling OpenSQP uses inside each subproblem: QNC works in x / scale
scale = 1.0 / np.concatenate([AeroSubproblem.X_SCALER, StructSubproblem.X_SCALER])

opt = QNC(subproblems=subproblems,
          x0=x0,
          mu0=np.full(2 * num_nodes + 1, 10.0),
          max_mu=1e6, 
          rho=1.2, 
          tau=0.5, 
          feas_tol=1e-5, 
          opt_tol=1e-5, 
          max_outer_iter=40, 
          max_inner_iter=20,
          scale=scale,)
opt.solve()

x = opt.x
twist_cp, htail_rotation, thickness_cp = x[TWIST], x[ROTATION], x[THICKNESS]
CD, _, lift, CM = aero_model_trim(twist_cp, htail_rotation)
max_sigma_mpa, weight = structures_model(x[LOADS], thickness_cp)
print('Sweeps: ', len(opt.history["optimality"]), '  Final optimality: ', opt.history["optimality"][-1],
      '  Final feasibility: ', opt.history["feasibility"][-1])
print('Max von Mises stress, (KS) (MPa): ', float(max_sigma_mpa))
print('Min wall thickness (mm): ', float(np.min(bspline_thickness @ thickness_cp)) * 1e3)
print('Lift (N): ', float(lift), '  Weight (N): ', float(weight))
print('Htail rotation (deg): ', float(np.degrees(htail_rotation)), '  CM: ', float(CM))

# compare with the monolithic solution (the same problem solved with one SLSQP): ||x - x*|| in
# [twist_cp, htail_rotation, thickness_cp] after every subproblem solve and Newton step, and for x0
solution = np.load(os.path.join(RANGER2, 'monolithic_solution.npz'))
x_history = np.array(opt.history["x"])
error = np.linalg.norm(np.hstack([x_history[:, TWIST], x_history[:, [ROTATION]], x_history[:, THICKNESS]])
                       - np.concatenate([solution['twist_cp'], [solution['htail_rotation']], solution['thickness_cp']]),
                       axis=1)
print('CD: ', float(CD))
print('CD (monolithic): ', float(solution['CD']))
print('||x - x*||: ', error[-1])

np.savez(os.path.join(HERE, 'ranger2_qnc3.npz'),
         opt_history=opt.history["optimality"], feas_history=opt.history["feasibility"], error=error)

# optimized twist and thickness
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))
ax1.plot(y, np.degrees(bspline_twist @ twist_cp))
ax1.set_xlabel('Spanwise location (m)')
ax1.set_ylabel('Twist (deg)')
ax2.plot(y_elem, (bspline_thickness @ thickness_cp) * 1e3)
ax2.set_xlabel('Spanwise location (m)')
ax2.set_ylabel('Spar wall thickness (mm)')
plt.tight_layout()

# optimality and feasibility after every sweep, and the design error after every subproblem solve and Newton step
iterations = np.arange(1, len(opt.history["feasibility"]) + 1)
fig, axs = plt.subplots(1, 3, figsize=(8, 2.5))
axs[0].semilogy(iterations, opt.history["optimality"], color='tab:blue', linewidth=2)
axs[1].semilogy(iterations, opt.history["feasibility"], color='tab:orange', linewidth=2)
axs[2].plot(np.log10(error), color='tab:red', linewidth=2)
for ax, label in zip(axs, ['Optimality', 'Feasibility', r"$\log_{10}\Vert x - x^*\Vert$"]):
    ax.set_xlabel('Iteration')
    ax.set_ylabel(label)
    ax.grid(color='lavender', alpha=0.5, axis='y')
plt.tight_layout()
plt.show()

# the aircraft with the optimized (twisted) wing and (pitched) htail, and their VLM meshes colored by the pressure
# coefficient on one color scale symmetric about Cp = 0: the wing's Cp is positive (lift), the htail's negative
out = solve_aero_trim(twist_cp, htail_rotation)
cps = [panel_pressure(s["mesh"], s["sec_forces"], s["normals"], orient="up") / q for s in out["surfaces"]]
cp_max = float(max(np.abs(cp).max() for cp in cps))
plotter = pv.Plotter()
htail_pitch.pitched_aircraft(htail_rotation, twist_ffd.twisted_aircraft(twist_cp)).plot(
    color='silver', opacity=0.3, title='', plotter=plotter)
for s, cp in zip(out["surfaces"], cps):
    plotter.add_mesh(to_pyvista_mesh(s["mesh"], {"Cp": cp}), scalars="Cp", cmap="coolwarm", clim=(-cp_max, cp_max),
                     show_edges=True, show_scalar_bar=False)
set_view(plotter)
plotter.show()
