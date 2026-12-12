"""Planner model: the simulator's closed-form dynamics in CasADi.

Uses casadi and no other npend module at import time; it adds no JAX use of its own
(`from_nominal` imports `npend.params` when called).  Importing it still loads `jax`, through
`npend/__init__.py`; worker processes are kept off the GPU by the environment `batch` sets for
them, not by this module.
"""

from dataclasses import dataclass

import casadi as ca

G = 9.81  # m/s^2; same value as npend.params.G (not imported, see module docstring)
PLAN_EPS_JOINT = 0.5   # rad/s
PLAN_EPS_CART = 0.05   # m/s
SIM_EPS_JOINT = 1e-2   # rad/s; the simulator's widths (npend.dynamics.COULOMB_EPS_*), for polish
SIM_EPS_CART = 1e-3    # m/s


@dataclass(frozen=True)
class PlanModel:
    n: int
    grade: str
    m_cart: float
    m: tuple[float, ...]
    l: tuple[float, ...]
    c: tuple[float, ...]
    J: tuple[float, ...]
    b_joint: tuple[float, ...]
    mu_joint: tuple[float, ...]
    b_cart: float
    mu_cart: float
    f_max: float
    v_max: float
    track_half: float
    control_dt: float
    eps_joint: float = PLAN_EPS_JOINT
    eps_cart: float = PLAN_EPS_CART


def from_nominal(n: int, grade: str, length_scale: float = 1.0, joint_friction: float = 1.0,
                 last_tip_mass: float = 0.0, link_mass: float = 1.0, cart_mass: float = 1.0, cart_drive: float | None = None) -> PlanModel:
    """Plain-float copy of the nominal parameters of a grade (`joint_friction`, `last_tip_mass` and
    `link_mass`, `cart_mass` and `cart_drive` as in `params.nominal`)."""
    from npend.params import nominal  # lazy: pulls in jax

    cfg, p, hw = nominal(n, grade, length_scale, joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive)

    def tup(a):
        return tuple(float(v) for v in a)

    return PlanModel(
        n=n, grade=grade, m_cart=float(p.m_cart),
        m=tup(p.m), l=tup(p.l), c=tup(p.c), J=tup(p.J),
        b_joint=tup(p.b_joint), mu_joint=tup(p.mu_joint),
        b_cart=float(p.b_cart), mu_cart=float(p.mu_cart),
        f_max=float(hw.f_max), v_max=float(hw.v_max), track_half=float(hw.track_half),
        control_dt=float(cfg.control_dt),
    )


def xdot_fn(model: PlanModel) -> ca.Function:
    """CasADi function (x: (2n+2,), f: scalar newtons) -> xdot: (2n+2,); no external torque."""
    n = model.n
    m, l, c, J = model.m, model.l, model.c, model.J
    x = ca.SX.sym("x", 2 * n + 2)
    f = ca.SX.sym("f")
    q, qd = x[:n + 1], x[n + 1:]
    th, thd = [q[i + 1] for i in range(n)], [qd[i + 1] for i in range(n)]

    beyond = [sum(m[i + 1:]) for i in range(n)]
    a = [m[i] * c[i] + l[i] * beyond[i] for i in range(n)]

    def K(i, j):  # l_min(i,j) * a_max(i,j)
        return l[i] * a[j] if i < j else l[j] * a[i]

    M = ca.SX.zeros(n + 1, n + 1)
    M[0, 0] = sum(m) + model.m_cart
    for i in range(n):
        M[0, i + 1] = M[i + 1, 0] = a[i] * ca.cos(th[i])
        for j in range(n):
            if i == j:
                M[i + 1, j + 1] = J[i] + m[i] * c[i] ** 2 + l[i] ** 2 * beyond[i]
            else:
                M[i + 1, j + 1] = K(i, j) * ca.cos(th[i] - th[j])

    bias = [-sum(a[i] * ca.sin(th[i]) * thd[i] ** 2 for i in range(n))]
    for i in range(n):
        bias.append(sum(K(i, j) * ca.sin(th[i] - th[j]) * thd[j] ** 2 for j in range(n) if j != i)
                    - a[i] * G * ca.sin(th[i]))
    bias = ca.vertcat(*bias)

    phid = [thd[i] - (thd[i - 1] if i > 0 else 0) for i in range(n)]
    tau = [-(model.b_joint[i] * phid[i] + model.mu_joint[i] * ca.tanh(phid[i] / model.eps_joint))
           for i in range(n)]
    f_links = [tau[i] - (tau[i + 1] if i + 1 < n else 0) for i in range(n)]
    f_cart = -(model.b_cart * qd[0] + model.mu_cart * ca.tanh(qd[0] / model.eps_cart))
    fric = ca.vertcat(f_cart, *f_links)

    rhs = ca.vertcat(f, ca.SX.zeros(n)) + fric - bias
    qdd = ca.solve(M, rhs)
    return ca.Function("xdot", [x, f], [ca.vertcat(qd, qdd)])
