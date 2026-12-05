"""Rigid-body dynamics of an n-link pendulum on a cart.

q = [x, theta_1 ... theta_n]; theta_i is the absolute angle of link i from upright.
Equation of motion: M(q) qdd + bias(q, qd) = [f_cart, 0, ...] + friction(qd) + tau_ext.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from npend.params import G, PhysParams

COULOMB_EPS_JOINT = 1e-2  # rad/s
COULOMB_EPS_CART = 1e-3   # m/s


def com_positions(p: PhysParams, q: Array) -> Array:
    """(n, 2) centre of mass of each link, (horizontal, vertical)."""
    th = q[1:]
    jx = q[0] + jnp.cumsum(p.l * jnp.sin(th)) - p.l * jnp.sin(th)  # near joint of link i
    jy = jnp.cumsum(p.l * jnp.cos(th)) - p.l * jnp.cos(th)
    return jnp.stack([jx + p.c * jnp.sin(th), jy + p.c * jnp.cos(th)], axis=1)


def kinetic(p: PhysParams, q: Array, qd: Array) -> Array:
    """Kinetic energy from the velocity of each centre of mass (independent of mass_matrix)."""
    _, v = jax.jvp(lambda q_: com_positions(p, q_), (q,), (qd,))
    return (0.5 * p.m_cart * qd[0] ** 2
            + 0.5 * jnp.sum(p.m * jnp.sum(v ** 2, axis=1))
            + 0.5 * jnp.sum(p.J * qd[1:] ** 2))


def potential(p: PhysParams, q: Array) -> Array:
    return G * jnp.sum(p.m * com_positions(p, q)[:, 1])


def _coeffs(p: PhysParams) -> tuple[Array, Array, Array]:
    """a_i, mass beyond link i, and the (n, n) coupling l_min(i,j) * a_max(i,j)."""
    beyond = jnp.sum(p.m) - jnp.cumsum(p.m)
    a = p.m * p.c + p.l * beyond
    idx = jnp.arange(p.m.shape[0])
    lower = idx[:, None] < idx[None, :]
    K = jnp.where(lower, p.l[:, None] * a[None, :], p.l[None, :] * a[:, None])
    return a, beyond, K


def mass_matrix(p: PhysParams, q: Array) -> Array:
    a, beyond, K = _coeffs(p)
    th = q[1:]
    n = th.shape[0]
    C = jnp.cos(th[:, None] - th[None, :])
    diag = p.J + p.m * p.c ** 2 + p.l ** 2 * beyond
    links = K * C * (1.0 - jnp.eye(n)) + jnp.diag(diag)
    cross = a * jnp.cos(th)
    top = jnp.concatenate([jnp.sum(p.m)[None] + p.m_cart, cross])
    return jnp.concatenate([top[None, :], jnp.concatenate([cross[:, None], links], axis=1)], axis=0)


def bias(p: PhysParams, q: Array, qd: Array) -> Array:
    a, _, K = _coeffs(p)
    th, thd = q[1:], qd[1:]
    S = jnp.sin(th[:, None] - th[None, :])
    links = jnp.sum(K * S * thd[None, :] ** 2, axis=1) - a * G * jnp.sin(th)
    return jnp.concatenate([-jnp.sum(a * jnp.sin(th) * thd ** 2)[None], links])


def friction(p: PhysParams, qd: Array, eps_joint: float = COULOMB_EPS_JOINT,
             eps_cart: float = COULOMB_EPS_CART) -> Array:
    """(n+1,) generalized friction force; opposes motion.

    Joint i acts on the relative angular velocity; the generalized force on theta_i is
    tau_i - tau_{i+1} (there is no joint n+1).
    """
    thd = qd[1:]
    phid = thd - jnp.concatenate([jnp.zeros(1), thd[:-1]])
    tau = -(p.b_joint * phid + p.mu_joint * jnp.tanh(phid / eps_joint))
    f_links = tau - jnp.concatenate([tau[1:], jnp.zeros(1)])
    f_cart = -(p.b_cart * qd[0] + p.mu_cart * jnp.tanh(qd[0] / eps_cart))
    return jnp.concatenate([f_cart[None], f_links])


def xdot(p: PhysParams, x: Array, f_cart: Array, tau_ext: Array,
         eps_joint: float = COULOMB_EPS_JOINT, eps_cart: float = COULOMB_EPS_CART) -> Array:
    """State derivative."""
    n1 = x.shape[0] // 2
    q, qd = x[:n1], x[n1:]
    rhs = tau_ext.at[0].add(f_cart) + friction(p, qd, eps_joint, eps_cart) - bias(p, q, qd)
    qdd = jnp.linalg.solve(mass_matrix(p, q), rhs)
    return jnp.concatenate([qd, qdd])


def rk4(p: PhysParams, x: Array, f_cart: Array, tau_ext: Array, dt: float) -> Array:
    k1 = xdot(p, x, f_cart, tau_ext)
    k2 = xdot(p, x + 0.5 * dt * k1, f_cart, tau_ext)
    k3 = xdot(p, x + 0.5 * dt * k2, f_cart, tau_ext)
    k4 = xdot(p, x + dt * k3, f_cart, tau_ext)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def equilibrium(config: tuple[int, ...]) -> Array:
    """(n+1,) configuration at rest: cart at 0, link i up (theta = 0) if config[i] else down (pi)."""
    return jnp.concatenate([jnp.zeros(1), jnp.pi * (1.0 - jnp.asarray(config, dtype=jnp.float64))])


@jax.jit
def _rest_damping(p: PhysParams, q: Array) -> Array:
    """d qdd / d qd at rest in configuration q, Coulomb tanh slopes included."""
    n1 = q.shape[0]
    tau0 = jnp.zeros(n1)
    return jax.jacfwd(lambda qd: xdot(p, jnp.concatenate([q, qd]), 0.0, tau0)[n1:])(tau0)


def stiffness(p: PhysParams) -> float:
    """Largest |eigenvalue| of d qdd / d qd at rest, over all 2^n equilibria (host-side).

    The smoothed Coulomb terms have slope mu / COULOMB_EPS at zero speed, so short, light
    links make the velocity dynamics stiff.  RK4 is stable on the negative real axis for
    PHYS_DT * stiffness up to about 2.785.
    """
    n = p.m.shape[0]
    worst = 0.0
    for config in itertools.product((0, 1), repeat=n):
        D = np.asarray(_rest_damping(p, equilibrium(config)))
        worst = max(worst, float(np.abs(np.linalg.eigvals(D)).max()))
    return worst


def linearize(p: PhysParams, config: tuple[int, ...]) -> tuple[Array, Array]:
    """A = d xdot / d x and B = d xdot / d f_cart at the equilibrium, Coulomb terms excluded."""
    p = p._replace(mu_joint=p.mu_joint * 0, mu_cart=p.mu_cart * 0)
    n1 = len(config) + 1
    x0 = jnp.concatenate([equilibrium(config), jnp.zeros(n1)])
    tau0 = jnp.zeros(n1)
    A = jax.jacfwd(lambda x: xdot(p, x, 0.0, tau0))(x0)
    B = jax.jacfwd(lambda f: xdot(p, x0, f, tau0))(0.0)
    return A, B
