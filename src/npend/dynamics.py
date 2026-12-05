"""Rigid-body dynamics of an n-link pendulum on a cart.

q = [x, theta_1 ... theta_n]; theta_i is the absolute angle of link i from upright.
Equation of motion: M(q) qdd + bias(q, qd) = [f_cart, 0, ...] + tau_ext (friction is
added elsewhere).
"""

import jax
import jax.numpy as jnp
from jax import Array

from npend.params import G, PhysParams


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


def xdot(p: PhysParams, x: Array, f_cart: Array, tau_ext: Array) -> Array:
    """State derivative. Friction is not included."""
    n1 = x.shape[0] // 2
    q, qd = x[:n1], x[n1:]
    rhs = tau_ext.at[0].add(f_cart) - bias(p, q, qd)
    qdd = jnp.linalg.solve(mass_matrix(p, q), rhs)
    return jnp.concatenate([qd, qdd])


def rk4(p: PhysParams, x: Array, f_cart: Array, tau_ext: Array, dt: float) -> Array:
    k1 = xdot(p, x, f_cart, tau_ext)
    k2 = xdot(p, x + 0.5 * dt * k1, f_cart, tau_ext)
    k3 = xdot(p, x + 0.5 * dt * k2, f_cart, tau_ext)
    k4 = xdot(p, x + dt * k3, f_cart, tau_ext)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
