"""Independent reference: Euler-Lagrange equations of kinetic - potential via autodiff."""

import jax
import jax.numpy as jnp

from npend.dynamics import kinetic, potential


def lagrangian_qdd(p, q, qd, Q):
    """Accelerations from d/dt(dL/dqd) - dL/dq = Q, with L = kinetic - potential.

    Uses only kinetic and potential; never mass_matrix or bias.
    """
    def lag(q_, qd_):
        return kinetic(p, q_, qd_) - potential(p, q_)

    dL_dqd = jax.grad(lag, 1)
    # d/dt(dL/dqd) = (d2L/dqd2) qdd + (d2L/dqd dq) qd
    Hqdqd = jax.jacfwd(dL_dqd, 1)(q, qd)
    Hqdq = jax.jacfwd(dL_dqd, 0)(q, qd)
    dL_dq = jax.grad(lag, 0)(q, qd)
    rhs = Q + dL_dq - Hqdq @ qd
    return jnp.linalg.solve(Hqdqd, rhs)
