"""The controller's own one-tick model of the plant.

The augmented state is z = [x, f_applied], shape (2n+3,).  `tick` reproduces one control
tick of `realism.plant_step` (clip to the speed-dependent force limits, motor lag, RK4)
for a command held constant over the tick.  The command delay is not part of the model:
the caller feeds `tick` the command that reaches the motor, i.e. the one sent
`delay_ticks` ticks earlier.  Pushes and delay jitter are not modelled.
"""

import jax
import jax.numpy as jnp
from jax import Array

from npend.dynamics import rk4
from npend.params import PHYS_DT
from npend.realism import force_limits


def delay_ticks(cfg, hw) -> int:
    """Command delay in whole control ticks: delay_steps / substeps.  Raises ValueError when the
    delay is not a whole number of ticks (the predictor and `tick` model whole ticks only)."""
    steps = int(hw.delay_steps)
    if steps % cfg.substeps:
        raise ValueError(f"delay of {steps} physics steps is not a whole number of control ticks "
                         f"({cfg.substeps} physics steps per tick)")
    return steps // cfg.substeps


def _tick(cfg, p, hw, z, u, limited: bool) -> Array:
    n = cfg.n
    alpha = 1.0 - jnp.exp(-PHYS_DT / hw.tau_motor)
    u = jnp.asarray(u, dtype=jnp.float64)
    if limited:
        u = jnp.clip(u, -hw.f_max, hw.f_max)
    tau_ext = jnp.zeros(n + 1, dtype=jnp.float64)

    def substep(carry, _):
        x, f = carry
        if limited:
            lo, hi = force_limits(hw, x[n + 1])
            target = jnp.clip(u, lo, hi)
        else:
            target = u
        f = f + alpha * (target - f)
        x = rk4(p, x, f, tau_ext, PHYS_DT)
        return (x, f), None

    (x, f), _ = jax.lax.scan(substep, (z[:-1], z[-1]), None, length=cfg.substeps)
    return jnp.concatenate([x, f[None]])


def tick(cfg, p, hw, z, u) -> Array:
    """One control tick from z with motor target u held (clipped to +-f_max and to the
    speed-dependent force limits, as in the plant)."""
    return _tick(cfg, p, hw, z, u, True)


def tick_free(cfg, p, hw, z, u) -> Array:
    """`tick` without force limits, a smooth map suited to linearization."""
    return _tick(cfg, p, hw, z, u, False)


def linearize_tick(cfg, p, hw, z, u) -> tuple[Array, Array]:
    """(A, B) of `tick_free` at (z, u) with joint and cart friction set to zero."""
    p0 = p._replace(mu_joint=p.mu_joint * 0, mu_cart=p.mu_cart * 0)
    u = jnp.asarray(u, dtype=jnp.float64)
    A = jax.jacfwd(lambda zz: tick_free(cfg, p0, hw, zz, u))(z)
    B = jax.jacfwd(lambda uu: tick_free(cfg, p0, hw, z, uu))(u)
    return A, B


def measure_matrix(n: int) -> Array:
    """C (n+1, 2n+3) with y = C z: cart position, theta_1, theta_2 - theta_1, ..."""
    C = jnp.zeros((n + 1, 2 * n + 3), dtype=jnp.float64)
    C = C.at[0, 0].set(1.0).at[1, 1].set(1.0)
    for i in range(2, n + 1):
        C = C.at[i, i].set(1.0).at[i, i - 1].set(-1.0)
    return C
