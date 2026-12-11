"""Classical reference tracker: feedforward plus time-varying LQR feedback on a Kalman estimate.

`design` builds, on the host, the tables for one reference followed by a hold at its target:
the reference augmented state, the feedforward motor target and the feedback and observer gains
for every tick (row K is the hold).  `make_policy` returns a pure policy for `env.rollout` that
corrects its estimate with each encoder reading, predicts it across the command delay with the
queued commands, and sends u_ff - K_fb (z_pred - z_ref) at the tick when the command will act.
It uses only the readings, its own past commands, the reference and the grade's nominal
parameters.

Two options serve a rig that has been calibrated (`scripts/score_calibrated.py`); both are off by
default, and with them off the policy is the one every earlier result was measured with.  `integral`
gives the hold one more state, the time integral of the cart's position error, so that a constant
error (an encoder offset, a model error) no longer parks the cart away from where the reference ends.
`offsets` are the joint encoders' offsets as the calibration read them at rest; the policy removes
them from every reading.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from npend.control.lqg import (INT_FORCE_CAP, cost, hold_integral, kalman_along, lqr_along, noise, steady,
                               steady_filter_cov)
from npend.control.model import delay_ticks, linearize_tick, measure_matrix, tick
from npend.params import PHYS_DT, nominal
from npend.planner.library import Reference


class Design(NamedTuple):         # tables for one reference followed by a hold; row K is the hold
    z_ref: Array                  # (K+1, 2n+3): reference state and applied force at the start of each tick
    u_ff: Array                   # (K+1,): feedforward motor target for each tick
    K_fb: Array                   # (K+1, 2n+3)
    L: Array                      # (K+1, 2n+3, n+1)
    n_ticks: int                  # K
    delay: int                    # command delay in ticks
    k_int: float = 0.0            # gain on the integral of the cart's position error in the hold; 0: no integral state
    offsets: tuple | None = None  # (n,) joint encoder offsets removed from the readings, rad; None: none known


class TrackState(NamedTuple):
    z: Array                      # (2n+3,) estimate of the state at the start of the coming tick, before its reading
    queue: Array                  # (max(delay, 1),) commands issued and not yet acting, oldest first
    xi: Array = 0.0               # () integral of the cart's position error since the hold began, m s


def design(n: int, grade: str, ref: Reference, hw=None, p=None, integral: bool = False, offsets=None) -> Design:
    """Tables for tracking `ref` and then holding its target, on the grade's nominal parameters
    (`hw` and `p`, when given, replace the nominal hardware and physical parameters).  `integral`:
    the hold gain is designed with the integral of the cart's position error as one more state.
    `offsets`: the (n,) joint encoder offsets the policy removes from its readings."""
    # nominal(n, grade) is called for cfg and the defaults only; it validates the default-friction
    # parameters, not a `p` or `hw` passed in (those are the caller's to validate).
    cfg, p_nom, hw_nom = nominal(n, grade)
    hw = hw_nom if hw is None else hw
    p = p_nom if p is None else p
    f_max = float(hw.f_max)
    f = np.asarray(ref.f, dtype=np.float64)
    K = len(f)

    # applied force at tick starts, and the motor target that moves it there in one tick
    alpha = 1.0 - np.exp(-PHYS_DT / float(hw.tau_motor))
    a = 1.0 - (1.0 - alpha) ** cfg.substeps
    fa = np.zeros(K + 1)
    fa[1:K] = 0.5 * (f[:-1] + f[1:])
    z_ref = np.concatenate([np.asarray(ref.x, dtype=np.float64), fa[:, None]], axis=1)
    u_ff = np.zeros(K + 1)
    u_ff[:K] = fa[:K] + (fa[1:] - fa[:K]) / a
    u_ff = np.clip(u_ff, -f_max, f_max)

    lin = jax.vmap(lambda z, u: linearize_tick(cfg, p, hw, z, u))
    As, Bs = (np.asarray(M) for M in lin(jnp.asarray(z_ref[:K]), jnp.asarray(u_ff[:K])))
    A_T, B_T = (np.asarray(M) for M in linearize_tick(cfg, p, hw, jnp.asarray(z_ref[K]), 0.0))
    A_0, _ = linearize_tick(cfg, p, hw, jnp.asarray(z_ref[0]), 0.0)

    C = np.asarray(measure_matrix(n))
    Q, R = cost(n, f_max)
    W, V = noise(n, f_max, float(cfg.control_dt), float(hw.cart_res), float(hw.enc_res))
    K_T, L_T, P_T = steady(A_T, B_T, C, Q, R, W, V)

    down = np.cos(z_ref[K, 1:n + 1]) < 0.0                                      # links that hang at the target
    Q_hold = cost(n, f_max, hold=True, down=down)[0]                            # the hold has its own scales
    if integral:
        K_hold, k_int = hold_integral(A_T, B_T, Q_hold, R, float(cfg.control_dt))
    else:
        K_hold, k_int = steady(A_T, B_T, C, Q_hold, R, W, V)[0], 0.0

    K_fb = np.concatenate([lqr_along(As, Bs, Q, R, P_T), K_hold[None]])
    L = kalman_along(As, C, W, V, steady_filter_cov(np.asarray(A_0), C, W, V))
    L[K] = L_T

    return Design(z_ref=jnp.asarray(z_ref), u_ff=jnp.asarray(u_ff), K_fb=jnp.asarray(K_fb),
                  L=jnp.asarray(L), n_ticks=K, delay=delay_ticks(cfg, hw), k_int=k_int,
                  offsets=None if offsets is None else tuple(float(v) for v in np.asarray(offsets)))


def init_state(d: Design) -> TrackState:
    """Estimate at the reference start, no commands in flight."""
    return TrackState(z=d.z_ref[0], queue=jnp.zeros(max(d.delay, 1), dtype=jnp.float64),
                      xi=jnp.zeros((), dtype=jnp.float64))


def make_policy(n: int, grade: str, d: Design, hw=None, p=None):
    """The tracking policy(ps, y, t) -> (ps, cmd) for `env.rollout`; pure, works under jit and vmap.
    `hw` and `p`, when given, replace the nominal hardware and physical parameters of its model.
    Raises ValueError when `d` was designed for another command delay than this hardware's."""
    # as in `design`: nominal(n, grade) gives cfg and the defaults; it does not validate `p` or `hw`
    cfg, p_nom, hw_nom = nominal(n, grade)
    hw = hw_nom if hw is None else hw
    p = p_nom if p is None else p
    if d.delay != delay_ticks(cfg, hw):
        raise ValueError(f"design is for a delay of {d.delay} ticks, this hardware's delay is "
                         f"{delay_ticks(cfg, hw)} ticks")
    C = measure_matrix(n)
    K, m = d.n_ticks, d.delay
    k_int, dt = float(d.k_int), float(cfg.control_dt)
    y_off = jnp.zeros(n + 1) if d.offsets is None else jnp.concatenate([jnp.zeros(1), jnp.asarray(d.offsets)])
    xi_max = INT_FORCE_CAP * hw.f_max / abs(k_int) if k_int else 0.0
    x_end = d.z_ref[K, 0]

    def step(z, u):
        return tick(cfg, p, hw, z, u)

    def policy(ps: TrackState, y, t):
        i = jnp.minimum(t, K)
        j = jnp.minimum(t + m, K)
        y = y - y_off                                          # the offsets seen at rest, removed
        z = ps.z + d.L[i] @ (y - C @ ps.z)                    # correct with this tick's reading
        xi = ps.xi
        if k_int:                                              # in the hold, integrate the cart's position error
            xi = jnp.clip(xi + jnp.where(t >= K, dt * (y[0] - x_end), 0.0), -xi_max, xi_max)

        z_next = None                                          # the estimate one tick on
        zp = z                                                 # predicted state when cmd acts
        for k in range(m):
            zp = step(zp, ps.queue[k])
            if k == 0:
                z_next = zp

        cmd = d.u_ff[j] - d.K_fb[j] @ (zp - d.z_ref[j])
        if k_int:
            cmd = cmd - k_int * xi
        cmd = jnp.clip(cmd, -hw.f_max, hw.f_max)

        if m > 0:
            queue = jnp.concatenate([ps.queue[1:], cmd[None]])
        else:
            z_next = step(z, cmd)
            queue = cmd[None]
        return TrackState(z=z_next, queue=queue, xi=xi), cmd

    return policy
