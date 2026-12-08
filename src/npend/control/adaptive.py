"""Tracker that also estimates the joints' viscous damping and compensates for it.

The classical tracker (`tracker.py`) follows a reference planned for the nominal plant.  A light
last link that spins fast loses a large part of its energy to joint damping within one motion, so
a plant whose damping is half or twice the nominal leaves the reference early and the feedback
cannot bring it back (docs/reports/method-search/trackable-library.md).

Here the filter's state is [z, theta] with b_joint = nominal * exp(theta) for the joints in
`joints`.  Along the reference the plant is linearized as dz' = A dz + B du + G theta, theta' =
theta, and the same two Riccati recursions as the classical tracker, run on that augmented
system, give
  - the filter gains for z and theta (theta has prior standard deviation SIGMA), and
  - the feedback u = u_ff - K_fb (z - z_ref) - K_th theta: K_th is what the quadratic cost asks
    the motor to add when the damping is off by theta.
The filter predicts with the nonlinear model at the estimated damping.  During the hold after
the reference the estimate is frozen (damping is not observable at rest).

With `estimate=False` the filter gains of theta are zero and the policy keeps the theta it starts
with (`init_state(d, theta)`): the tracker for a damping that is known beforehand.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from npend.control.lqg import cost, kalman_along, lqr_along, noise, steady, steady_filter_cov
from npend.control.model import delay_ticks, linearize_tick, measure_matrix, tick, tick_free
from npend.control.tracker import design
from npend.params import nominal
from npend.planner.library import Reference

SIGMA = 0.5            # prior standard deviation of theta (`sample` draws exp(theta) in 0.5 .. 2: 0.40)
W_THETA = 1e-4         # random walk of theta per tick, as a standard deviation
W_SCALE = 0.1          # the classical filter's process-noise standard deviations times this, when estimating:
                       # with the classical values the filter blames a damping error on noise and learns it too late
THETA_MAX = 1.0        # |theta| is clipped here (exp(1) = 2.7)


class AdaptiveDesign(NamedTuple):   # tables for one reference followed by a hold; row K is the hold
    z_ref: Array                  # (K+1, 2n+3)
    u_ff: Array                   # (K+1,)
    K_fb: Array                   # (K+1, 2n+3)
    K_th: Array                   # (K+1, q)
    L: Array                      # (K+1, 2n+3, n+1)
    L_th: Array                   # (K+1, q, n+1)
    joints: tuple                 # the q joints whose damping theta scales
    n_ticks: int                  # K
    delay: int                    # command delay in ticks


class AdaptiveState(NamedTuple):
    z: Array                      # (2n+3,) estimate of the state at the start of the coming tick, before its reading
    theta: Array                  # (q,) estimate of the log of damping / nominal damping
    queue: Array                  # (max(delay, 1),) commands issued and not yet acting, oldest first


def with_theta(p, joints: tuple, theta):
    """`p` with the viscous damping of `joints` scaled by exp(theta)."""
    scale = jnp.ones_like(p.b_joint).at[jnp.asarray(joints)].set(jnp.exp(theta))
    return p._replace(b_joint=p.b_joint * scale)


def theta_of(p, p_true, joints: tuple):
    """The theta at which `with_theta(p, joints, theta)` has the damping of `p_true`."""
    return jnp.log(p_true.b_joint / p.b_joint)[jnp.asarray(joints)]


def design_adaptive(n: int, grade: str, ref: Reference, hw=None, p=None, joints: tuple | None = None,
                    estimate: bool = True, sigma: float = SIGMA, w_scale: float | None = None) -> AdaptiveDesign:
    """Tables for tracking `ref` and then holding its target while estimating (`estimate`) the
    damping of `joints` (default: every joint) and compensating for it.  `w_scale` scales the
    filter's process-noise standard deviations (default: W_SCALE when estimating, else 1)."""
    cfg, p_nom, hw_nom = nominal(n, grade)
    hw = hw_nom if hw is None else hw
    p = p_nom if p is None else p
    joints = tuple(range(n)) if joints is None else tuple(int(j) for j in joints)
    if not joints or len(set(joints)) != len(joints) or not all(0 <= j < n for j in joints):
        raise ValueError(f"joints must be distinct joints of 0 .. {n - 1}, got {joints}")
    w_scale = (W_SCALE if estimate else 1.0) if w_scale is None else w_scale
    base = design(n, grade, ref, hw=hw, p=p)
    z_ref, u_ff, K = base.z_ref, base.u_ff, base.n_ticks
    nz, q = 2 * n + 3, len(joints)
    f_max = float(hw.f_max)

    p0 = p._replace(mu_joint=p.mu_joint * 0, mu_cart=p.mu_cart * 0)      # as `linearize_tick`

    def lin(z, u):
        A, B = linearize_tick(cfg, p, hw, z, u)
        G = jax.jacfwd(lambda th: tick_free(cfg, with_theta(p0, joints, th), hw, z, u))(jnp.zeros(q))
        return A, B, G

    As, Bs, Gs = (np.asarray(M) for M in jax.vmap(lin)(z_ref[:K], u_ff[:K]))
    A_T, B_T = (np.asarray(M) for M in linearize_tick(cfg, p, hw, z_ref[K], 0.0))
    A_0 = np.asarray(linearize_tick(cfg, p, hw, z_ref[0], 0.0)[0])

    C = np.asarray(measure_matrix(n))
    Q, R = cost(n, f_max)
    W, V = noise(n, f_max, float(cfg.control_dt), float(hw.cart_res), float(hw.enc_res))
    W = W * w_scale**2
    K_T, L_T, P_T = steady(A_T, B_T, C, Q, R, W, V)
    down = np.cos(np.asarray(z_ref[K, 1:n + 1])) < 0.0
    K_hold = steady(A_T, B_T, C, cost(n, f_max, hold=True, down=down)[0], R, W, V)[0]     # as `design`

    def block(zz, tt):
        M = np.zeros((nz + q, nz + q))
        M[:nz, :nz], M[nz:, nz:] = zz, tt
        return M

    Aa = np.zeros((K, nz + q, nz + q))
    Aa[:, :nz, :nz], Aa[:, :nz, nz:], Aa[:, nz:, nz:] = As, Gs, np.eye(q)
    Ba = np.concatenate([Bs, np.zeros((K, q))], axis=1)
    Ca = np.concatenate([C, np.zeros((n + 1, q))], axis=1)
    # at the hold nothing moves, so theta costs nothing there: the end condition has no theta part
    K_aug = np.concatenate([lqr_along(Aa, Ba, block(Q, 0.0), R, block(P_T, 0.0)),
                            np.concatenate([K_hold, np.zeros(q)])[None]])
    if estimate:
        S0 = block(steady_filter_cov(A_0, C, W, V), np.eye(q) * sigma**2)
        L_aug = kalman_along(Aa, Ca, block(W, np.eye(q) * W_THETA**2), V, S0)
        L_aug[K] = np.concatenate([L_T, np.zeros((q, n + 1))])
    else:
        L_aug = np.concatenate([kalman_along(As, C, W, V, steady_filter_cov(A_0, C, W, V)),
                                np.zeros((K + 1, q, n + 1))], axis=1)
        L_aug[K, :nz] = L_T

    return AdaptiveDesign(z_ref=z_ref, u_ff=u_ff, K_fb=jnp.asarray(K_aug[:, :nz]), K_th=jnp.asarray(K_aug[:, nz:]),
                          L=jnp.asarray(L_aug[:, :nz]), L_th=jnp.asarray(L_aug[:, nz:]), joints=joints,
                          n_ticks=K, delay=base.delay)


def init_state(d: AdaptiveDesign, theta=None) -> AdaptiveState:
    """Estimate at the reference start, no commands in flight; theta 0 (nominal damping) unless given."""
    theta = jnp.zeros(len(d.joints), dtype=jnp.float64) if theta is None else jnp.asarray(theta, dtype=jnp.float64)
    return AdaptiveState(z=d.z_ref[0], theta=theta, queue=jnp.zeros(max(d.delay, 1), dtype=jnp.float64))


def make_policy(n: int, grade: str, d: AdaptiveDesign, hw=None, p=None):
    """The policy(ps, y, t) -> (ps, cmd) for `env.rollout`; pure, works under jit and vmap.
    Raises ValueError when `d` was designed for another command delay than this hardware's."""
    cfg, p_nom, hw_nom = nominal(n, grade)
    hw = hw_nom if hw is None else hw
    p = p_nom if p is None else p
    if d.delay != delay_ticks(cfg, hw):
        raise ValueError(f"design is for a delay of {d.delay} ticks, this hardware's delay is "
                         f"{delay_ticks(cfg, hw)} ticks")
    C = measure_matrix(n)
    K, m = d.n_ticks, d.delay

    def policy(ps: AdaptiveState, y, t):
        i = jnp.minimum(t, K)
        j = jnp.minimum(t + m, K)
        innov = y - C @ ps.z
        z = ps.z + d.L[i] @ innov
        theta = jnp.clip(ps.theta + d.L_th[i] @ innov, -THETA_MAX, THETA_MAX)
        p_hat = with_theta(p, d.joints, theta)

        z_next = None
        zp = z
        for k in range(m):
            zp = tick(cfg, p_hat, hw, zp, ps.queue[k])
            if k == 0:
                z_next = zp

        cmd = jnp.clip(d.u_ff[j] - d.K_fb[j] @ (zp - d.z_ref[j]) - d.K_th[j] @ theta, -hw.f_max, hw.f_max)

        if m > 0:
            queue = jnp.concatenate([ps.queue[1:], cmd[None]])
        else:
            z_next = tick(cfg, p_hat, hw, z, cmd)
            queue = cmd[None]
        return AdaptiveState(z=z_next, theta=theta, queue=queue), cmd

    return policy
