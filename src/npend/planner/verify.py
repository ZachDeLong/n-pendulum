"""Verification of a planned motion: replay it through the simulator's own dynamics.

The planner's model smooths friction and is only enforced at the collocation knots, so a
motion can work inside the optimizer and fail in the simulator.  `check` resamples the knots
to the control rate, replays short open-loop windows from the reference and measures how far
each drifts, and measures limit use on the control-rate reference rather than at the knots.

Unlike `model` and `nlp`, this module runs JAX.
"""

import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.interpolate import CubicHermiteSpline

from npend.dynamics import rk4
from npend.params import PHYS_DT, PhysParams
from npend.planner.model import PlanModel
from npend.planner.nlp import MARGIN, Knots, Limits

WINDOW_S = 0.1
WINDOW_TOL_ANGLE = 2e-3   # rad
WINDOW_TOL_CART = 1e-3    # m
DIVERGE_ANGLE = math.radians(5)
USE_SLACK = 1.02          # limits may be exceeded between knots by 2% of the margin (never past the real limit)


@dataclass(frozen=True)
class Verdict:
    ok: bool
    window_angle: float      # rad, worst link-angle error at the end of any window
    window_cart: float       # m
    t_diverge: float | None  # s into one full open-loop replay when a link angle first errs by DIVERGE_ANGLE
    final_angle: float       # rad, worst link-angle error at the end of the full replay
    use: Limits              # peak fraction of the grade's force limit, top speed and track used
    x_ref: np.ndarray
    f_ref: np.ndarray
    x_open: np.ndarray       # the full open-loop replay, for the video ghost


def resample(knots: Knots, control_dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Reference at the control rate: x_ref (K+1, 2n+2) at the ticks, f_ref (K,) per tick.

    The state is the cubic Hermite spline through the knot states and derivatives; the force
    of tick k is the knot force (linear between knots) at the middle of the tick.
    """
    t = np.asarray(knots.t, dtype=float)
    K = round((t[-1] - t[0]) / control_dt)
    ticks = t[0] + np.arange(K + 1) * control_dt
    x_ref = CubicHermiteSpline(t, np.asarray(knots.x, dtype=float),
                               np.asarray(knots.xd, dtype=float))(ticks)
    f_ref = np.interp(ticks[:-1] + control_dt / 2, t, np.asarray(knots.f, dtype=float))
    return x_ref, f_ref


def _replay(p, x0: Array, f_ref: Array, substeps: int) -> Array:
    tau = jnp.zeros(x0.shape[0] // 2)

    def tick(x, f):
        def step(x, _):
            return rk4(p, x, f, tau, PHYS_DT), None
        x, _ = jax.lax.scan(step, x, None, length=substeps)
        return x, x

    _, xs = jax.lax.scan(tick, x0, f_ref)
    return jnp.concatenate([x0[None], xs])


@partial(jax.jit, static_argnames="substeps")
def replay(p, x0, f_ref, substeps: int) -> Array:
    """(K+1, 2n+2) states at the ticks: rk4 at PHYS_DT, force f_ref[k] held over tick k,
    no external torque, the simulator's friction widths."""
    return _replay(p, jnp.asarray(x0), jnp.asarray(f_ref), substeps)


@partial(jax.jit, static_argnames="substeps")
def _window_ends(p, x0s, fs, substeps: int) -> Array:
    """(M, 2n+2) end states of M open-loop windows of equal length."""
    return jax.vmap(lambda x0, f: _replay(p, x0, f, substeps)[-1])(x0s, fs)


def sim_params(model: PlanModel) -> tuple[PhysParams, int]:
    """The simulator's parameters for the model's own physics, and physics steps per control tick.

    Raises ValueError if `model.control_dt` is not a whole number of physics steps.
    """
    def f(v):
        return jnp.asarray(v, dtype=jnp.float64)

    p = PhysParams(m_cart=f(model.m_cart), m=f(model.m), l=f(model.l), c=f(model.c), J=f(model.J),
                   b_joint=f(model.b_joint), mu_joint=f(model.mu_joint), b_cart=f(model.b_cart),
                   mu_cart=f(model.mu_cart))
    substeps = round(model.control_dt / PHYS_DT)
    if substeps < 1 or abs(substeps * PHYS_DT - model.control_dt) > 1e-9 * model.control_dt:
        raise ValueError(f"control_dt {model.control_dt} s is not a whole number of physics steps "
                         f"(PHYS_DT = {PHYS_DT} s)")
    return p, substeps


def allowed_use(scales: Limits) -> Limits:
    """The most of each limit a verified reference may use: USE_SLACK over its scale, never past the real limit."""
    return Limits(*(min(USE_SLACK * s, 1.0) for s in scales))


def check(model: PlanModel, knots: Knots, scales: Limits = MARGIN) -> Verdict:
    """Replay a planned motion through the simulator, with the model's own physics, and measure
    drift and limit use."""
    if knots.xd is None:
        raise ValueError("knots.xd is None: verification needs the state derivative at the knots")
    p, substeps = sim_params(model)
    n, dt = model.n, substeps * PHYS_DT
    x_ref, f_ref = resample(knots, dt)
    K = len(f_ref)

    # Windows: restart from the reference every W ticks, run open loop, compare at the end.
    W = round(WINDOW_S / dt)
    full, rest = divmod(K, W)
    starts, ends = [], []
    if full:
        s = np.arange(full) * W
        ends.append(np.asarray(_window_ends(p, x_ref[s], f_ref[:full * W].reshape(full, W),
                                           substeps)))
        starts.append(s + W)
    if rest:
        s = full * W
        ends.append(np.asarray(replay(p, x_ref[s], f_ref[s:], substeps))[-1:])
        starts.append(np.array([K]))
    err = np.abs(np.concatenate(ends) - x_ref[np.concatenate(starts)])
    window_angle = float(np.max(err[:, 1:n + 1], initial=0.0))
    window_cart = float(np.max(err[:, 0], initial=0.0))

    # One full open-loop replay, reported only.
    x_open = np.asarray(replay(p, x_ref[0], f_ref, substeps))
    ang = np.max(np.abs(x_open[:, 1:n + 1] - x_ref[:, 1:n + 1]), axis=1)
    bad = np.flatnonzero(~(ang < DIVERGE_ANGLE))    # NaN counts as diverged
    t_diverge = float(bad[0] * dt) if bad.size else None
    final_angle = float(ang[-1])

    # Limit use on the control-rate reference.  The force of a tick is held while the speed
    # runs from v[k] to v[k+1]; the sloped limit is linear in speed, so check both ends.
    v = x_ref[:, n + 1]
    v_max, f_max = model.v_max, model.f_max
    sgn = np.sign(f_ref)
    w = np.maximum(np.maximum(sgn * v[:-1], sgn * v[1:]), 0.0)   # speed along the force
    force = np.abs(f_ref) / f_max + scales.force * w / (scales.speed * v_max)
    use = Limits(force=float(np.max(force, initial=0.0)),
                 speed=float(np.max(np.abs(v)) / v_max),
                 track=float(np.max(np.abs(x_ref[:, 0])) / model.track_half))

    ok = bool(window_angle <= WINDOW_TOL_ANGLE and window_cart <= WINDOW_TOL_CART
              and all(u <= a for u, a in zip(use, allowed_use(scales))))
    return Verdict(ok=ok, window_angle=window_angle, window_cart=window_cart,
                   t_diverge=t_diverge, final_angle=final_angle, use=use,
                   x_ref=x_ref, f_ref=f_ref, x_open=x_open)
