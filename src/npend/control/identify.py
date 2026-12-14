"""Identify a rig's physical constants from a short calibration run.

The calibration run starts with the links hanging at rest and moves the cart along a sum of
sines under a simple position loop for a few seconds (`calibration_run`).  It needs no model of
the links.  What it records is what a rig has: the encoder readings and the commands sent.

`identify` then fits the simulator's own physical parameters, as multipliers on the grade's
nominal values, so that the controller's one-tick model (`npend.control.model.tick_free`)
predicts the recorded readings: the record is cut into short windows, each window is simulated
open loop from the state read off the record at its start (positions from the encoders with the
offsets seen at rest removed, velocities from a local polynomial fit, the motor force from the
commands), and the mismatch at the encoders is minimized by damped Gauss-Newton steps on the
logs of the multipliers, with a weak prior at the nominal values.  Windows that fit badly after
a first pass (a push happened in them) are left out of a second.

Not every parameter can be told apart from encoder data; the ones that cannot stay near nominal.
What matters is that the fitted model predicts the rig, since the planner and the tracker only
use the model.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter

from npend.control.model import delay_ticks, measure_matrix, tick_free
from npend.env import reset, rollout
from npend.params import PHYS_DT

FREQS_HZ = (0.4, 0.8, 1.3, 1.9)        # the cart's sum of sines
AMPS = (1.0, 0.6, 0.4, 0.3)            # relative amplitudes
TRAVEL = 0.3                           # peak cart excursion as a share of the track half-length
RAMP_S = 1.0                           # s over which the motion fades in and out
LOOP_HZ = 4.0                          # bandwidth of the cart position loop
FORCE_CAP = 0.5                        # share of f_max the calibration may command
WINDOW_S = 0.25                        # s simulated open loop per window
STRIDE_S = 0.01                        # s between compared readings inside a window
SCALE_CART, SCALE_ANGLE = 5e-4, 2e-3   # m, rad: mismatch scales
PRIOR_GEOMETRY = 3.0                   # prior width of mass and geometry logs, in units of the grade's spread
PRIOR_FRICTION = 1.0                   # prior width of friction logs
SAVGOL = (21, 3)                       # readings and polynomial order of the velocity fit
OUTLIER = 3.0                          # windows whose mismatch is this many medians are dropped
STEPS = 25                             # Gauss-Newton steps per pass

FIELDS = ("m_cart", "m", "l", "c", "J", "b_joint", "mu_joint", "b_cart", "mu_cart")
_FRICTION = ("b_joint", "mu_joint", "b_cart", "mu_cart")


class Record(NamedTuple):
    y: np.ndarray        # (K+1, n+1) encoder readings
    u: np.ndarray        # (K,) commands
    failed: bool         # the plant failed during the run (the cart reached a track end)


class Fit(NamedTuple):
    p: tuple             # PhysParams of the fitted model
    theta: np.ndarray    # logs of the multipliers on nominal, in FIELDS order
    offsets: np.ndarray  # (n,) encoder offsets seen at rest
    cost0: float         # mean squared scaled mismatch with the nominal model
    cost: float          # the same with the fitted model (over the windows kept)
    windows: int         # windows used in the last pass
    dropped: int         # windows left out as outliers


def cart_motion(cfg, hw, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """(x_ref, v_ref), each (K+1,): the cart's reference position and speed over the run."""
    K = round(seconds / cfg.control_dt)
    t = np.arange(K + 1) * cfg.control_dt
    fade = np.clip(t / RAMP_S, 0.0, 1.0) * np.clip((seconds - t) / RAMP_S, 0.0, 1.0)
    wave = sum(a * np.sin(2 * np.pi * f * t) for a, f in zip(AMPS, FREQS_HZ))
    x = fade * wave
    x *= TRAVEL * float(hw.track_half) / np.abs(x).max()
    return x, np.gradient(x, cfg.control_dt)


def calibration_policy(cfg, p_nom, hw, seconds: float):
    """Cart loop and duration in ticks. After the sweep the loop keeps its last setpoint."""
    dt = cfg.control_dt
    x_ref, v_ref = (jnp.asarray(a) for a in cart_motion(cfg, hw, seconds))
    K = x_ref.shape[0] - 1
    total = float(p_nom.m_cart + p_nom.m.sum())
    w = 2 * np.pi * LOOP_HZ
    kp, kd, cap = total * w * w, 1.4 * total * w, FORCE_CAP * hw.f_max

    def policy(prev, y, t):
        i = jnp.minimum(t, K)
        speed = (y[0] - prev) / dt
        return y[0], jnp.clip(kp * (x_ref[i] - y[0]) + kd * (v_ref[i] - speed), -cap, cap)

    return policy, K


def calibration_run(cfg, p_nom, p_i, hw_i, key, seconds: float) -> Record:
    """Run the calibration on the rig (p_i, hw_i) from hanging at rest.  `p_nom` only sets the gains
    of the cart loop (from the nominal total mass)."""
    policy, K = calibration_policy(cfg, p_nom, hw_i, seconds)
    tr, _, _ = jax.jit(lambda s0: rollout(cfg, p_i, hw_i, s0, policy, jnp.zeros(()), K))(reset(cfg, key, (0,) * cfg.n))
    return Record(np.asarray(tr.y), np.asarray(tr.cmd), bool(np.asarray(tr.failed).any()))


def with_multipliers(p_nom, theta):
    """PhysParams with every field of FIELDS multiplied by exp of its entries of `theta`."""
    out, i = {}, 0
    for name in FIELDS:
        v = getattr(p_nom, name)
        k = v.size
        out[name] = v * jnp.exp(theta[i:i + k].reshape(v.shape))
        i += k
    return p_nom._replace(**out)


def n_multipliers(p_nom) -> int:
    return sum(int(getattr(p_nom, name).size) for name in FIELDS)


def make_identify(cfg, p_nom, hw, frac: float, seconds: float, *, lowpass_hz: float | None = None):
    """fn(record) -> Fit for calibration runs of `seconds` on this grade (compiles once).

    `lowpass_hz` is off by default, and with it off the fit is the one every result up to probe 24 used.  With it,
    the readings and the commands are low-pass filtered at that frequency (second-order Butterworth run forwards
    and backwards, so no phase shift) before anything else is done with them.  Motion the model has no term for
    above that frequency, such as a drive resonance the calibration's own cart loop sets ringing, is then neither
    in the states the windows start from nor in the readings they are compared with (probe 25)."""
    n, dt = cfg.n, cfg.control_dt
    K = round(seconds / dt)
    W, stride, delay = round(WINDOW_S / dt), max(round(STRIDE_S / dt), 1), delay_ticks(cfg, hw)
    half = SAVGOL[0] // 2
    starts = np.arange(half, K - W - half, W)
    C = measure_matrix(n)
    beta = float(np.exp(-PHYS_DT / float(hw.tau_motor)) ** cfg.substeps)
    scale = jnp.concatenate([jnp.full(1, SCALE_CART), jnp.full(n, SCALE_ANGLE)])
    sigma = np.concatenate([np.full(getattr(p_nom, name).size,
                                    PRIOR_FRICTION if name in _FRICTION else PRIOR_GEOMETRY * max(frac, 1e-3))
                            for name in FIELDS])
    D = n_multipliers(p_nom)
    rest = np.concatenate([[np.pi], np.zeros(n - 1)])            # joint readings when hanging at rest

    def mismatch(theta, z0s, us, ys):
        p = with_multipliers(p_nom, theta)

        def window(z0, uw):
            def step(z, u):
                z = tick_free(cfg, p, hw, z, u)
                return z, C @ z
            _, yp = jax.lax.scan(step, z0, uw)
            return yp[stride - 1::stride]

        return (jax.vmap(window)(z0s, us) - ys) / scale            # (windows, points, n+1)

    def residual(theta, z0s, us, ys, keep):
        r = mismatch(theta, z0s, us, ys) * keep[:, None, None]
        return jnp.concatenate([r.ravel(), theta / sigma])

    res = jax.jit(residual)
    jac = jax.jit(jax.jacfwd(residual))
    per_window = jax.jit(lambda theta, z0s, us, ys: (mismatch(theta, z0s, us, ys) ** 2).mean(axis=(1, 2)))

    def prepare(rec: Record):
        offsets = rec.y[0, 1:] - rest
        yc = rec.y - np.concatenate([[0.0], offsets])              # readings with the offsets removed
        u = rec.u
        if lowpass_hz is not None:
            ba = butter(2, lowpass_hz * 2 * dt)
            yc, u = filtfilt(*ba, yc, axis=0), filtfilt(*ba, u)
        q = np.concatenate([yc[:, :1], np.cumsum(yc[:, 1:], axis=1)], axis=1)       # cart, absolute link angles
        qd = savgol_filter(q, SAVGOL[0], SAVGOL[1], deriv=1, delta=dt, axis=0)
        ue = np.concatenate([np.zeros(delay), u])[:K]          # the command reaching the motor at each tick
        f = np.zeros(K + 1)
        for k in range(K):
            f[k + 1] = ue[k] + (f[k] - ue[k]) * beta
        z0s = np.concatenate([q[starts], qd[starts], f[starts, None]], axis=1)
        us = np.stack([ue[s:s + W] for s in starts])
        ys = np.stack([yc[s + stride:s + W + 1:stride] for s in starts])
        return offsets, jnp.asarray(z0s), jnp.asarray(us), jnp.asarray(ys)

    def solve(theta, data, keep):
        lam = 1e-2
        r = np.asarray(res(theta, *data, keep))
        cost = float(r @ r)
        for _ in range(STEPS):
            J = np.asarray(jac(theta, *data, keep))
            g, H = J.T @ r, J.T @ J
            for _ in range(8):
                step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -g)
                r_new = np.asarray(res(jnp.asarray(theta + step), *data, keep))
                cost_new = float(r_new @ r_new)
                if np.isfinite(cost_new) and cost_new < cost:
                    theta, r, lam = theta + step, r_new, lam / 3
                    improved = cost - cost_new
                    cost = cost_new
                    break
                lam *= 5
            else:
                break
            if improved < 1e-6 * cost:
                break
        return theta

    def identify(rec: Record) -> Fit:
        offsets, *data = prepare(rec)
        keep = jnp.ones(len(starts))
        theta0 = np.zeros(D)
        before = np.asarray(per_window(jnp.asarray(theta0), *data))
        theta = solve(theta0, data, keep)
        each = np.asarray(per_window(jnp.asarray(theta), *data))
        good = each <= OUTLIER * np.median(each)
        theta = solve(theta, data, jnp.asarray(good, jnp.float64))
        each = np.asarray(per_window(jnp.asarray(theta), *data))
        return Fit(p=with_multipliers(p_nom, jnp.asarray(theta)), theta=theta, offsets=offsets,
                   cost0=float(before[good].mean()), cost=float(each[good].mean()), windows=int(good.sum()),
                   dropped=int((~good).sum()))

    return identify
