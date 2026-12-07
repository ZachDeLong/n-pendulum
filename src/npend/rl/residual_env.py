"""Tracking environment in which the policy corrects the damping-estimating tracker, not the bare reference.

Each control tick the tracker of `npend.control.adaptive` computes its command from the encoder
reading; the command sent to the plant is that plus `act_scale * f_max * action`, clipped, with the
action held for `decim` ticks.  The tracker is told the command actually sent (it replaces its own
in the tracker's queue of commands in flight), so its filter stays consistent.

Every episode starts at rest at the start of the reference, as a trial does, and runs to the end
of the reference extended by `hold_s` unless it terminates (as `track_env`: plant failure, a link
more than `term_angle` or the cart more than `term_cart` from the reference).  Hardware is drawn
per episode.  The observation adds to `track_env`'s reference features what the tracker knows: the
reading error now, the tracker's estimate of the state error and its damping estimates.  The reward
is `track_env`'s.

With `privileged=True` the observation also holds the episode's drawn hardware (every drawn
parameter relative to its nominal value).  No rig has that: it is a diagnostic that measures what
knowing the hardware would be worth, like the trackers' "known" variant.

The returned `TrackEnv` carries `trial_policy`, which builds the per-tick policy for the trackers'
trials, so `npend.rl.evaluate` scores it like any other policy.  With a zero action it is the
tracker alone.
"""

import math

import jax
import jax.numpy as jnp
from typing import NamedTuple

from jax import Array

from npend.control import adaptive
from npend.control.evaluate import _conditions, tracker_design, trial_params
from npend.params import ENC_OFFSET_MAX, uncertainty
from npend.planner.library import Reference
from npend.realism import PlantState, observe, plant_init, plant_step
from npend.rl.track_env import (D_ANGLE, D_CART, E_ANGLE, E_CART, PREVIEW, R_ANGLE, R_CART, R_RATE, RATE_SCALE,
                                W_ACT, W_ANGLE, W_CART, W_RATE, Step, TrackEnv)


class ResidualState(NamedTuple):
    plant: PlantState
    p: tuple            # PhysParams of this episode
    hw: tuple           # HardwareParams of this episode
    k: Array            # () int32: control tick
    t: Array            # () int32: policy steps taken in this episode
    tracker: tuple      # the tracker's state
    y: Array            # (n+1,) the reading at the start of tick k
    acts: Array         # (2,) the last two actions, newest first


def make_residual_env(n: int, grade: str, ref: Reference, joint_friction: float = 1.0, last_tip_mass: float = 0.0,
                      realism: str = "full", decim: int = 10, act_scale: float = 0.3, hold_s: float = 12.0,
                      term_angle: float = 0.6, term_cart: float = 0.5, privileged: bool = False) -> TrackEnv:
    cfg, p, hw = _conditions(n, grade, joint_friction, realism, last_tip_mass)
    if not math.isclose(ref.control_dt, cfg.control_dt):
        raise ValueError(f"reference control_dt {ref.control_dt} != plant control_dt {cfg.control_dt}")
    if decim < 1:
        raise ValueError(f"decim must be at least 1, got {decim}")
    d = tracker_design("adaptive", n, grade, ref, hw, p)
    if d.delay < 1:
        raise ValueError("the residual environment needs a command delay of at least one tick")
    tracker = adaptive.make_policy(n, grade, d, hw=hw, p=p)
    frac = uncertainty(grade)
    K = len(ref.f)
    end = K + round(hold_s / cfg.control_dt)
    ref_x = jnp.asarray(ref.x, jnp.float64)
    ref_f = jnp.concatenate([jnp.asarray(ref.f, jnp.float64), jnp.zeros(1)])
    q = ref_x[:, :n + 1]
    ref_y = jnp.concatenate([q[:, :2], q[:, 2:] - q[:, 1:-1]], axis=1)
    e_scale = jnp.concatenate([jnp.full(1, E_CART), jnp.full(n, E_ANGLE)])
    z_scale = jnp.concatenate([e_scale, jnp.full(1, D_CART), jnp.full(n, D_ANGLE)])
    nq = len(d.joints)

    def x_at(k):
        return ref_x[jnp.minimum(k, K)]

    def f_at(k):
        return ref_f[jnp.clip(k, 0, K)]

    def _ref_features(k):
        x = x_at(k)
        return jnp.concatenate([jnp.sin(x[1:n + 1]), jnp.cos(x[1:n + 1]), x[n + 1:] / RATE_SCALE])

    def drawn(p_i, hw_i):
        """The episode's hardware relative to nominal: logs of the friction ratios, the other ratios in
        units of the grade's spread, the encoder offsets in units of their range."""
        ratio = [p_i.m / p.m, p_i.l / p.l, p_i.c / p.c, p_i.J / p.J, (p_i.m_cart / p.m_cart)[None]]
        logs = [p_i.b_joint / p.b_joint, p_i.mu_joint / p.mu_joint, (p_i.b_cart / p.b_cart)[None],
                (p_i.mu_cart / p.mu_cart)[None]]
        return jnp.concatenate([(r - 1.0) / max(frac, 1e-9) for r in ratio] + [jnp.log(r) for r in logs]
                               + [hw_i.enc_offset / ENC_OFFSET_MAX])

    def observation(k, ts, y, acts, draw=None):
        i = jnp.minimum(k, K)
        parts = [(y - ref_y[i]) / e_scale, (ts.z[:2 * n + 2] - d.z_ref[i, :2 * n + 2]) / z_scale, ts.theta, acts,
                 _ref_features(k), x_at(k)[:1] / hw.track_half, jnp.stack([f_at(k), f_at(k + decim)]) / hw.f_max]
        parts += [_ref_features(k + ahead) for ahead in PREVIEW]
        parts.append(jnp.stack([jnp.minimum(k / K, 1.0), jnp.where(k >= K, 1.0, 0.0)]))
        if privileged:
            parts.append(drawn(*draw))
        return jnp.concatenate(parts).astype(jnp.float32)

    obs_dim = ((n + 1) + (2 * n + 2) + nq + 2 + (3 * n + 1) + 1 + 2 + len(PREVIEW) * (3 * n + 1) + 2
               + ((7 * n + 3) if privileged else 0))

    def one_tick(ts, y, k, action):
        """The tracker's tick with the correction added: (tracker state, command sent)."""
        ts, base = tracker(ts, y, k)
        cmd = jnp.clip(base + act_scale * hw.f_max * action, -hw.f_max, hw.f_max)
        return ts._replace(queue=ts.queue.at[-1].set(cmd)), cmd

    def reset(key):
        k_hw, k_plant = jax.random.split(key)
        p_i, hw_i = trial_params(realism, k_hw, p, hw, frac)
        plant = plant_init(cfg, ref_x[0], k_plant)
        ts, y, acts = adaptive.init_state(d), observe(hw_i, plant.x), jnp.zeros(2)
        zero = jnp.zeros((), jnp.int32)
        return ResidualState(plant, p_i, hw_i, zero, zero, ts, y, acts), observation(zero, ts, y, acts, (p_i, hw_i))

    def step(s: ResidualState, action):
        action = jnp.clip(jnp.asarray(action, jnp.float64).reshape(()), -1.0, 1.0)

        def tick(carry, j):
            plant, ts, y = carry
            ts, cmd = one_tick(ts, y, s.k + j, action)
            plant, y = plant_step(cfg, s.p, s.hw, plant, cmd)
            return (plant, ts, y), None

        (plant, ts, y), _ = jax.lax.scan(tick, (s.plant, s.tracker, s.y), jnp.arange(decim, dtype=jnp.int32))
        k = s.k + decim
        acts = jnp.stack([action, s.acts[0]])
        err = plant.x - x_at(k)
        angle, cart, rate = err[1:n + 1], err[0], err[n + 2:]
        reward = (W_ANGLE * jnp.exp(-jnp.sum((angle / R_ANGLE) ** 2)) + W_CART * jnp.exp(-(cart / R_CART) ** 2)
                  + W_RATE * jnp.exp(-jnp.sum((rate / R_RATE) ** 2)) - W_ACT * action ** 2)
        terminated = plant.failed | (jnp.abs(angle).max() > term_angle) | (jnp.abs(cart) > term_cart)
        truncated = ~terminated & (k + decim > end)
        s2 = ResidualState(plant, s.p, s.hw, k, s.t + 1, ts, y, acts)
        return s2, Step(observation(k, ts, y, acts, (s.p, s.hw)), jnp.where(terminated, 0.0, reward).astype(jnp.float32),
                        terminated, truncated)

    def trial_policy(act, draw=None):
        """(policy, pstate0) for `env.rollout` from `act(obs) -> action`; `draw` = (p_i, hw_i) of the trial
        when the environment is privileged."""
        def policy(ps, y, t):
            ts, acts, held = ps
            a = jnp.clip(act(observation(t, ts, y, acts, draw)), -1.0, 1.0).astype(jnp.float64)
            decide = t % decim == 0
            held = jnp.where(decide, a, held)
            acts = jnp.where(decide, jnp.stack([a, acts[0]]), acts)
            ts, cmd = one_tick(ts, y, t, held)
            return (ts, acts, held), cmd

        return policy, (adaptive.init_state(d), jnp.zeros(2), jnp.zeros(()))

    return TrackEnv(reset=reset, step=step, obs_dim=obs_dim, step_s=decim * cfg.control_dt, n_ticks=K,
                    command=None, observation=None, reading_error=None, conditions=(cfg, p, hw),
                    trial_policy=trial_policy, privileged=privileged)
