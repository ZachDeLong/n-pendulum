"""Reference-tracking environment for reinforcement learning: one transition, randomized hardware.

A policy step is `decim` control ticks.  The action is one number in [-1, 1]; for the whole step
the command is the reference force plus `act_scale * f_max * action`, clipped by the plant.  The
reference is extended past its end by the target state with zero force, so tracking and holding
are one task.

An episode starts either at rest at the start of the reference (probability `p_start`) or at a
random tick along the extended reference, at the reference state plus noise, with the delay line
and the motor force filled from the reference force.  Each episode draws its own hardware
(`evaluate.trial_params`: the `sample` draw of `full`).  It terminates when the plant fails, a link
is more than `term_angle` from the reference or the cart more than `term_cart`; it is truncated
at the end of the extended reference or after `max_steps`.

The observation holds only what a rig has: encoder readings (as errors against the reference in
encoder coordinates, the last three policy steps, and their one-step difference), the last two
actions, and the reference (its state and force now, its state `PREVIEW` ticks ahead, the phase).
The reward uses the true state.  Everything is pure and works under `jit` and `vmap`.
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from npend.control.evaluate import _conditions, trial_params
from npend.params import D_MAX, uncertainty
from npend.planner.library import Reference
from npend.realism import PlantState, observe, plant_init, plant_step

HIST = 3                        # policy steps of reading errors in the observation
PREVIEW = (100, 400)            # control ticks ahead at which the reference is shown
E_CART, E_ANGLE = 0.1, 0.05     # m, rad: observation scales of the reading errors
D_CART, D_ANGLE = 0.5, 1.0      # m/s, rad/s: observation scales of their one-step difference
RATE_SCALE = 10.0               # m/s, rad/s: observation scale of the reference rates
# reward: w_angle * exp(-sum((angle error / R_ANGLE)^2)) + w_cart * exp(-(cart error / R_CART)^2)
#         + w_rate * exp(-sum((link rate error / R_RATE)^2)) - W_ACT * action^2
R_ANGLE, R_CART, R_RATE = 0.1, 0.2, 2.0
W_ANGLE, W_CART, W_RATE, W_ACT = 0.6, 0.2, 0.2, 0.01
NOISE = (0.05, 0.02, 0.02, 0.1)   # start noise (std): cart m, angles rad, cart m/s, link rates rad/s


class EnvState(NamedTuple):
    plant: PlantState
    p: tuple            # PhysParams of this episode
    hw: tuple           # HardwareParams of this episode
    k: Array            # () int32: control tick along the extended reference
    t: Array            # () int32: policy steps taken in this episode
    hist: Array         # (HIST, n+1) reading errors, newest first, unscaled
    acts: Array         # (2,) the last two actions, newest first


class Step(NamedTuple):
    obs: Array          # (obs_dim,) float32
    reward: Array       # () float32
    terminated: Array   # () bool: failure; no value beyond this step
    truncated: Array    # () bool: the episode was cut; the next state still has value


class TrackEnv(NamedTuple):
    reset: callable     # (key) -> (EnvState, obs)
    step: callable      # (EnvState, action) -> (EnvState, Step)
    obs_dim: int
    step_s: float       # s of plant time per policy step
    n_ticks: int        # control ticks of the reference
    command: callable   # (k, action) -> force command at tick k
    observation: callable   # (k, hist, acts) -> obs
    reading_error: callable  # (y, k) -> reading error at tick k
    conditions: tuple   # (cfg, p, hw) nominal
    trial_policy: callable = None   # (act(obs) -> action, draw) -> (policy, pstate0); None: `rl.evaluate` builds it
    privileged: bool = False        # the observation includes the episode's drawn hardware (a diagnostic, not for a rig)


def make_env(n: int, grade: str, ref: Reference, joint_friction: float = 1.0, last_tip_mass: float = 0.0,
             realism: str = "full", decim: int = 10, act_scale: float = 1.0, hold_s: float = 12.0,
             max_s: float = 8.0, p_start: float = 0.2, term_angle: float = 0.6, term_cart: float = 0.5) -> TrackEnv:
    cfg, p, hw = _conditions(n, grade, joint_friction, realism, last_tip_mass)
    if not math.isclose(ref.control_dt, cfg.control_dt):
        raise ValueError(f"reference control_dt {ref.control_dt} != plant control_dt {cfg.control_dt}")
    if decim < 1:
        raise ValueError(f"decim must be at least 1, got {decim}")
    frac = uncertainty(grade)
    K = len(ref.f)
    end = K + round(hold_s / cfg.control_dt)                 # last tick of the extended reference
    max_steps = round(max_s / (decim * cfg.control_dt))
    ref_x = jnp.asarray(ref.x, jnp.float64)                  # (K+1, 2n+2)
    ref_f = jnp.concatenate([jnp.asarray(ref.f, jnp.float64), jnp.zeros(1)])     # zero from tick K on
    q = ref_x[:, :n + 1]
    ref_y = jnp.concatenate([q[:, :2], q[:, 2:] - q[:, 1:-1]], axis=1)           # encoder coordinates
    e_scale = jnp.concatenate([jnp.full(1, E_CART), jnp.full(n, E_ANGLE)])
    d_scale = jnp.concatenate([jnp.full(1, D_CART), jnp.full(n, D_ANGLE)]) * (decim * cfg.control_dt)

    def x_at(k):
        return ref_x[jnp.minimum(k, K)]

    def f_at(k):
        return ref_f[jnp.clip(k, 0, K)]

    def reading_error(y, k):
        return y - ref_y[jnp.minimum(k, K)]

    def _ref_features(k):
        x = x_at(k)
        return jnp.concatenate([jnp.sin(x[1:n + 1]), jnp.cos(x[1:n + 1]), x[n + 1:] / RATE_SCALE])

    def observation(k, hist, acts):      # scaled by the nominal hardware: a trial's draw is not the policy's to see
        parts = [(hist / e_scale).ravel(), (hist[0] - hist[1]) / d_scale, acts,
                 _ref_features(k), x_at(k)[:1] / hw.track_half,
                 jnp.stack([f_at(k), f_at(k + decim)]) / hw.f_max]
        parts += [_ref_features(k + ahead) for ahead in PREVIEW]
        parts.append(jnp.stack([jnp.minimum(k / K, 1.0), jnp.where(k >= K, 1.0, 0.0)]))
        return jnp.concatenate(parts).astype(jnp.float32)

    obs_dim = HIST * (n + 1) + (n + 1) + 2 + (3 * n + 1) + 1 + 2 + len(PREVIEW) * (3 * n + 1) + 2

    def command(k, action):
        return f_at(k) + act_scale * hw.f_max * jnp.clip(action, -1.0, 1.0)

    def reset(key):
        k_hw, k_plant, k_where, k_tick, k_noise = jax.random.split(key, 5)
        p_i, hw_i = trial_params(realism, k_hw, p, hw, frac)
        at_start = jax.random.uniform(k_where) < p_start
        k0 = jnp.where(at_start, 0, jax.random.randint(k_tick, (), 0, end - decim)).astype(jnp.int32)
        std = jnp.concatenate([jnp.full(1, NOISE[0]), jnp.full(n, NOISE[1]), jnp.full(1, NOISE[2]), jnp.full(n, NOISE[3])])
        x0 = x_at(k0) + jnp.where(at_start, 0.0, 1.0) * std * jax.random.normal(k_noise, (2 * n + 2,), jnp.float64)
        plant = plant_init(cfg, x0, k_plant)
        # the delay line as the reference would have left it: entry j is the command j+1 physics steps ago
        past = (k0 * cfg.substeps - 1 - jnp.arange(D_MAX)) // cfg.substeps
        plant = plant._replace(cmd_buf=jnp.where(past >= 0, ref_f[jnp.clip(past, 0, K)], 0.0),
                               f_applied=jnp.where(k0 > 0, f_at(k0 - 1), 0.0))
        e0 = reading_error(observe(hw_i, plant.x), k0)
        hist = jnp.tile(e0, (HIST, 1))
        acts = jnp.zeros(2)
        s = EnvState(plant, p_i, hw_i, k0, jnp.zeros((), jnp.int32), hist, acts)
        return s, observation(k0, hist, acts)

    def step(s: EnvState, action):
        action = jnp.clip(jnp.asarray(action, jnp.float64).reshape(()), -1.0, 1.0)

        def tick(plant, j):
            plant, y = plant_step(cfg, s.p, s.hw, plant, command(s.k + j, action))
            return plant, y

        plant, ys = jax.lax.scan(tick, s.plant, jnp.arange(decim, dtype=jnp.int32))
        k = s.k + decim
        hist = jnp.concatenate([reading_error(ys[-1], k)[None], s.hist[:-1]])
        acts = jnp.stack([action, s.acts[0]])
        err = plant.x - x_at(k)
        angle, cart, rate = err[1:n + 1], err[0], err[n + 2:]
        reward = (W_ANGLE * jnp.exp(-jnp.sum((angle / R_ANGLE) ** 2)) + W_CART * jnp.exp(-(cart / R_CART) ** 2)
                  + W_RATE * jnp.exp(-jnp.sum((rate / R_RATE) ** 2)) - W_ACT * action ** 2)
        terminated = plant.failed | (jnp.abs(angle).max() > term_angle) | (jnp.abs(cart) > term_cart)
        t = s.t + 1
        truncated = ~terminated & ((k + decim > end) | (t >= max_steps))
        s2 = EnvState(plant, s.p, s.hw, k, t, hist, acts)
        return s2, Step(observation(k, hist, acts), jnp.where(terminated, 0.0, reward).astype(jnp.float32),
                        terminated, truncated)

    return TrackEnv(reset=reset, step=step, obs_dim=obs_dim, step_s=decim * cfg.control_dt, n_ticks=K,
                    command=command, observation=observation, reading_error=reading_error, conditions=(cfg, p, hw))
