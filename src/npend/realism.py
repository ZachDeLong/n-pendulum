"""Realism layer between a controller and the dynamics: motor limits and encoders."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from npend.dynamics import rk4
from npend.params import D_MAX, G, PHYS_DT, PUSH_STEPS, SimConfig


def force_limits(hw, v) -> tuple[Array, Array]:
    """(lo, hi) available motor force at cart speed v.

    Force that speeds the cart up falls off linearly to zero at v_max;
    braking force is always full.
    """
    hi = hw.f_max * jnp.clip(1 - jnp.maximum(v, 0.0) / hw.v_max, 0.0, 1.0)
    lo = -hw.f_max * jnp.clip(1 - jnp.maximum(-v, 0.0) / hw.v_max, 0.0, 1.0)
    return lo, hi


def observe(hw, x) -> Array:
    """Quantized encoder readings [cart position, relative joint angles], shape (n+1,).

    Reads positions only (first n+1 entries of x); angles are never wrapped.
    """
    n = (x.shape[-1] - 2) // 2
    q = x[: n + 1]
    phi = jnp.concatenate([q[1:2], q[2:] - q[1:-1]]) + hw.enc_offset
    cart = jnp.round(q[0] / hw.cart_res) * hw.cart_res
    joints = jnp.round(phi / hw.enc_res) * hw.enc_res
    return jnp.concatenate([cart[None], joints])


class PlantState(NamedTuple):
    x: Array          # (2n+2,) true state
    f_applied: Array  # () force the motor is applying now
    cmd_buf: Array    # (D_MAX,) commanded force per past physics step, newest first
    push: Array       # (n+1,) generalized push being applied
    push_left: Array  # () int32, physics steps left in the current push
    failed: Array     # () bool, sticky
    key: Array


def plant_init(cfg: SimConfig, x0: Array, key: Array) -> PlantState:
    return PlantState(
        x=jnp.asarray(x0, dtype=jnp.float64),
        f_applied=jnp.zeros((), dtype=jnp.float64),
        cmd_buf=jnp.zeros(D_MAX, dtype=jnp.float64),
        push=jnp.zeros(cfg.n + 1, dtype=jnp.float64),
        push_left=jnp.zeros((), dtype=jnp.int32),
        failed=jnp.zeros((), dtype=bool),
        key=key,
    )


def plant_step(cfg: SimConfig, p, hw, s: PlantState, cmd: Array) -> tuple[PlantState, Array]:
    """Advance the true system by one control tick; returns (state, encoder readings)."""
    n = cfg.n
    cmd = jnp.asarray(cmd, dtype=jnp.float64)
    bad_cmd = ~jnp.isfinite(cmd)
    cmd = jnp.clip(jnp.where(bad_cmd, 0.0, cmd), -hw.f_max, hw.f_max)

    key, k_jit, k_push = jax.random.split(s.key, 3)
    jit = jax.random.randint(k_jit, (), -hw.jitter_steps, hw.jitter_steps + 1)
    d = jnp.clip(hw.delay_steps + jit, 0, D_MAX - 1)

    alpha = 1.0 - jnp.exp(-PHYS_DT / hw.tau_motor)
    ref = jnp.concatenate([hw.f_max[None], p.m * G * p.c])  # reference loads

    def substep(carry, k):
        x, f, buf, push, left = carry
        buf = jnp.concatenate([cmd[None], buf[:-1]])
        lo, hi = force_limits(hw, x[n + 1])
        target = jnp.clip(buf[d], lo, hi)
        f = f + alpha * (target - f)

        k_start, k_idx, k_mag = jax.random.split(k, 3)
        start = (left == 0) & (jax.random.uniform(k_start, ()) < hw.push_rate * PHYS_DT)
        idx = jax.random.randint(k_idx, (), 0, n + 1)
        mag = jax.random.uniform(k_mag, (), jnp.float64, -1.0, 1.0) * hw.push_scale * ref[idx]
        new_push = jnp.zeros(n + 1, dtype=jnp.float64).at[idx].set(mag)
        push = jnp.where(start, new_push, push)
        left = jnp.where(start, PUSH_STEPS, left)

        x = rk4(p, x, f, push, PHYS_DT)

        left = jnp.maximum(left - 1, 0)
        push = jnp.where(left > 0, push, 0.0)
        return (x, f, buf, push, left), None

    keys = jax.random.split(k_push, cfg.substeps)
    (x, f, buf, push, left), _ = jax.lax.scan(
        substep, (s.x, s.f_applied, s.cmd_buf, s.push, s.push_left), keys)

    failed = (s.failed | bad_cmd | ~jnp.isfinite(x).all() | ~jnp.isfinite(f)
              | (jnp.abs(x[0]) > hw.track_half))
    x = jnp.where(failed, s.x, x)
    f = jnp.where(failed, 0.0, f)
    s2 = PlantState(x=x, f_applied=f, cmd_buf=buf, push=push, push_left=left,
                    failed=failed, key=key)
    return s2, observe(hw, x)
