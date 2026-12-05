"""Realism layer between a controller and the dynamics: motor limits and encoders."""

import jax.numpy as jnp
from jax import Array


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
