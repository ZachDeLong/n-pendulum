"""Rollout API: run a policy against the realistic plant, one environment or thousands."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from npend.dynamics import equilibrium
from npend.params import SimConfig
from npend.realism import PlantState, observe, plant_init, plant_step


class Trajectory(NamedTuple):
    x: Array          # (T+1, 2n+2) true state, including the start
    y: Array          # (T+1, n+1) encoder readings, including the start
    cmd: Array        # (T,)
    f_applied: Array  # (T,)
    failed: Array     # (T,) bool


# policy(pstate, y, tick) -> (pstate, cmd).  y is the reading at the start of the tick.
ZERO_POLICY = lambda ps, y, t: (ps, 0.0)  # noqa: E731


def reset(cfg: SimConfig, key: Array, config: tuple[int, ...], cart_x: float = 0.0) -> PlantState:
    """State at rest at the equilibrium `config`, with the cart at `cart_x`."""
    q = equilibrium(config).at[0].set(cart_x)
    x0 = jnp.concatenate([q, jnp.zeros(cfg.n + 1)])
    return plant_init(cfg, x0, key)


def rollout(cfg: SimConfig, p, hw, s0: PlantState, policy, pstate0, n_ticks: int) -> Trajectory:
    def tick(carry, t):
        s, ps, y = carry
        ps, cmd = policy(ps, y, t)
        cmd = jnp.asarray(cmd, dtype=jnp.float64)
        s, y = plant_step(cfg, p, hw, s, cmd)
        return (s, ps, y), (s.x, y, cmd, s.f_applied, s.failed)

    carry0 = (s0, pstate0, observe(hw, s0.x))
    _, (xs, ys, cmds, fs, failed) = jax.lax.scan(
        tick, carry0, jnp.arange(n_ticks, dtype=jnp.int32))
    x = jnp.concatenate([s0.x[None], xs])
    y = jnp.concatenate([carry0[2][None], ys])
    return Trajectory(x=x, y=y, cmd=cmds, f_applied=fs, failed=failed)


def batch_rollout(cfg: SimConfig, p_b, hw_b, s0_b, policy, pstate0, n_ticks: int) -> Trajectory:
    """Leading batch axis on p_b, hw_b, s0_b and on the result; policy and pstate0 are shared."""
    return jax.vmap(lambda p, hw, s0: rollout(cfg, p, hw, s0, policy, pstate0, n_ticks))(
        p_b, hw_b, s0_b)
