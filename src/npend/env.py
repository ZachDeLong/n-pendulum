"""Rollout API: run a policy against the realistic plant, one environment or thousands."""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from npend.dynamics import equilibrium
from npend.params import SimConfig
from npend.realism import PlantState, observe, plant_init, plant_step

PolicyState = Any  # any pytree the policy chooses, or None


class Trajectory(NamedTuple):
    """One rollout of T control ticks.

    `x[t]` and `y[t]` are the state and the encoder reading at the start of tick t, so
    `y[t] == observe(hw, x[t])` and the policy saw `y[t]` when it produced `cmd[t]`.
    `cmd[t]` is the raw policy output, before NaN replacement and clipping.
    `f_applied[t]` and `failed[t]` are end-of-tick values, aligned with `x[t + 1]`.

    After the first failure the plant freezes: later states are a placeholder (the last
    good state, velocities included), not physics.  A frozen state can sit inside a
    success band, so any success metric must also require `failed` to be false
    throughout the trial.
    """

    x: Array          # (T+1, 2n+2) true state, including the start
    y: Array          # (T+1, n+1) encoder readings, including the start
    cmd: Array        # (T,)
    f_applied: Array  # (T,)
    failed: Array     # (T,) bool


# policy(pstate, y, tick) -> (pstate, cmd).  y is the reading at the start of the tick;
# tick counts from 0 in each rollout call; cmd is a scalar or a one-element array.
ZERO_POLICY = lambda ps, y, t: (ps, 0.0)  # noqa: E731


def reset(cfg: SimConfig, key: Array, config: tuple[int, ...], cart_x: float = 0.0,
          angle_offset: float = 0.0) -> PlantState:
    """State at rest at the equilibrium `config`, with the cart at `cart_x` and
    `angle_offset` added to every link angle."""
    if len(config) != cfg.n:
        raise ValueError(f"config {config!r} has {len(config)} links; cfg.n = {cfg.n}")
    q = equilibrium(config).at[0].set(cart_x).at[1:].add(angle_offset)
    x0 = jnp.concatenate([q, jnp.zeros(cfg.n + 1)])
    return plant_init(cfg, x0, key)


def rollout(cfg: SimConfig, p, hw, s0: PlantState, policy, pstate0: PolicyState,
            n_ticks: int) -> tuple[Trajectory, PlantState, PolicyState]:
    """Run `n_ticks` control ticks.  Returns the trajectory, the final plant state and the
    final policy state; passing the last two back in continues the run seamlessly."""
    def tick(carry, t):
        s, ps, y = carry
        ps, cmd = policy(ps, y, t)
        cmd = jnp.asarray(cmd, dtype=jnp.float64).reshape(())
        s, y = plant_step(cfg, p, hw, s, cmd)
        return (s, ps, y), (s.x, y, cmd, s.f_applied, s.failed)

    carry0 = (s0, pstate0, observe(hw, s0.x))
    (s_end, ps_end, _), (xs, ys, cmds, fs, failed) = jax.lax.scan(
        tick, carry0, jnp.arange(n_ticks, dtype=jnp.int32))
    x = jnp.concatenate([s0.x[None], xs])
    y = jnp.concatenate([carry0[2][None], ys])
    return Trajectory(x=x, y=y, cmd=cmds, f_applied=fs, failed=failed), s_end, ps_end


def rollout_reduce(cfg: SimConfig, p, hw, s0: PlantState, policy, pstate0: PolicyState,
                   n_ticks: int, acc0, reduce) -> tuple[Any, PlantState, PolicyState]:
    """`rollout` that stores nothing per tick and carries only a running summary `acc`.

    After each tick, `acc = reduce(acc, t, s, ps, cmd)` with the plant state `s` and policy
    state `ps` after tick t and the command `cmd` (float64 scalar) sent to the plant.
    Returns the final `acc`, plant state and policy state."""
    def tick(carry, t):
        s, ps, y, acc = carry
        ps, cmd = policy(ps, y, t)
        cmd = jnp.asarray(cmd, dtype=jnp.float64).reshape(())
        s, y = plant_step(cfg, p, hw, s, cmd)
        return (s, ps, y, reduce(acc, t, s, ps, cmd)), None

    carry0 = (s0, pstate0, observe(hw, s0.x), acc0)
    (s_end, ps_end, _, acc), _ = jax.lax.scan(
        tick, carry0, jnp.arange(n_ticks, dtype=jnp.int32))
    return acc, s_end, ps_end


def batch_rollout(cfg: SimConfig, p_b, hw_b, s0_b, policy, pstate0: PolicyState, n_ticks: int,
                  batched_pstate: bool = False) -> tuple[Trajectory, PlantState, PolicyState]:
    """`rollout` over a leading batch axis on p_b, hw_b and s0_b; every result has one too.

    The policy function is shared.  With `batched_pstate=False` one `pstate0` is shared by
    every environment; with True, `pstate0` has a leading batch axis, one per environment.
    """
    def one(p, hw, s0, ps0):
        return rollout(cfg, p, hw, s0, policy, ps0, n_ticks)

    return jax.vmap(one, in_axes=(0, 0, 0, 0 if batched_pstate else None))(
        p_b, hw_b, s0_b, pstate0)
