"""Throughput benchmark: 4096 three-link `mid` environments, 1000 control ticks, zero policy."""

import sys
import time

import jax

import npend  # noqa: F401  (enables float64)
from npend.env import ZERO_POLICY, batch_rollout, reset
from npend.params import nominal, sample

ENVS, TICKS = 4096, 1000


def main():
    cfg, p, hw = nominal(3, "mid")
    keys = jax.random.split(jax.random.key(0), ENVS)
    p_b, hw_b = jax.vmap(lambda k: sample(k, p, hw, 0.05))(keys)
    s0_b = jax.vmap(lambda k: reset(cfg, k, (1, 1, 1)))(keys)

    @jax.jit
    def run(p_b, hw_b, s0_b):
        tr = batch_rollout(cfg, p_b, hw_b, s0_b, ZERO_POLICY, None, TICKS)
        return tr.x[:, -1], tr.failed

    t0 = time.perf_counter()
    jax.block_until_ready(run(p_b, hw_b, s0_b))
    print(f"first call (compile + run): {time.perf_counter() - t0:.1f} s", file=sys.stderr)

    t0 = time.perf_counter()
    jax.block_until_ready(run(p_b, hw_b, s0_b))
    dt = time.perf_counter() - t0
    print(f"device={jax.devices()[0]} envs={ENVS} control_steps_per_s={ENVS * TICKS / dt:.0f}")


if __name__ == "__main__":
    main()
