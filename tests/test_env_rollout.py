import jax
import jax.numpy as jnp

import npend  # noqa: F401  (enables float64)
from npend.dynamics import equilibrium
from npend.env import ZERO_POLICY, batch_rollout, reset, rollout
from npend.params import nominal, sample
from npend.realism import plant_init


def test_hangs_still_at_rest():
    cfg, p, hw = nominal(3, "mid"); hw = hw._replace(push_rate=jnp.array(0.0))
    tr = rollout(cfg, p, hw, reset(cfg, jax.random.key(0), (0, 0, 0)), ZERO_POLICY, None, 2000)
    assert jnp.abs(tr.x - tr.x[0]).max() < 1e-9 and not tr.failed.any()
    assert tr.x.shape == (2001, 8) and tr.y.shape == (2001, 4) and tr.cmd.shape == (2000,)


def test_falls_from_upright():
    cfg, p, hw = nominal(3, "mid")
    q0 = equilibrium((1, 1, 1)).at[1].add(1e-3)
    s0 = plant_init(cfg, jnp.concatenate([q0, jnp.zeros(4)]), jax.random.key(0))
    tr = rollout(cfg, p, hw, s0, ZERO_POLICY, None, 3000)
    assert jnp.abs(tr.x[:, 1]).max() > 1.0


def test_policy_sees_only_encoders():
    cfg, p, hw = nominal(3, "mid")
    seen = []

    def policy(ps, y, t):
        assert y.shape == (cfg.n + 1,)
        seen.append(y.shape)
        return ps, jnp.sum(y) * 0

    tr = rollout(cfg, p, hw, reset(cfg, jax.random.key(0), (1, 1, 1)), policy, None, 10)
    assert seen and tr.cmd.shape == (10,) and tr.y.shape == (11, 4)


def test_one_link_runs():
    cfg, p, hw = nominal(1, "hobby")
    tr = rollout(cfg, p, hw, reset(cfg, jax.random.key(0), (1,)), ZERO_POLICY, None, 500)
    assert tr.x.shape == (501, 4) and jnp.isfinite(tr.x).all()


def test_batch_rollout_randomized():
    cfg, p, hw = nominal(3, "mid"); keys = jax.random.split(jax.random.key(0), 256)
    p_b, hw_b = jax.vmap(lambda k: sample(k, p, hw, 0.05))(keys)
    s0_b = jax.vmap(lambda k: reset(cfg, k, (1, 1, 1)))(keys)
    tr = jax.jit(lambda: batch_rollout(cfg, p_b, hw_b, s0_b, ZERO_POLICY, None, 500))()
    assert tr.x.shape == (256, 501, 8) and tr.x[:, -1].std(axis=0).max() > 0
