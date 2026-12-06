import jax
import jax.numpy as jnp
import pytest

import npend  # noqa: F401  (enables float64)
from npend.dynamics import equilibrium
from npend.env import ZERO_POLICY, batch_rollout, reset, rollout, rollout_reduce
from npend.params import nominal, sample, uncertainty
from npend.realism import observe, plant_init


def same_tree(a, b, atol=0.0):
    """Leaf-wise equality of two pytrees (PRNG keys compared by their key data)."""
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb)
    for u, v in zip(la, lb):
        if jax.dtypes.issubdtype(u.dtype, jax.dtypes.prng_key):
            u, v = jax.random.key_data(u), jax.random.key_data(v)
        assert u.shape == v.shape
        if atol == 0.0 or u.dtype == bool or jnp.issubdtype(u.dtype, jnp.integer):
            assert jnp.array_equal(u, v)
        else:
            assert jnp.allclose(u, v, rtol=0.0, atol=atol)


def test_hangs_still_at_rest():
    cfg, p, hw = nominal(3, "mid"); hw = hw._replace(push_rate=jnp.array(0.0))
    tr, _, _ = rollout(cfg, p, hw, reset(cfg, jax.random.key(0), (0, 0, 0)), ZERO_POLICY, None, 2000)
    assert jnp.abs(tr.x - tr.x[0]).max() < 1e-9 and not tr.failed.any()
    assert tr.x.shape == (2001, 8) and tr.y.shape == (2001, 4) and tr.cmd.shape == (2000,)


def test_falls_from_upright():
    cfg, p, hw = nominal(3, "mid")
    q0 = equilibrium((1, 1, 1)).at[1].add(1e-3)  # only the first link is tipped
    s0 = plant_init(cfg, jnp.concatenate([q0, jnp.zeros(4)]), jax.random.key(0))
    tr, _, _ = rollout(cfg, p, hw, s0, ZERO_POLICY, None, 3000)
    assert jnp.abs(tr.x[:, 1]).max() > 1.0


def test_readings_match_states_and_reach_the_policy():
    cfg, p, hw = nominal(3, "mid")

    def policy(ps, y, t):
        assert y.shape == (cfg.n + 1,)
        return ps, 2.0 * y[1]  # command is a function of the reading the policy was given

    tr, _, _ = rollout(cfg, p, hw, reset(cfg, jax.random.key(0), (1, 1, 1), angle_offset=1e-3),
                       policy, None, 300)
    assert tr.cmd.shape == (300,) and tr.y.shape == (301, 4)
    assert jnp.array_equal(tr.y, jax.vmap(lambda x: observe(hw, x))(tr.x))  # y[t] reads x[t]
    assert jnp.array_equal(tr.cmd, 2.0 * tr.y[:-1, 1])                     # tick t saw y[t]
    assert jnp.unique(tr.cmd).size > 2                                     # and y moved


def test_one_link_runs():
    cfg, p, hw = nominal(1, "hobby")
    tr, _, _ = rollout(cfg, p, hw, reset(cfg, jax.random.key(0), (1,)), ZERO_POLICY, None, 500)
    assert tr.x.shape == (501, 4) and jnp.isfinite(tr.x).all()


def test_batch_element_matches_single_rollout():
    cfg, p, hw = nominal(3, "mid")
    k_sample, k_reset = jax.random.split(jax.random.key(0))
    B = 64
    p_b, hw_b = jax.vmap(lambda k: sample(k, p, hw, uncertainty("mid")))(jax.random.split(k_sample, B))
    # tipped, so every environment moves and its physics parameters matter
    s0_b = jax.vmap(lambda k: reset(cfg, k, (1, 1, 1), angle_offset=1e-3))(jax.random.split(k_reset, B))
    out_b = jax.jit(lambda: batch_rollout(cfg, p_b, hw_b, s0_b, ZERO_POLICY, None, 500))()
    tr_b = out_b[0]
    assert tr_b.x.shape == (B, 501, 8) and tr_b.x[:, -1].std(axis=0).max() > 0
    for i in (0, 37):
        pick = lambda t: jax.tree.map(lambda a: a[i], t)  # noqa: E731
        single = jax.jit(lambda: rollout(cfg, pick(p_b), pick(hw_b), pick(s0_b),
                                         ZERO_POLICY, None, 500))()
        same_tree(pick(out_b), single, atol=1e-12)


def counting_policy(ps, y, t):
    """Policy state (gain, count); the command depends on both and on the reading."""
    gain, k = ps
    return (gain, k + 1), gain * jnp.sin(0.05 * k) - 20.0 * y[0]


def test_continuing_from_returned_state_is_seamless():
    cfg, p, hw = nominal(3, "mid")
    hw = hw._replace(push_rate=jnp.array(50.0))
    assert int(hw.jitter_steps) > 0
    s0 = reset(cfg, jax.random.key(1), (0, 0, 0))
    ps0 = (jnp.array(3.0), jnp.array(0.0))
    whole = rollout(cfg, p, hw, s0, counting_policy, ps0, 400)
    tr_a, s_a, ps_a = rollout(cfg, p, hw, s0, counting_policy, ps0, 200)
    tr_b, s_b, ps_b = rollout(cfg, p, hw, s_a, counting_policy, ps_a, 200)
    assert jnp.abs(whole[0].f_applied).max() > 0 and jnp.abs(whole[0].x[:, 1]).max() > 1e-4
    same_tree(whole[1:], (s_b, ps_b))
    assert jnp.array_equal(whole[0].x, jnp.concatenate([tr_a.x, tr_b.x[1:]]))
    assert jnp.array_equal(whole[0].cmd, jnp.concatenate([tr_a.cmd, tr_b.cmd]))


def test_batch_rollout_with_per_environment_policy_state():
    cfg, p, hw = nominal(2, "mid")
    gains = jnp.array([-4.0, 0.0, 6.0])
    ps0_b = (gains, jnp.zeros(3))
    p_b, hw_b = jax.tree.map(lambda a: jnp.stack([a] * 3), (p, hw))
    s0_b = jax.vmap(lambda k: reset(cfg, k, (0, 0)))(jax.random.split(jax.random.key(2), 3))
    out_b = batch_rollout(cfg, p_b, hw_b, s0_b, counting_policy, ps0_b, 300, batched_pstate=True)
    assert out_b[0].x[:, -1, 0].std() > 0  # the gains made the environments differ
    for i in range(3):
        pick = lambda t: jax.tree.map(lambda a: a[i], t)  # noqa: E731
        single = rollout(cfg, p, hw, pick(s0_b), counting_policy, (gains[i], jnp.array(0.0)), 300)
        same_tree(pick(out_b), single, atol=1e-12)


def test_nan_command_marks_failure_from_that_tick():
    cfg, p, hw = nominal(3, "mid")
    policy = lambda ps, y, t: (ps, jnp.where(t == 300, jnp.nan, 0.0))  # noqa: E731
    tr, s, _ = rollout(cfg, p, hw, reset(cfg, jax.random.key(0), (0, 0, 0)), policy, None, 600)
    assert not tr.failed[299] and tr.failed[300] and tr.failed[-1] and s.failed
    assert not tr.failed[:300].any() and tr.failed[300:].all()
    assert jnp.isnan(tr.cmd[300])  # raw policy output
    assert jnp.isfinite(tr.x).all()


def test_one_element_command_is_accepted():
    cfg, p, hw = nominal(1, "mid")
    policy = lambda ps, y, t: (ps, jnp.array([1.0]))  # noqa: E731
    tr, _, _ = rollout(cfg, p, hw, reset(cfg, jax.random.key(0), (0,)), policy, None, 20)
    assert tr.cmd.shape == (20,) and (tr.cmd == 1.0).all()


def test_reset_checks_config_length_and_offsets_every_link():
    cfg, _, _ = nominal(3, "mid")
    with pytest.raises(ValueError):
        reset(cfg, jax.random.key(0), (1, 1))
    s = reset(cfg, jax.random.key(0), (1, 0, 1), cart_x=0.2, angle_offset=0.01)
    want = jnp.array([0.2, 0.01, jnp.pi + 0.01, 0.01, 0, 0, 0, 0])
    assert jnp.allclose(s.x, want, rtol=0, atol=1e-15)


def test_rollout_reduce_matches_rollout():
    cfg, p, hw = nominal(2, "mid"); s0 = reset(cfg, jax.random.key(1), (1, 1), angle_offset=1e-3)
    policy = lambda ps, y, t: (ps + 1, 0.1 * jnp.sin(0.01 * t))
    tr, s_end, ps_end = rollout(cfg, p, hw, s0, policy, 0, 500)
    acc0 = (jnp.zeros(()), jnp.zeros((), bool))
    red = lambda acc, t, s, ps, cmd: (jnp.maximum(acc[0], jnp.abs(s.x[1])), acc[1] | s.failed)
    acc, s2, ps2 = rollout_reduce(cfg, p, hw, s0, policy, 0, 500, acc0, red)
    assert jnp.allclose(acc[0], jnp.abs(tr.x[1:, 1]).max()) and bool(acc[1]) == bool(tr.failed.any())
    assert jnp.array_equal(s2.x, s_end.x) and ps2 == ps_end == 500
