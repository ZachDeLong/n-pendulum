import jax
import jax.numpy as jnp
import numpy as np
import pytest

from npend.env import rollout
from npend.params import variant_root
from npend.planner.library import load
from npend.planner.model import from_nominal
from npend.rl import ppo
from npend.rl.evaluate import make_policy, run_policy_trials
from npend.rl.track_env import make_env

pytestmark = pytest.mark.usefixtures("on_cpu")

DECIM = 5
SMALL = ppo.Config(n_envs=8, n_steps=4, epochs=2, minibatches=2, hidden=(16,))


@pytest.fixture(scope="module")
def ref():
    return load(1, "mid", variant_root(), model=from_nominal(1, "mid")).reference((0,), (1,))


def test_gae_on_a_hand_example():
    r = jnp.array([1.0, 1.0, 1.0])
    v = jnp.array([0.5, 0.4, 0.3])
    v_next = jnp.array([0.4, 9.0, 0.2])                 # step 1 ends its episode: its next value is of the cut state
    for terminated, last in ((1.0, 1.0 - 0.4), (0.0, 1.0 + 0.9 * 9.0 - 0.4)):
        term, done = jnp.array([0.0, terminated, 0.0]), jnp.array([0.0, 1.0, 0.0])
        adv, ret = ppo.gae(r, v, v_next, term, done, gamma=0.9, lam=0.5)
        d0, d2 = 1.0 + 0.9 * 0.4 - 0.5, 1.0 + 0.9 * 0.2 - 0.3
        assert np.allclose(adv, [d0 + 0.45 * last, last, d2])          # nothing flows back across the end
        assert np.allclose(ret, adv + v)


def test_update_norm_matches_the_statistics_of_all_rows():
    rng = np.random.default_rng(0)
    a, b = rng.normal(2.0, 3.0, (500, 4)), rng.normal(-1.0, 0.5, (300, 4))
    norm = ppo.update_norm(ppo.update_norm(ppo.init_norm(4), jnp.asarray(a)), jnp.asarray(b))
    both = np.concatenate([a, b])
    assert np.allclose(norm.mean, both.mean(0), atol=1e-5) and np.allclose(norm.var, both.var(0), rtol=1e-3)
    assert np.abs(ppo.normalize(norm, jnp.asarray(both))).max() <= 10.0


def test_one_iteration_counts_its_steps_and_changes_the_policy(ref):
    env = make_env(1, "mid", ref, decim=DECIM)
    init, iterate = ppo.make_trainer(env, SMALL)
    s0 = init(jax.random.key(0))
    s1, m = iterate(s0)
    assert int(s0.steps) == 0 and int(s1.steps) == 32
    assert all(np.isfinite(float(v)) for v in m.values())
    assert s1.obs.shape == (8, env.obs_dim) and s1.obs.dtype == jnp.float32
    assert not np.allclose(s1.params.actor[0][0], s0.params.actor[0][0])
    assert s1.params.actor[0][0].dtype == jnp.float32
    assert float(s1.norm.count) > 32
    with pytest.raises(ValueError, match="multiple of minibatches"):
        ppo.make_trainer(env, SMALL._replace(minibatches=3))


def test_the_trial_policy_acts_as_the_training_environment_does(ref):
    env = make_env(1, "mid", ref, realism="nominal", decim=DECIM, p_start=1.0)
    params = ppo.init_params(jax.random.key(1), env.obs_dim, SMALL)
    W, b = params.actor[-1]
    params = params._replace(actor=params.actor[:-1] + ((W * 30.0, b),))            # actions large enough to matter
    norm = ppo.init_norm(env.obs_dim)
    s, obs = env.reset(jax.random.key(0))
    s0 = s.plant
    acts = []
    for _ in range(6):
        a = jnp.clip(ppo.act_mean(params, norm, obs), -1.0, 1.0)
        acts.append(float(a))
        s, st = env.step(s, a)
        obs = st.obs
    assert max(abs(a) for a in acts) > 1e-3
    cfg, p, hw = env.conditions
    policy, ps0 = make_policy(env, DECIM, params, norm)
    tr, s_end, _ = rollout(cfg, p, hw, s0, policy, ps0, 6 * DECIM)
    assert np.allclose(s_end.x, s.plant.x, rtol=0, atol=1e-9)


def test_policy_trials_score_like_tracker_trials(ref):
    env = make_env(1, "mid", ref, decim=DECIM)
    params = ppo.init_params(jax.random.key(1), env.obs_dim, SMALL)
    stats = run_policy_trials(env, DECIM, ref, "mid", params, ppo.init_norm(env.obs_dim), trials=4, seed=0)
    assert stats.success.shape == (4,) and not stats.success.any()          # an untrained policy does not hold
    assert np.isclose(stats.ref_s[0], len(ref.f) * ref.control_dt)


def test_a_saved_policy_loads_back(ref, tmp_path):
    env = make_env(1, "mid", ref, decim=DECIM)
    params = ppo.init_params(jax.random.key(1), env.obs_dim, SMALL)
    norm = ppo.update_norm(ppo.init_norm(env.obs_dim), jnp.ones((3, env.obs_dim)))
    path = str(tmp_path / "policy.npz")
    ppo.save_policy(path, params, norm)
    params2, norm2 = ppo.load_policy(path, env.obs_dim, SMALL)
    obs = jnp.linspace(-1.0, 1.0, env.obs_dim)
    assert float(ppo.act_mean(params2, norm2, obs)) == float(ppo.act_mean(params, norm, obs))
    with pytest.raises(ValueError, match="not a policy for"):
        ppo.load_policy(path, env.obs_dim + 1, SMALL)
    with pytest.raises(ValueError, match="arrays"):
        ppo.load_policy(path, env.obs_dim, SMALL._replace(hidden=(16, 16)))


def test_quantile_huber_is_zero_on_a_point_mass_and_weights_by_the_quantile():
    from npend.rl import tqc
    pred = jnp.full((3, 5), 2.0)
    assert float(tqc.quantile_huber(pred, jnp.full((3, 7), 2.0))) == 0.0
    low, high = jnp.zeros((1, 1)), jnp.zeros((1, 1))                 # one quantile, tau = 0.5: symmetric
    assert np.isclose(tqc.quantile_huber(low, jnp.array([[0.5]])), tqc.quantile_huber(high, jnp.array([[-0.5]])))
    two = jnp.zeros((1, 2))                                          # tau = 0.25, 0.75
    over, under = tqc.quantile_huber(two, jnp.array([[1.0]])), tqc.quantile_huber(two, jnp.array([[-1.0]]))
    assert np.isclose(over, under) and np.isclose(over, 0.5 * (0.25 + 0.75) * 0.5)


def test_tqc_collects_then_learns_and_its_policy_scores(ref, tmp_path):
    from npend.rl import tqc
    env = make_env(1, "mid", ref, decim=DECIM)
    cfg = tqc.Config(n_envs=4, updates=2, batch=8, buffer=64, warmup=16, hidden=(16,), n_quantiles=5, drop=1)
    init, iterate = tqc.make_trainer(env, cfg, chunk=3)
    s0 = init(jax.random.key(0))
    s1, m1 = iterate(s0)                                             # 12 transitions: below the warm-up
    assert int(s1.steps) == 12 and int(s1.buffer.filled) == 12 and float(m1["critic_loss"]) == 0.0
    assert np.array_equal(s1.params.actor[0][0], s0.params.actor[0][0])
    s2, m2 = iterate(s1)                                             # 24: learning
    assert int(s2.buffer.filled) == 24 and all(np.isfinite(float(v)) for v in m2.values())
    assert not np.array_equal(s2.params.actor[0][0], s1.params.actor[0][0])
    assert not np.array_equal(s2.target[0][0][0], s2.params.critics[0][0][0])       # the target lags
    for _ in range(20):
        s2, _ = iterate(s2)
    assert int(s2.buffer.filled) == 64 and int(s2.buffer.ptr) == (22 * 12) % 64      # the buffer wraps
    path = str(tmp_path / "policy.npz")
    tqc.save_policy(path, s2.params, s2.norm, cfg)
    policy, norm = tqc.load_policy(path, env.obs_dim, cfg)
    obs = jnp.linspace(-1.0, 1.0, env.obs_dim)
    a = float(tqc.act_mean(policy, norm, obs))
    assert -1.0 <= a <= 1.0 and a == float(tqc.act_mean((s2.params.actor, cfg.init_log_std), s2.norm, obs))
    stats = run_policy_trials(env, DECIM, ref, "mid", policy, norm, trials=2, seed=0, act=tqc.act_mean)
    assert stats.success.shape == (2,)
    with pytest.raises(ValueError, match="warmup"):
        tqc.make_trainer(env, cfg._replace(warmup=4))
