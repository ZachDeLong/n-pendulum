import jax
import jax.numpy as jnp
import numpy as np
import pytest

from npend.control.evaluate import run_reference_trials
from npend.env import rollout
from npend.params import variant_root
from npend.planner.library import load
from npend.planner.model import from_nominal
from npend.rl import ppo
from npend.rl.evaluate import make_policy, run_policy_trials
from npend.rl.residual_env import make_residual_env

pytestmark = pytest.mark.usefixtures("on_cpu")

DECIM = 5
SMALL = ppo.Config(n_envs=8, n_steps=4, epochs=2, minibatches=2, hidden=(16,))


@pytest.fixture(scope="module")
def ref():
    return load(1, "mid", variant_root(), model=from_nominal(1, "mid")).reference((0,), (1,))


def test_a_zero_correction_is_the_tracker_alone(ref):
    env = make_residual_env(1, "mid", ref, decim=DECIM)
    zero = lambda params, norm, obs: jnp.zeros(())                                       # noqa: E731
    mine = run_policy_trials(env, DECIM, ref, "mid", None, None, trials=8, seed=3, act=zero)
    theirs = run_reference_trials(1, "mid", ref, trials=8, seed=3, tracker="adaptive")
    assert all(np.array_equal(a, b) for a, b in zip(mine, theirs))


def test_the_trial_policy_acts_as_the_environment_does(ref):
    env = make_residual_env(1, "mid", ref, realism="nominal", decim=DECIM)
    params = ppo.init_params(jax.random.key(1), env.obs_dim, SMALL)
    W, b = params.actor[-1]
    params = params._replace(actor=params.actor[:-1] + ((W * 30.0, b),))
    norm = ppo.init_norm(env.obs_dim)
    s, obs = env.reset(jax.random.key(0))
    assert obs.shape == (env.obs_dim,) and obs.dtype == jnp.float32 and int(s.k) == 0
    plant0, acts = s.plant, []
    for _ in range(6):
        a = jnp.clip(ppo.act_mean(params, norm, obs), -1.0, 1.0)
        acts.append(float(a))
        s, st = env.step(s, a)
        obs = st.obs
        assert not bool(st.terminated) and not bool(st.truncated) and np.isfinite(obs).all()
    assert max(abs(a) for a in acts) > 1e-3 and int(s.k) == 6 * DECIM
    cfg, p, hw = env.conditions
    policy, ps0 = make_policy(env, DECIM, params, norm)
    _, s_end, _ = rollout(cfg, p, hw, plant0, policy, ps0, 6 * DECIM)
    assert np.allclose(s_end.x, s.plant.x, rtol=0, atol=1e-9)


def test_the_episode_ends_with_the_extended_reference(ref):
    env = make_residual_env(1, "mid", ref, realism="nominal", decim=DECIM, hold_s=0.0)
    step = jax.jit(env.step)
    s, _ = env.reset(jax.random.key(0))
    steps = len(ref.f) // DECIM
    for i in range(steps):
        s, st = step(s, 0.0)
        assert not bool(st.terminated) and bool(st.truncated) == (i == steps - 1)
        assert float(st.reward) > 0.9                                       # the tracker follows the reference


def test_make_residual_env_checks_its_arguments(ref):
    with pytest.raises(ValueError, match="control_dt"):
        make_residual_env(1, "lab", ref)
    with pytest.raises(ValueError, match="decim"):
        make_residual_env(1, "mid", ref, decim=0)


def test_a_privileged_environment_shows_the_draw_and_scores_with_it(ref):
    plain = make_residual_env(1, "mid", ref, decim=DECIM)
    env = make_residual_env(1, "mid", ref, decim=DECIM, privileged=True)
    assert env.privileged and not plain.privileged and env.obs_dim == plain.obs_dim + 10
    s, obs = env.reset(jax.random.key(0))
    s2, obs2 = env.reset(jax.random.key(1))
    assert np.array_equal(obs[:plain.obs_dim], plain.reset(jax.random.key(0))[1])
    assert np.isfinite(obs).all() and not np.allclose(obs[plain.obs_dim:], obs2[plain.obs_dim:])   # another rig
    assert np.abs(obs[plain.obs_dim:plain.obs_dim + 5]).max() <= 1.0 + 1e-6                        # within the spread
    quiet = make_residual_env(1, "mid", ref, realism="nominal", decim=DECIM, privileged=True)
    assert not np.any(quiet.reset(jax.random.key(0))[1][plain.obs_dim:])                           # nominal: no draw
    seen = []
    def act(params, norm, obs):                                                                    # noqa: E306
        seen.append(obs.shape)
        return jnp.zeros(())
    mine = run_policy_trials(env, DECIM, ref, "mid", None, None, trials=4, seed=3, act=act)
    theirs = run_reference_trials(1, "mid", ref, trials=4, seed=3, tracker="adaptive")
    assert seen[0] == (env.obs_dim,) and all(np.array_equal(a, b) for a, b in zip(mine, theirs))
