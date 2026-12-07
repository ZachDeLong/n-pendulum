import jax
import jax.numpy as jnp
import numpy as np
import pytest

from npend.params import variant_root
from npend.planner.library import load
from npend.planner.model import from_nominal
from npend.rl.track_env import make_env

pytestmark = pytest.mark.usefixtures("on_cpu")

DECIM = 5


@pytest.fixture(scope="module")
def ref():
    return load(1, "mid", variant_root(), model=from_nominal(1, "mid")).reference((0,), (1,))


def test_reset_at_the_start_is_the_library_start(ref):
    env = make_env(1, "mid", ref, realism="nominal", decim=DECIM, p_start=1.0)
    s, obs = jax.jit(env.reset)(jax.random.key(0))
    assert int(s.k) == 0 and int(s.t) == 0
    assert np.allclose(s.plant.x, ref.x[0]) and not np.any(s.plant.cmd_buf) and float(s.plant.f_applied) == 0.0
    assert obs.shape == (env.obs_dim,) and obs.dtype == jnp.float32 and np.isfinite(obs).all()
    assert env.n_ticks == len(ref.f) and np.isclose(env.step_s, DECIM * ref.control_dt)


def test_reset_along_the_reference_fills_the_delay_line(ref):
    env = make_env(1, "mid", ref, realism="nominal", decim=DECIM, p_start=0.0, hold_s=0.0)
    cfg = env.conditions[0]
    for seed in range(4):
        s, obs = env.reset(jax.random.key(seed))
        k = int(s.k)
        assert 0 <= k < len(ref.f) and np.isfinite(obs).all()
        assert np.abs(np.asarray(s.plant.x) - ref.x[k]).max() < 1.0                 # the reference state plus noise
        buf = np.asarray(s.plant.cmd_buf)
        for j in (0, 1, cfg.substeps - 1, cfg.substeps, 3 * cfg.substeps):          # the command j+1 physics steps ago
            tick = (k * cfg.substeps - 1 - j) // cfg.substeps
            assert buf[j] == (ref.f[tick] if tick >= 0 else 0.0)
        assert float(s.plant.f_applied) == (ref.f[k - 1] if k > 0 else 0.0)


def test_zero_action_follows_the_reference_on_the_nominal_plant(ref):
    env = make_env(1, "mid", ref, realism="nominal", decim=DECIM, p_start=1.0)
    step = jax.jit(env.step)
    s, _ = env.reset(jax.random.key(0))
    for i in range(40):
        s, st = step(s, 0.0)
        assert not bool(st.terminated) and not bool(st.truncated)
        assert float(st.reward) > 0.9 and np.isfinite(st.obs).all()
    assert int(s.k) == 40 * DECIM and int(s.t) == 40
    assert np.abs(np.asarray(s.plant.x[:2]) - ref.x[40 * DECIM, :2]).max() < 0.02


def test_a_wrong_action_terminates_with_no_reward(ref):
    env = make_env(1, "mid", ref, realism="nominal", decim=DECIM, p_start=1.0)
    step = jax.jit(env.step)
    s, _ = env.reset(jax.random.key(0))
    for _ in range(400):
        s, st = step(s, 1.0)
        if bool(st.terminated):
            break
    assert bool(st.terminated) and not bool(st.truncated) and float(st.reward) == 0.0


def test_the_episode_is_truncated_after_max_s(ref):
    env = make_env(1, "mid", ref, realism="nominal", decim=DECIM, p_start=1.0, max_s=3 * DECIM * ref.control_dt)
    s, _ = env.reset(jax.random.key(0))
    flags = []
    for _ in range(3):
        s, st = env.step(s, 0.0)
        flags.append((bool(st.terminated), bool(st.truncated)))
    assert flags == [(False, False), (False, False), (False, True)]


def test_make_env_checks_its_arguments(ref):
    with pytest.raises(ValueError, match="control_dt"):
        make_env(1, "lab", ref)
    with pytest.raises(ValueError, match="decim"):
        make_env(1, "mid", ref, decim=0)
