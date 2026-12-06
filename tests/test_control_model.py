import jax
import jax.numpy as jnp
import pytest

import npend  # noqa: F401  (enables float64)
from npend.control.model import delay_ticks, linearize_tick, measure_matrix, tick, tick_free
from npend.dynamics import equilibrium
from npend.env import reset
from npend.params import nominal
from npend.realism import plant_step

pytestmark = pytest.mark.usefixtures("on_cpu")


def quiet(hw):
    return hw._replace(push_rate=jnp.array(0.0), jitter_steps=jnp.int32(0))


def test_delay_ticks():
    assert [delay_ticks(*nominal(3, g)[::2]) for g in ("hobby", "mid", "lab")] == [2, 2, 1]


def test_delay_ticks_refuses_a_part_tick():
    cfg, _, hw = nominal(1, "mid")                       # 4 physics steps per tick
    assert delay_ticks(cfg, hw._replace(delay_steps=jnp.int32(12))) == 3
    for steps in (3, 5, 6):                              # 6 / 4 would round to 2 (or 1) ticks
        with pytest.raises(ValueError, match="whole number of control ticks"):
            delay_ticks(cfg, hw._replace(delay_steps=jnp.int32(steps)))


@pytest.mark.parametrize("grade", ["hobby", "mid", "lab"])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_tick_matches_plant(n, grade):               # also Review Focus 2: commands beyond the limit are in the sequence
    cfg, p, hw = nominal(n, grade); hw = quiet(hw)._replace(track_half=jnp.array(100.0)); m = delay_ticks(cfg, hw)
    cmds = 1.5 * hw.f_max * jnp.sin(jnp.arange(400) * 0.05) * jnp.cos(jnp.arange(400) * 0.013)
    s = reset(cfg, jax.random.key(0), (0,) * n); z = jnp.concatenate([s.x, jnp.zeros(1)])
    step = jax.jit(lambda s, c: plant_step(cfg, p, hw, s, c))
    mtick = jax.jit(lambda z, u: tick(cfg, p, hw, z, u))
    for k in range(400):
        s, _ = step(s, cmds[k])
        z = mtick(z, cmds[k - m] if k >= m else 0.0)
        assert not s.failed
        assert jnp.allclose(z[:-1], s.x, atol=1e-10) and jnp.isclose(z[-1], s.f_applied, atol=1e-10), k


def test_speed_limit_is_in_the_model():
    cfg, p, hw = nominal(1, "hobby"); hw = quiet(hw)._replace(track_half=jnp.array(100.0))
    z = jnp.zeros(5).at[1].set(jnp.pi)
    for _ in range(1000): z = tick(cfg, p, hw, z, hw.f_max)
    assert 0.7 * hw.v_max < z[2] < hw.v_max


@pytest.mark.parametrize("config", [(1,), (0, 1), (1, 1, 1), (0, 0, 0)])
def test_linearization_matches_finite_differences(config):
    n = len(config); cfg, p, hw = nominal(n, "mid")
    z0 = jnp.concatenate([equilibrium(config), jnp.zeros(n + 2)])
    A, B = linearize_tick(cfg, p, hw, z0, 0.0)
    p0 = p._replace(mu_joint=p.mu_joint * 0, mu_cart=p.mu_cart * 0); e = 1e-6
    for i in range(2 * n + 3):
        col = (tick_free(cfg, p0, hw, z0.at[i].add(e), 0.0) - tick_free(cfg, p0, hw, z0.at[i].add(-e), 0.0)) / (2 * e)
        assert jnp.allclose(A[:, i], col, atol=1e-6)
    colB = (tick_free(cfg, p0, hw, z0, e) - tick_free(cfg, p0, hw, z0, -e)) / (2 * e)
    assert A.shape == (2 * n + 3, 2 * n + 3) and jnp.allclose(B, colB, atol=1e-6)
    unstable = int((jnp.abs(jnp.linalg.eigvals(A)) > 1 + 1e-9).sum())
    assert unstable == sum(config)


def test_measure_matrix():
    C = measure_matrix(3); z = jnp.array([0.1, 0.3, 0.5, 0.4, 9, 9, 9, 9, 7.0])
    assert C.shape == (4, 9) and jnp.allclose(C @ z, jnp.array([0.1, 0.3, 0.2, -0.1]))
