import jax
import jax.numpy as jnp

import npend  # noqa: F401  (enables float64)
from npend.dynamics import equilibrium
from npend.params import nominal
from npend.realism import plant_init, plant_step


def quiet(hw):
    return hw._replace(push_rate=jnp.array(0.0), jitter_steps=jnp.int32(0))


def still(n):
    return jnp.concatenate([equilibrium((0,) * n), jnp.zeros(n + 1)])


def setup(grade="mid", n=3):
    cfg, p, hw = nominal(n, grade)
    s = plant_init(cfg, still(n), jax.random.key(0))
    return cfg, p, hw, s


def run(cfg, p, hw, s, cmds):
    """Scan plant_step over a vector of commands; returns the final state."""
    @jax.jit
    def go(s, cmds):
        return jax.lax.scan(lambda s, c: (plant_step(cfg, p, hw, s, c)[0], None), s, cmds)[0]
    return go(s, cmds)


def test_delay_holds_force_back():
    cfg, p, hw, s = setup()
    hw = quiet(hw)._replace(tau_motor=jnp.array(1e-9))
    s, _ = plant_step(cfg, p, hw, s, 5.0); s, _ = plant_step(cfg, p, hw, s, 5.0)
    assert s.f_applied == 0.0            # 8 physics steps done, delay is 8
    s, _ = plant_step(cfg, p, hw, s, 5.0)
    assert jnp.isclose(s.f_applied, 5.0)


def test_zero_delay_applies_in_same_tick():
    cfg, p, hw, s = setup()
    hw0 = quiet(hw)._replace(tau_motor=jnp.array(1e-9), delay_steps=jnp.int32(0))
    assert jnp.isclose(plant_step(cfg, p, hw0, s, 5.0)[0].f_applied, 5.0)


def test_overlong_delay_is_clipped():
    cfg, p, hw, s = setup()
    hw9 = quiet(hw)._replace(delay_steps=jnp.int32(10_000))
    s2, y = plant_step(cfg, p, hw9, s, 5.0)
    assert jnp.isfinite(s2.x).all() and not s2.failed


def test_motor_lag():
    cfg, p, hw, s = setup("hobby")
    hw0 = quiet(hw)._replace(delay_steps=jnp.int32(0))
    s = run(cfg, p, hw0, s, jnp.full(5, 0.05 * hw0.f_max))  # 5 ticks = 10 ms
    assert jnp.isclose(s.f_applied, 0.05 * hw0.f_max * (1 - jnp.exp(-0.010 / 5e-3)), rtol=1e-6)


def test_track_end_is_a_sticky_failure():
    cfg, p, hw, s = setup("hobby")
    hw = quiet(hw)
    s = run(cfg, p, hw, s, jnp.full(1000, hw.f_max))  # 2 s of full force
    assert s.failed and s.f_applied == 0.0
    assert jnp.isfinite(s.x).all()
    assert jnp.abs(s.x[0]) <= hw.track_half + 0.01
    s2 = run(cfg, p, hw, s, jnp.zeros(100))
    assert s2.failed and s2.f_applied == 0.0
    assert jnp.array_equal(s2.x, s.x)


def test_nan_command_fails_safely():
    cfg, p, hw, s = setup()
    s2, y = plant_step(cfg, p, quiet(hw), s, jnp.nan)
    assert s2.failed and jnp.isfinite(s2.x).all() and jnp.isfinite(y).all()
    assert s2.f_applied == 0.0


def test_huge_command_is_clipped():
    cfg, p, hw, s = setup()
    hw0 = quiet(hw)._replace(tau_motor=jnp.array(1e-9), delay_steps=jnp.int32(0))
    assert plant_step(cfg, p, hw0, s, 1e9)[0].f_applied <= hw0.f_max


def test_no_pushes_means_deterministic():
    cfg, p, hw, _ = setup()
    hw = quiet(hw)
    xs = [run(cfg, p, hw, plant_init(cfg, still(3), jax.random.key(k)), jnp.zeros(200)).x
          for k in (1, 2)]
    assert jnp.array_equal(xs[0], xs[1])


def test_pushes_disturb():
    cfg, p, hw, s = setup()
    hw = hw._replace(push_rate=jnp.array(50.0))
    s = run(cfg, p, hw, s, jnp.zeros(2000))
    assert jnp.abs(s.x - still(3)).max() > 1e-4 and not s.failed


def test_plant_step_vmaps_over_states_and_commands():
    cfg, p, hw, _ = setup()
    keys = jax.random.split(jax.random.key(3), 8)
    s = jax.vmap(lambda k: plant_init(cfg, still(3), k))(keys)
    cmds = jnp.linspace(-1.0, 1.0, 8)
    s2, y = jax.jit(jax.vmap(lambda s, c: plant_step(cfg, p, hw, s, c)))(s, cmds)
    assert s2.x.shape == (8, 8) and y.shape == (8, 4)
    assert jnp.isfinite(s2.x).all()
