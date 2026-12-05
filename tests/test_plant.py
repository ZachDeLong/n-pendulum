import jax
import jax.numpy as jnp
import numpy as np
import pytest

import npend  # noqa: F401  (enables float64)
from npend.dynamics import equilibrium
from npend.params import D_MAX, G, PHYS_DT, PUSH_STEPS, nominal
from npend.realism import plant_init, plant_step


def quiet(hw):
    return hw._replace(push_rate=jnp.array(0.0), jitter_steps=jnp.int32(0))


def one_step(cfg):
    """The same configuration with one physics step per control tick."""
    return cfg._replace(substeps=1, control_dt=PHYS_DT)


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
    # The delay saturates at D_MAX - 1 = 63 physics steps: the command from step 1 is
    # applied at step 64, the last substep of tick 16 (4 substeps per tick on mid).
    cfg, p, hw, s = setup()
    assert cfg.substeps == 4 and D_MAX == 64
    hw = quiet(hw)._replace(tau_motor=jnp.array(1e-9), delay_steps=jnp.int32(10_000))
    s15 = run(cfg, p, hw, s, jnp.full(15, 5.0))
    assert s15.f_applied == 0.0 and not s15.failed
    s16 = run(cfg, p, hw, s, jnp.full(16, 5.0))
    assert jnp.isclose(s16.f_applied, 5.0) and not s16.failed
    # Exactly 63, at one physics step per tick.
    cfg1 = one_step(cfg)
    assert run(cfg1, p, hw, s, jnp.full(D_MAX - 1, 5.0)).f_applied == 0.0
    assert jnp.isclose(run(cfg1, p, hw, s, jnp.full(D_MAX, 5.0)).f_applied, 5.0)


def test_negative_jittered_delay_is_clipped_to_zero():
    # delay 0 with jitter 3 draws -3 ... 3; a negative draw must act as no delay, not read
    # an old (still zero) entry of the delay line.
    cfg, p, hw, s = setup()
    hw = hw._replace(push_rate=jnp.array(0.0), tau_motor=jnp.array(1e-9),
                     delay_steps=jnp.int32(0), jitter_steps=jnp.int32(3))
    keys = jax.random.split(jax.random.key(4), 50)
    f = jax.jit(jax.vmap(lambda k: plant_step(cfg, p, hw, s._replace(key=k), 5.0)[0].f_applied))(keys)
    assert jnp.allclose(f, 5.0, rtol=0, atol=1e-12)


def test_jitter_spreads_the_delay_over_three_steps():
    # One physics step per tick, and a delay line pre-filled with each entry's age in
    # steps at the coming step, so the applied force reads out the delay that was drawn.
    cfg, p, hw, s = setup()
    cfg1 = one_step(cfg)
    hw = hw._replace(push_rate=jnp.array(0.0), tau_motor=jnp.array(1e-9),
                     delay_steps=jnp.int32(8), jitter_steps=jnp.int32(1))
    s = s._replace(cmd_buf=jnp.arange(1.0, D_MAX + 1))
    keys = jax.random.split(jax.random.key(5), 200)
    delay = jax.jit(jax.vmap(
        lambda k: plant_step(cfg1, p, hw, s._replace(key=k), 0.0)[0].f_applied))(keys)
    assert set(delay.tolist()) == {7.0, 8.0, 9.0}


def test_motor_lag():
    cfg, p, hw, s = setup("hobby")
    hw0 = quiet(hw)._replace(delay_steps=jnp.int32(0))
    s = run(cfg, p, hw0, s, jnp.full(5, 0.05 * hw0.f_max))  # 5 ticks
    want = 0.05 * hw0.f_max * (1 - jnp.exp(-5 * cfg.control_dt / hw0.tau_motor))
    assert jnp.isclose(s.f_applied, want, rtol=1e-6)


@pytest.mark.parametrize("grade", ["hobby", "mid", "lab"])
def test_speed_limit_caps_the_cart(grade):
    cfg, p, hw, s = setup(grade)
    hw = quiet(hw)._replace(track_half=jnp.array(100.0))

    def go(s, _):
        s, _ = plant_step(cfg, p, hw, s, hw.f_max)
        return s, s.x[cfg.n + 1]

    s, v = jax.jit(lambda s: jax.lax.scan(go, s, None, length=round(1.5 / cfg.control_dt)))(s)
    assert not s.failed
    assert v.max() < hw.v_max and v.max() >= 0.85 * hw.v_max
    assert jnp.abs(v[-1] - v[-50]) < 0.02 * hw.v_max  # settled


def test_push_model():
    # One physics step per tick, so every step's push is recorded.  The record is taken
    # after the step: a push applied for PUSH_STEPS steps shows in PUSH_STEPS - 1 records
    # (its last step zeroes it), with push_left counting down PUSH_STEPS - 1 ... 1.
    cfg, p, hw, s = setup()
    cfg1 = one_step(cfg)
    hw = hw._replace(push_rate=jnp.array(1000.0))

    def go(s, _):
        s, _ = plant_step(cfg1, p, hw, s, 0.0)
        return s, (s.push, s.push_left)

    s, (push, left) = jax.jit(lambda s: jax.lax.scan(go, s, None, length=4000))(s)
    assert not s.failed
    P, L = np.asarray(push), np.asarray(left)
    nz = P != 0
    assert (nz.sum(axis=1) <= 1).all()
    active = nz.any(axis=1)
    idx = nz.argmax(axis=1)[active]
    ref = np.concatenate([[float(hw.f_max)], np.asarray(p.m * G * p.c)])
    assert (np.abs(P[active, idx]) <= float(hw.push_scale) * ref[idx] * (1 + 1e-12)).all()
    assert set(idx.tolist()) == set(range(cfg.n + 1))

    edges = np.diff(np.concatenate([[0], active.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    complete = ends < len(active)
    assert complete.sum() >= 20
    for a, b in zip(starts[complete], ends[complete]):
        assert b - a == PUSH_STEPS - 1
        assert (P[a:b] == P[a]).all()
        assert (L[a:b] == np.arange(PUSH_STEPS - 1, 0, -1)).all() and L[b] == 0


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
    # One physics step from rest, so the speed-dependent limit is still the full f_max.
    cfg, p, hw, s = setup()
    cfg1 = one_step(cfg)
    hw0 = quiet(hw)._replace(tau_motor=jnp.array(1e-9), delay_steps=jnp.int32(0))
    assert jnp.isclose(plant_step(cfg1, p, hw0, s, 1e9)[0].f_applied, hw0.f_max)
    assert jnp.isclose(plant_step(cfg1, p, hw0, s, -1e9)[0].f_applied, -hw0.f_max)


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
    hw = hw._replace(delay_steps=jnp.int32(0), push_rate=jnp.array(50.0))  # commands act this tick
    keys = jax.random.split(jax.random.key(3), 8)
    s = jax.vmap(lambda k: plant_init(cfg, still(3), k))(keys)
    cmds = jnp.linspace(-1.0, 1.0, 8)
    s2, y = jax.jit(jax.vmap(lambda s, c: plant_step(cfg, p, hw, s, c)))(s, cmds)
    assert s2.x.shape == (8, 8) and y.shape == (8, 4)
    assert jnp.isfinite(s2.x).all()
    one = jax.jit(lambda s, c: plant_step(cfg, p, hw, s, c))
    for i in (2, 7):
        si, yi = one(jax.tree.map(lambda a: a[i], s), cmds[i])
        assert jnp.array_equal(y[i], yi)
        for name in ("x", "f_applied", "cmd_buf", "push", "push_left", "failed"):
            assert jnp.allclose(getattr(s2, name)[i], getattr(si, name), rtol=0, atol=1e-12), name
        assert jnp.array_equal(jax.random.key_data(s2.key[i]), jax.random.key_data(si.key))
