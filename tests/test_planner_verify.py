import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from npend.dynamics import xdot
from npend.params import PHYS_DT, nominal
from npend.planner.model import from_nominal
from npend.planner.nlp import FULL, Knots, Limits, endpoints, linear_guess, polish, solve
from npend.planner.verify import (USE_SLACK, WINDOW_TOL_ANGLE, WINDOW_TOL_CART, check, replay,
                                  resample)

pytestmark = pytest.mark.usefixtures("on_cpu")


def polished(start, target, net, T=2.0):
    m = from_nominal(1, "mid"); q0, qT = endpoints(start, target, net)
    a = solve(m, q0, qT, T, linear_guess(q0, qT, T), time_limit=20.0)
    return m, polish(m, a)


@pytest.fixture(scope="module")
def up():
    return polished((0,), (1,), (1,))


@pytest.fixture(scope="module")
def down():
    return polished((1,), (0,), (1,))


def test_resample_shapes_and_ends(up):
    m, a = up; x, f = resample(a.knots, m.control_dt)
    assert x.shape == (2001, 4) and f.shape == (2000,)
    assert np.allclose(x[0], a.knots.x[0]) and np.allclose(x[-1], a.knots.x[-1])
    assert f.sum() * m.control_dt == pytest.approx(np.trapezoid(a.knots.f, a.knots.t), rel=1e-6)


def test_planned_swing_up_passes(up):
    m, a = up; v = check(m, a.knots)
    assert v.ok and v.window_angle <= WINDOW_TOL_ANGLE and v.window_cart <= WINDOW_TOL_CART
    assert v.use.force <= 0.8 * USE_SLACK and v.use.speed <= 0.8 * USE_SLACK and v.use.track <= 0.7 * USE_SLACK
    assert v.x_open.shape == v.x_ref.shape and np.isfinite(v.final_angle)


def test_swing_down_passes(down):
    m, a = down; v = check(m, a.knots)
    assert v.ok and np.isfinite(v.final_angle)


def test_unpolished_plan_fails(up):                      # the wide friction smoothing alone is not good enough
    m, _ = up; q0, qT = endpoints((0,), (1,), (1,))
    a = solve(m, q0, qT, 2.0, linear_guess(q0, qT, 2.0), time_limit=20.0)
    v = check(m, a.knots)
    assert a.ok and not v.ok and v.window_angle > WINDOW_TOL_ANGLE


def test_scaled_force_is_caught(up):
    m, a = up; v = check(m, dataclasses.replace(a.knots, f=a.knots.f * 1.1))
    assert not v.ok and v.window_angle > 3 * WINDOW_TOL_ANGLE and v.t_diverge is not None


def test_wrong_model_is_caught():
    m = from_nominal(1, "mid"); wrong = dataclasses.replace(m, m=(m.m[0] * 1.3,))
    q0, qT = endpoints((0,), (1,), (1,))
    a = polish(wrong, solve(wrong, q0, qT, 2.0, linear_guess(q0, qT, 2.0), time_limit=20.0))
    v = check(m, a.knots)
    assert a.ok and not v.ok and v.window_angle > 3 * WINDOW_TOL_ANGLE   # fine inside the optimizer, wrong in the simulator


def test_limit_use_is_measured_between_knots(up):        # Review Focus 3
    m, a = up; k = a.knots; x = k.x.copy()
    x[len(x) // 2, 0] = 0.69 * m.track_half; xd = k.xd.copy(); xd[len(x) // 2, 0] = 80.0   # overshoots between knots
    v = check(m, dataclasses.replace(k, x=x, xd=xd))
    assert v.use.track > 0.7 * USE_SLACK and not v.ok


def test_hold_replays_exactly():
    m = from_nominal(3, "lab"); q = np.array([0, 0, np.pi, 0.0]); t = np.linspace(0, 1, 51)
    x = np.tile(np.concatenate([q, np.zeros(4)]), (51, 1))
    v = check(m, Knots(t, x, np.zeros(51), np.zeros_like(x)))
    assert v.ok and v.window_angle < 1e-9 and v.t_diverge is None and v.use == Limits(0.0, 0.0, 0.0)


def simulated(m, x0, f, ticks):
    """Knots at every control tick of the simulator's own motion under a constant force.

    The reference is the replay itself, so its window errors are zero and only limit use decides `ok`.
    """
    _, p, _ = nominal(m.n, m.grade)
    x = np.asarray(replay(p, np.asarray(x0, dtype=float), np.full(ticks, f), round(m.control_dt / PHYS_DT)))
    xd = np.asarray(jax.vmap(lambda s: xdot(p, s, f, jnp.zeros(m.n + 1)))(jnp.asarray(x)))
    return Knots(np.arange(ticks + 1) * m.control_dt, x, np.full(ticks + 1, f), xd)


def test_force_along_the_motion_is_caught():
    m = from_nominal(1, "mid")                           # full margin force, pushing the way the cart moves
    v = check(m, simulated(m, [0, np.pi, 0, 0], 0.8 * m.f_max, 60))
    assert v.window_angle < 1e-9 and v.window_cart < 1e-9
    assert v.use.speed > 0.3 and v.use.speed < 0.8 and v.use.track < 0.7
    assert v.use.force > 0.8 * USE_SLACK and not v.ok    # the sloped limit, not plain |f| / f_max


def test_too_fast_is_caught():
    m = from_nominal(1, "mid")                           # coasting at 0.87 of top speed, no force
    v = check(m, simulated(m, [0, np.pi, 0.87 * m.v_max, 0], 0.0, 50))
    assert v.window_angle < 1e-9 and v.use.force == 0.0 and v.use.track < 0.7
    assert v.use.speed > 0.8 * USE_SLACK and not v.ok


def test_full_limits_allow_no_slack_past_the_real_limit():   # M6
    m = from_nominal(1, "mid")                           # 1% over the real top speed
    v = check(m, simulated(m, [0, np.pi, 1.01 * m.v_max, 0], 0.0, 50), FULL)
    assert v.window_angle < 1e-9 and 1.0 < v.use.speed <= USE_SLACK and not v.ok


def test_check_uses_the_models_own_physics():           # F2
    short = from_nominal(1, "mid", length_scale=0.7); q0, qT = endpoints((0,), (1,), (1,))
    a = polish(short, solve(short, q0, qT, 2.0, linear_guess(q0, qT, 2.0), time_limit=20.0))
    v = check(short, a.knots)
    assert a.ok and v.ok
    wrong = check(from_nominal(1, "mid"), a.knots)      # the same knots on the full-length links
    assert not wrong.ok and wrong.window_angle > 3 * WINDOW_TOL_ANGLE


def test_control_period_must_be_whole_physics_steps():  # F2
    m = from_nominal(1, "mid"); t = np.linspace(0, 1, 51)
    x = np.tile([0.0, np.pi, 0.0, 0.0], (51, 1)); hold = Knots(t, x, np.zeros(51), np.zeros_like(x))
    assert check(dataclasses.replace(m, control_dt=5e-4), hold).ok    # not mid's period, but whole steps
    with pytest.raises(ValueError, match="physics steps"):
        check(dataclasses.replace(m, control_dt=1.1e-3), hold)
