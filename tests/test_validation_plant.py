"""The validation plant (MuJoCo): it agrees with `npend.dynamics` where it should, and its extra effects act."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("mujoco")

from npend.env import reset, rollout  # noqa: E402
from npend.params import BASE_RIG, nominal  # noqa: E402
from npend.validation.plant import LEVELS, Effects, Plant, _drawing_split, split_link  # noqa: E402


def _rig(quiet=True):
    cfg, p, hw = nominal(3, "mid", **BASE_RIG)
    if quiet:
        hw = hw._replace(push_rate=jnp.zeros(()), jitter_steps=jnp.zeros((), jnp.int32))
    return cfg, p, hw


def _plant(cfg, p, hw, eff, p_true=None):
    return Plant(cfg, p, p if p_true is None else p_true, hw, eff, np.random.default_rng(0), np.random.default_rng(1))


def _drive(plant, u, start=(0, 0, 0)):
    y, q = [plant.reset(start)], [plant.truth()[0]]
    for v in u:
        y.append(plant.step(v))
        q.append(plant.truth()[0])
    return np.array(y), np.array(q)


def _force(cfg, T=1000, amp=25.0):
    t = np.arange(T) * cfg.control_dt
    return amp * np.sin(2 * np.pi * 1.3 * t) * np.clip(t / 0.3, 0, 1)


@pytest.mark.parametrize("friction", [0.0, 1.0])
def test_parity_with_the_repository_dynamics(friction):
    """Open loop, same force: MuJoCo's motion is the motion of `npend.dynamics` (drive, delay and lag included)."""
    cfg, p, hw = _rig()
    p = p._replace(mu_joint=p.mu_joint * friction, mu_cart=p.mu_cart * friction, b_joint=p.b_joint * friction,
                   b_cart=p.b_cart * friction)
    u = _force(cfg)
    tr, _, _ = rollout(cfg, p, hw, reset(cfg, jax.random.key(0), (0, 0, 0)), lambda ps, y, t: (ps, jnp.asarray(u)[t]),
                       None, len(u))
    y, q = _drive(_plant(cfg, p, hw, Effects()), u)
    ref = np.asarray(tr.x)[:, :4]
    assert np.abs(ref[:, 1:] - np.pi).max() > 0.5                      # the links really swing
    assert np.abs(q - ref).max() < (1e-7 if friction == 0 else 2e-4)   # with friction: the tanh term is held over a step here
    assert np.abs(y - np.asarray(tr.y)).max() < 2 * float(hw.enc_res) + (0 if friction == 0 else 2e-4)


def test_stiff_extras_leave_the_motion_nearly_unchanged():
    """A very stiff belt and very stiff links are the rigid rig."""
    cfg, p, hw = _rig()
    u = _force(cfg)
    _, q0 = _drive(_plant(cfg, p, hw, Effects()), u)
    _, qb = _drive(_plant(cfg, p, hw, Effects(belt_hz=200.0)), u)
    _, qf = _drive(_plant(cfg, p, hw, Effects(flex_hz=150.0)), u)
    assert np.abs(qb - q0).max() < 2e-3
    assert np.abs(qf - q0).max() < 2e-3
    _, qs = _drive(_plant(cfg, p, hw, LEVELS["belt"]), u)              # and a real belt is not
    assert np.abs(qs - q0).max() > 1e-3


def test_split_link_keeps_mass_centre_and_inertia():
    cfg, p, hw = _rig()
    for i in range(3):
        m, l, c, J = (float(getattr(p, k)[i]) for k in ("m", "l", "c", "J"))
        for sm, sc, sj in ((1.0, 1.0, 1.0), (1.05, 0.95, 1.05), (0.95, 1.05, 0.95)):
            m2, c2, J2 = m * sm, c * sc, J * sj
            m_a, c_a, J_a, m_b, c_b, J_b = split_link(m2, l, c2, J2, *_drawing_split(m, l, c, J))
            pb = l / 2 + c_b
            assert m_a + m_b == pytest.approx(m2)
            assert (m_a * c_a + m_b * pb) / m2 == pytest.approx(c2)
            assert J_a + J_b + m_a * (c_a - c2) ** 2 + m_b * (pb - c2) ** 2 == pytest.approx(J2)
            assert min(J_a, J_b, c_a, c_b) > 0


def test_stiction_holds_a_link_the_tanh_curve_lets_creep():
    """The last link, let go inside its friction dead zone, stays put with hard friction and creeps without."""
    cfg, p, hw = _rig()
    dead = float(p.mu_joint[2] / (p.m[2] * 9.81 * p.c[2]))            # rad
    moved = {}
    for name, eff in (("tanh", Effects()), ("hard", LEVELS["stiction"])):
        plant = _plant(cfg, p, hw, eff)
        plant.reset((0, 0, 0))
        plant.data.qpos[plant.joint_q[2]] = 0.5 * dead
        for _ in range(2000):
            plant.step(0.0)
        moved[name] = abs(plant.data.qpos[plant.joint_q[2]] - 0.5 * dead) / dead
    assert moved["hard"] < 0.02
    assert moved["tanh"] > 0.2


def test_backlash_passes_no_force_inside_the_gap():
    cfg, p, hw = _rig()
    plant = _plant(cfg, p, hw, Effects(backlash_m=2e-3))
    plant.reset((0, 0, 0))
    plant.data.qvel[plant.motor_d] = 0.01                               # the motor drifts 0.2 mm inside a 2 mm gap
    for _ in range(20):
        plant.step(0.0)
    assert abs(plant.data.qpos[plant.motor_q]) > 1e-4
    assert abs(plant.data.qpos[plant.cart_q]) < 1e-5                    # only the coupling's damper reaches the cart


def test_readings_come_from_the_motor_shaft_and_carry_the_angle_dependent_error():
    cfg, p, hw = _rig()
    plant = _plant(cfg, p, hw, LEVELS["all"])
    plant.reset((0, 1, 0))
    plant.data.qpos[plant.motor_q] = 0.0123
    y = plant.observe()
    assert y[0] == pytest.approx(0.0123, abs=float(hw.cart_res))
    phi = np.array([math.pi, -math.pi, math.pi])
    err = y[1:] - phi
    amp = math.radians(0.10 + 0.05) + float(hw.enc_res)
    assert np.all(np.abs(err) <= amp) and np.abs(err).max() > 1e-5
    clean = _plant(cfg, p, hw, Effects())
    clean.reset((0, 1, 0))
    assert np.abs(clean.observe()[1:] - phi).max() <= float(hw.enc_res)


def test_actuator_gain_error_is_fixed_per_rig():
    cfg, p, hw = _rig()
    a = Plant(cfg, p, p, hw, LEVELS["actuator"], np.random.default_rng(5), np.random.default_rng(1))
    b = Plant(cfg, p, p, hw, LEVELS["actuator"], np.random.default_rng(5), np.random.default_rng(2))
    assert a.gain == b.gain and a.gain != 1.0 and abs(a.gain - 1) <= 0.05
