import jax
import jax.numpy as jnp
import pytest

from npend.params import (BASE_RIG, DESIGN_B, GRADES, MU_JOINT, LOW_JOINT_FRICTION, PHYS_DT, SimConfig, link_from_rod, nominal,
                          sample, uncertainty, variant_root)


def test_nominal_three_link_mid():
    cfg, p, hw = nominal(3, "mid")
    assert cfg == SimConfig(n=3, substeps=4, control_dt=1e-3)
    assert jnp.allclose(p.m, jnp.array([0.08, 0.075, 0.02]))
    assert jnp.allclose(p.c, jnp.array([0.24375, 0.2083333, 0.10]), atol=1e-6)
    assert jnp.allclose(p.J, jnp.array([6.469e-4, 3.906e-4, 6.667e-5]), rtol=1e-3)
    assert jnp.isclose(hw.f_max, 35.25) and jnp.isclose(hw.track_half, 0.75)
    assert jnp.isclose(hw.enc_res, 2 * jnp.pi / 65536)
    assert int(hw.delay_steps) == 8 and int(hw.jitter_steps) == 1


def test_grade_timing():
    assert nominal(3, "hobby")[0].substeps == 8 and int(nominal(3, "hobby")[2].delay_steps) == 16
    assert nominal(3, "lab")[0].substeps == 2 and int(nominal(3, "lab")[2].delay_steps) == 2


def test_last_link_has_no_tip_mass():
    assert jnp.isclose(nominal(1, "mid")[1].m[0], 0.03)
    assert jnp.isclose(nominal(1, "mid")[1].c[0], 0.15)


def test_length_scale():
    assert jnp.allclose(nominal(3, "mid", 0.5)[1].l, jnp.array([0.15, 0.125, 0.10]))


def test_four_links_continue_the_pattern():
    cfg, p, hw = nominal(4, "lab")
    assert cfg.n == 4 and p.m.shape == (4,)
    assert jnp.allclose(p.l, jnp.array([0.30, 0.25, 0.20, 0.15]))
    assert jnp.allclose(p.m[:2], nominal(3, "lab")[1].m[:2])              # the first two links are unchanged
    assert float(p.m[2]) > float(nominal(3, "lab")[1].m[2])               # the third now carries a joint
    assert float(hw.f_max) > float(nominal(3, "lab")[2].f_max)            # the force limit follows the total mass


def test_bad_arguments():
    with pytest.raises(ValueError):
        nominal(5, "mid")
    with pytest.raises(ValueError):
        nominal(3, "pro")
    with pytest.raises(ValueError):
        uncertainty("pro")


def test_uncertainty():
    assert [uncertainty(g) for g in ("hobby", "mid", "lab")] == [0.10, 0.05, 0.02]


@pytest.mark.parametrize("grade", sorted(GRADES))
def test_control_period_is_whole_physics_steps(grade):
    cfg, _, _ = nominal(1, grade)
    assert cfg.control_dt == cfg.substeps * PHYS_DT


@pytest.mark.parametrize("change", [dict(rate=3000), dict(delay=2.1e-3)])
def test_timing_off_the_physics_grid_is_rejected(monkeypatch, change):
    monkeypatch.setitem(GRADES, "odd", dict(GRADES["mid"], **change))
    with pytest.raises(ValueError, match="physics step"):
        nominal(1, "odd")


def test_sample_stays_physical():  # Review Focus 4
    _, p, hw = nominal(3, "hobby"); frac = uncertainty("hobby")
    ps, hs = jax.vmap(lambda k: sample(k, p, hw, frac))(jax.random.split(jax.random.key(0), 1000))
    for field in ps:
        assert (field > 0).all()
    assert (ps.c <= ps.l).all()
    assert (jnp.abs(ps.m / p.m - 1) <= frac + 1e-12).all() and ps.m.std() > 0
    assert (ps.b_joint >= 0.5 * p.b_joint).all() and (ps.b_joint <= 2.0 * p.b_joint).all()
    assert (jnp.abs(hs.enc_offset) <= 8.7e-4).all() and (hs.f_max == hw.f_max).all()
    for name in hw._fields:
        if name != "enc_offset":
            assert (getattr(hs, name) == getattr(hw, name)).all(), name

def test_grade_drive_limits():
    assert (GRADES["hobby"]["accel"], GRADES["hobby"]["v_max"]) == (20.0, 2.0)
    assert (GRADES["mid"]["accel"], GRADES["mid"]["v_max"]) == (30.0, 3.0)
    assert (GRADES["lab"]["accel"], GRADES["lab"]["v_max"]) == (50.0, 5.0)
    assert jnp.isclose(nominal(3, "lab")[2].f_max, 108.75)


def test_joint_friction_variant():
    assert jnp.allclose(nominal(3, "mid", joint_friction=LOW_JOINT_FRICTION)[1].mu_joint, LOW_JOINT_FRICTION * MU_JOINT)
    assert jnp.allclose(nominal(3, "mid")[1].mu_joint, MU_JOINT)        # joint_friction is a multiple of MU_JOINT
    assert variant_root() == "data/references" and variant_root(0.02) == "data/references_jf0.02"
    with pytest.raises(ValueError): nominal(3, "mid", joint_friction=-1.0)


def test_each_variant_value_has_its_own_directory():
    assert variant_root(0.0) == "data/references_jf0"
    for bad in (0.02000001, 1 / 3, float("nan"), -0.5):     # :g writes 0.02000001 as 0.02, 1/3 as 0.333333
        with pytest.raises(ValueError): variant_root(bad)


def test_design_b_has_a_heavier_last_link():
    _, p, hw = nominal(3, "lab", **DESIGN_B)
    m, c, J = link_from_rod(0.20, 0.3)
    assert DESIGN_B == dict(joint_friction=0.3, last_tip_mass=0.3)
    assert jnp.isclose(p.m[-1], 0.32) and jnp.isclose(p.m[-1], m) and jnp.isclose(p.c[-1], c) and jnp.isclose(p.J[-1], J)
    assert jnp.allclose(p.m[:2], jnp.array([0.08, 0.075])) and jnp.allclose(p.l, jnp.array([0.30, 0.25, 0.20]))
    assert jnp.allclose(p.mu_joint, 3e-4) and jnp.isclose(hw.f_max, 50 * (2.0 + 0.08 + 0.075 + 0.32))
    _, p0, hw0 = nominal(3, "lab")                                     # the default is unchanged
    assert jnp.allclose(p0.m, jnp.array([0.08, 0.075, 0.02])) and jnp.isclose(hw0.f_max, 108.75)
    assert jnp.isclose(nominal(1, "mid", last_tip_mass=0.3)[1].m[0], 0.33)   # one link: the only link is the last


def test_tip_mass_variant_directories():
    assert variant_root(**DESIGN_B) == "data/references_jf0.3_tip0.3"
    assert variant_root(last_tip_mass=0.3) == "data/references_tip0.3" and variant_root() == "data/references"
    assert variant_root(0.02, 0.0) == "data/references_jf0.02"
    for bad in (-0.3, 1 / 3, float("nan")):
        with pytest.raises(ValueError): variant_root(last_tip_mass=bad)
    with pytest.raises(ValueError): nominal(3, "lab", last_tip_mass=-0.3)


def test_base_rig_has_ten_times_the_link_weight():
    _, p0, hw0 = nominal(3, "mid", joint_friction=LOW_JOINT_FRICTION)
    _, p, hw = nominal(3, "mid", **BASE_RIG)
    assert BASE_RIG == dict(joint_friction=0.2, link_mass=10.0, cart_mass=5.0)
    assert jnp.allclose(p.m, 10 * p0.m) and jnp.allclose(p.J, 10 * p0.J)             # weight and inertia
    assert jnp.allclose(p.l, p0.l) and jnp.allclose(p.c, p0.c)                       # same geometry
    assert jnp.allclose(p.mu_joint, 10 * p0.mu_joint) and jnp.allclose(p.b_joint, 10 * p0.b_joint)   # same against weight
    assert p.m_cart == 5 * p0.m_cart and p.b_cart == 5 * p0.b_cart and p.mu_cart == 5 * p0.mu_cart   # five times the grade's cart
    assert jnp.isclose(hw.f_max, 30 * (5.0 + 0.8 + 0.75 + 0.2))
    _, p1, hw1 = nominal(3, "mid", joint_friction=0.2, link_mass=10.0)                # the grade's own cart
    assert p1.m_cart == p0.m_cart and p1.b_cart == p0.b_cart and jnp.isclose(hw1.f_max, 30 * (1.0 + 0.8 + 0.75 + 0.2))
    _, p2, hw2 = nominal(3, "mid", joint_friction=0.04, link_mass=2.0)                # the same rig at a fifth of the scale
    assert all(jnp.allclose(a, 5 * b) for a, b in zip((*p[:2], *p[4:]), (*p2[:2], *p2[4:]))) and jnp.isclose(hw.f_max, 5 * hw2.f_max)
    with pytest.raises(ValueError): nominal(3, "mid", cart_mass=0.0)
    assert variant_root(**BASE_RIG) == "data/references_jf0.2_lm10_cm5"
    assert variant_root(0.3, 0.3, 2.0) == "data/references_jf0.3_tip0.3_lm2"
    assert jnp.isclose(nominal(3, "lab", link_mass=2.0, last_tip_mass=0.3)[1].m[-1], 0.04 + 0.3)     # the tip mass is in kg
    with pytest.raises(ValueError): nominal(3, "mid", link_mass=0.0)


def test_cart_drive_changes_the_cart_mass_alone():
    _, p, hw = nominal(3, "mid", **BASE_RIG)
    _, p1, hw1 = nominal(3, "mid", joint_friction=0.2, link_mass=10.0, cart_mass=1.0, cart_drive=5.0)
    assert p1.m_cart == 1.0                                                              # the mass is the 1 kg cart's
    assert p1.b_cart == p.b_cart and p1.mu_cart == p.mu_cart and hw1.f_max == hw.f_max   # bearings and motor are the 5 kg cart's
    assert all(jnp.array_equal(a, b) for a, b in zip(p1[1:7], p[1:7]))           # links unchanged
    _, p5, hw5 = nominal(3, "mid", joint_friction=0.2, link_mass=10.0, cart_mass=5.0, cart_drive=5.0)
    assert all(jnp.array_equal(a, b) for a, b in zip(p5, p)) and hw5.f_max == hw.f_max                                            # cart_drive = cart_mass is the rig itself
    assert variant_root(0.2, 0.0, 10.0, 5.0, 5.0) == variant_root(**BASE_RIG)
    assert variant_root(0.2, 0.0, 10.0, 2.0, 5.0) == "data/references_jf0.2_lm10_cm2_cd5"
    with pytest.raises(ValueError): nominal(3, "mid", cart_drive=0.0)
