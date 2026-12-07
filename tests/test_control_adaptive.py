import jax
import jax.numpy as jnp
import numpy as np
import pytest

import npend  # noqa: F401  (enables float64)
from npend.control import adaptive
from npend.control.adaptive import design_adaptive, theta_of, with_theta
from npend.control.tracker import design, init_state, make_policy
from npend.env import reset, rollout
from npend.params import LOW_JOINT_FRICTION, nominal, variant_root
from npend.planner.library import load
from npend.planner.model import from_nominal

pytestmark = pytest.mark.usefixtures("on_cpu")


def setup(n, grade, start, target, joint_friction=1.0):
    """(cfg, p, hw, ref, s0) of the variant's committed reference on a plant without pushes or jitter."""
    cfg, p, hw = nominal(n, grade, joint_friction=joint_friction)
    hw = hw._replace(push_rate=jnp.array(0.0), jitter_steps=jnp.int32(0))
    model = from_nominal(n, grade, joint_friction=joint_friction)
    ref = load(n, grade, variant_root(joint_friction), model=model).reference(start, target)
    return cfg, p, hw, ref, reset(cfg, jax.random.key(0), start)


def link_error(tr, d, n):
    """(the plant failed, largest link-angle error along the reference in degrees)."""
    K = d.n_ticks
    err = np.abs(np.asarray(tr.x)[:K, 1:n + 1] - np.asarray(d.z_ref)[1:K + 1, 1:n + 1]).max()
    return bool(np.asarray(tr.failed).any()), float(np.degrees(err))


def test_design_tables():
    cfg, p, hw, ref, _ = setup(2, "lab", (0, 0), (1, 1))
    base = design(2, "lab", ref, hw=hw, p=p)
    d = design_adaptive(2, "lab", ref, hw=hw, p=p)
    K = d.n_ticks
    assert (K, d.delay, d.joints) == (base.n_ticks, base.delay, (0, 1))
    assert d.K_fb.shape == (K + 1, 7) and d.K_th.shape == (K + 1, 2)
    assert d.L.shape == (K + 1, 7, 3) and d.L_th.shape == (K + 1, 2, 3)
    assert jnp.array_equal(d.z_ref, base.z_ref) and jnp.array_equal(d.u_ff, base.u_ff)
    assert jnp.abs(d.K_fb - base.K_fb).max() < 1e-8          # the damping is not controllable: the same feedback on z
    assert jnp.all(d.K_th[K] == 0) and jnp.all(d.L_th[K] == 0) and jnp.abs(d.K_th).max() > 0
    assert jnp.abs(d.L_th[:K]).max() > 0

    known = design_adaptive(2, "lab", ref, hw=hw, p=p, joints=(1,), estimate=False)
    assert known.joints == (1,) and known.K_th.shape == (K + 1, 1)
    assert jnp.all(known.L_th == 0) and jnp.array_equal(known.L, base.L)
    assert jnp.abs(known.K_th[:, 0] - d.K_th[:, 1]).max() < 1e-8
    for joints in ((), (0, 0), (2,)):
        with pytest.raises(ValueError, match="joints"):
            design_adaptive(2, "lab", ref, hw=hw, p=p, joints=joints)


def test_theta_scales_the_damping_of_its_joints():
    _, p, _ = nominal(3, "lab")
    scaled = with_theta(p, (0, 2), jnp.log(jnp.array([2.0, 0.5])))
    assert jnp.allclose(scaled.b_joint / p.b_joint, jnp.array([2.0, 1.0, 0.5]))
    assert jnp.allclose(theta_of(p, scaled, (0, 2)), jnp.log(jnp.array([2.0, 0.5])))
    for f in p._fields:                                             # nothing else is touched
        if f != "b_joint":
            assert jnp.array_equal(getattr(scaled, f), getattr(p, f))


def test_without_estimation_and_at_theta_zero_it_is_the_classical_tracker():
    cfg, p, hw, ref, s0 = setup(1, "mid", (0,), (1,))
    base = design(1, "mid", ref, hw=hw, p=p)
    d = design_adaptive(1, "mid", ref, hw=hw, p=p, estimate=False)
    steps = d.n_ticks + 2000
    tr0, _, _ = rollout(cfg, p, hw, s0, make_policy(1, "mid", base, hw=hw, p=p), init_state(base), steps)
    tr1, _, ps = rollout(cfg, p, hw, s0, adaptive.make_policy(1, "mid", d, hw=hw, p=p), adaptive.init_state(d), steps)
    assert jnp.abs(tr1.x - tr0.x).max() < 1e-9 and jnp.all(ps.theta == 0)


def test_estimates_a_doubled_damping_of_one_link():
    cfg, p, hw, ref, s0 = setup(1, "mid", (0,), (1,))
    d = design_adaptive(1, "mid", ref, hw=hw, p=p)
    plant = p._replace(b_joint=p.b_joint * 2)
    _, _, ps = rollout(cfg, plant, hw, s0, adaptive.make_policy(1, "mid", d, hw=hw, p=p), adaptive.init_state(d), d.n_ticks)
    assert abs(float(jnp.exp(ps.theta[0])) - 2.0) < 0.15           # measured 1.947
    _, _, ps = rollout(cfg, p, hw, s0, adaptive.make_policy(1, "mid", d, hw=hw, p=p), adaptive.init_state(d), d.n_ticks)
    assert abs(float(jnp.exp(ps.theta[0])) - 1.0) < 0.05           # and leaves a nominal plant's estimate alone


def test_follows_a_three_link_motion_the_classical_tracker_loses_when_the_last_damping_doubles():
    # 000 -> 010 of the low-friction library: the 20 g last link spins at 23 rad/s
    n, grade = 3, "lab"
    cfg, p, hw, ref, s0 = setup(n, grade, (0, 0, 0), (0, 1, 0), LOW_JOINT_FRICTION)
    plant = p._replace(b_joint=p.b_joint * jnp.array([1.0, 1.0, 2.0]))
    base = design(n, grade, ref, hw=hw, p=p)
    steps = base.n_ticks + 2000
    tr, _, _ = rollout(cfg, plant, hw, s0, make_policy(n, grade, base, hw=hw, p=p), init_state(base), steps)
    assert link_error(tr, base, n)[0]                                # the classical tracker: the plant fails

    d = design_adaptive(n, grade, ref, hw=hw, p=p)
    tr, _, ps = rollout(cfg, plant, hw, s0, adaptive.make_policy(n, grade, d, hw=hw, p=p), adaptive.init_state(d), steps)
    failed, err = link_error(tr, d, n)
    assert not failed and err < 10.0                                 # measured 6.8 deg
    assert abs(float(jnp.exp(ps.theta[2])) - 2.0) < 0.1              # measured 2.00
    target = np.asarray(d.z_ref)[-1, 1:n + 1]
    assert np.degrees(np.abs(np.asarray(tr.x)[-1, 1:n + 1] - target).max()) < 1.0

    known = design_adaptive(n, grade, ref, hw=hw, p=p, estimate=False)
    first = adaptive.init_state(known, theta_of(p, plant, known.joints))
    tr, _, ps = rollout(cfg, plant, hw, s0, adaptive.make_policy(n, grade, known, hw=hw, p=p), first, steps)
    failed, err = link_error(tr, known, n)
    assert not failed and err < 8.0                                  # measured 5.3 deg
    assert jnp.allclose(jnp.exp(ps.theta), jnp.array([1.0, 1.0, 2.0]))


def test_policy_refuses_a_design_for_another_delay():
    cfg, p, hw, ref, _ = setup(1, "mid", (0,), (1,))
    d = design_adaptive(1, "mid", ref, hw=hw, p=p)
    with pytest.raises(ValueError, match="delay"):
        adaptive.make_policy(1, "mid", d._replace(delay=d.delay + 1), hw=hw, p=p)
