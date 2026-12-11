import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import npend  # noqa: F401  (enables float64)
from npend.control.lqg import cost, noise, steady
from npend.control.model import linearize_tick, measure_matrix, tick
from npend.control.tracker import design, init_state, make_policy
from npend.env import reset, rollout, rollout_reduce
from npend.params import LOW_JOINT_FRICTION, G, nominal, variant_root
from npend.planner.library import load
from npend.planner.model import from_nominal

pytestmark = pytest.mark.usefixtures("on_cpu")


def quiet(hw):
    return hw._replace(push_rate=jnp.array(0.0), jitter_steps=jnp.int32(0))


def run(n, grade, start, target, hw_edit=quiet, extra_s=3.0, d_edit=None, p_edit=None, joint_friction=1.0):
    """Track the committed reference start -> target of the joint-friction variant, then hold for
    extra_s.  Plant and controller share the parameters: the variant's nominal, edited by hw_edit
    and p_edit."""
    cfg, p, hw = nominal(n, grade, joint_friction=joint_friction); hw = hw_edit(hw)
    if p_edit is not None:
        p = p_edit(p)
    model = from_nominal(n, grade, joint_friction=joint_friction)
    ref = load(n, grade, variant_root(joint_friction), model=model).reference(start, target)
    d = design(n, grade, ref, hw=hw, p=p)
    if d_edit is not None:
        d = d_edit(d)
    policy = make_policy(n, grade, d, hw=hw, p=p)
    n_ticks = d.n_ticks + int(round(extra_s / ref.control_dt))
    tr, _, _ = rollout(cfg, p, hw, reset(cfg, jax.random.key(0), start), policy, init_state(d), n_ticks)
    return ref, d, tr


run_low = functools.partial(run, joint_friction=LOW_JOINT_FRICTION)   # the low-joint-friction variant


def test_design_tables():
    ref, d, _ = run(1, "mid", (0,), (1,), extra_s=0.0); K = d.n_ticks
    assert K == len(ref.f) and d.delay == 2
    assert d.z_ref.shape == (K + 1, 5) and d.u_ff.shape == (K + 1,) and d.K_fb.shape == (K + 1, 5) and d.L.shape == (K + 1, 5, 2)
    assert jnp.allclose(d.z_ref[:, :4], ref.x) and d.u_ff[K] == 0 and d.z_ref[K, 4] == 0
    # the feedforward takes the model's applied force from fa[k] to fa[k+1] in one tick wherever it is not clipped
    cfg, p, hw = nominal(1, "mid"); hw = quiet(hw)
    nxt = jax.vmap(lambda z, u: tick(cfg, p, hw, z, u))(d.z_ref[:K], d.u_ff[:K])
    free = np.asarray(jnp.abs(d.u_ff[:K]) < hw.f_max)
    assert free.sum() > 0.9 * K and np.abs(np.asarray(nxt[:, -1] - d.z_ref[1:, -1]))[free].max() < 1e-12
    # row K is the steady design at the target with the hold's angle scale; the last gain along the
    # reference is close to the steady gain of the tracking cost (no jump in the recursion's end condition)
    A_T, B_T = (np.asarray(M) for M in linearize_tick(cfg, p, hw, d.z_ref[K], 0.0))
    Q, R = cost(1, float(hw.f_max))
    W, V = noise(1, float(hw.f_max), cfg.control_dt, float(hw.cart_res), float(hw.enc_res))
    C = np.asarray(measure_matrix(1))
    K_T, L_T, _ = steady(A_T, B_T, C, Q, R, W, V)
    K_hold, _, _ = steady(A_T, B_T, C, cost(1, float(hw.f_max), hold=True)[0], R, W, V)
    assert np.allclose(d.K_fb[K], K_hold, rtol=1e-12, atol=0) and np.allclose(d.L[K], L_T, rtol=1e-12, atol=0)
    assert np.abs(np.asarray(d.K_fb[K - 1]) - K_T).max() < 0.05 * np.abs(K_T).max()
    assert abs(K_hold[1]) > 2 * abs(K_T[1])                          # the hold is stiffer in the angle


def test_policy_refuses_a_design_for_another_delay():
    cfg, p, hw = nominal(1, "mid"); ref = load(1, "mid").reference((0,), (1,))
    d = design(1, "mid", ref)                                         # delay 2 ticks
    make_policy(1, "mid", d)
    with pytest.raises(ValueError, match="delay"):
        make_policy(1, "mid", d, hw=hw._replace(delay_steps=jnp.int32(0)))
    with pytest.raises(ValueError, match="delay"):
        make_policy(1, "mid", d._replace(delay=1))


@pytest.mark.parametrize("start, target", [((0,), (1,)), ((1,), (0,))])
def test_one_link_tracks_and_holds(start, target):
    ref, d, tr = run(1, "mid", start, target); K = d.n_ticks
    err = jnp.abs(tr.x[: K + 1, :2] - ref.x[:, :2])
    assert not tr.failed.any() and err.max() < 0.05
    assert jnp.abs(tr.x[-1000:, 1] - ref.x[-1, 1]).max() < jnp.radians(1.0) and jnp.abs(tr.x[-1000:, 0]).max() < 0.02
    assert jnp.abs(tr.cmd).max() <= nominal(1, "mid")[2].f_max


def test_feedforward_alone_does_not_hold_upright():      # feedback is doing the work
    off = lambda d: d._replace(K_fb=d.K_fb * 0)
    ref, d, tr = run(1, "mid", (0,), (1,), d_edit=off)
    assert tr.failed.any() or jnp.abs(tr.x[-1, 1] - ref.x[-1, 1]) > jnp.radians(20)


def test_zero_delay_grade_works():                       # Review Focus 3
    zero = lambda hw: quiet(hw)._replace(delay_steps=jnp.int32(0))
    ref, d, tr = run(1, "lab", (0,), (1,), hw_edit=zero)   # design built for the edited hw: delay 0
    p = nominal(1, "lab")[1]; tail = int(round(2.0 / ref.control_dt))
    dead = (p.mu_joint / (p.m * G * p.c))[0]               # joint friction alone holds the pole this far off (0.023 rad)
    assert d.delay == 0 and not tr.failed.any()
    assert jnp.abs(tr.x[-tail:, 1] - ref.x[-1, 1]).max() <= 2 * dead


def test_estimate_follows_the_true_state():
    cfg, p, hw = nominal(2, "mid"); hw = quiet(hw); ref = load(2, "mid").reference((0, 0), (1, 1))
    d = design(2, "mid", ref); policy = make_policy(2, "mid", d); m = d.delay
    worst = lambda acc, t, s, ps, cmd: jnp.maximum(acc, jnp.abs(ps.z[:6] - s.x))
    acc, _, _ = rollout_reduce(cfg, p, hw, reset(cfg, jax.random.key(0), (0, 0)), policy, init_state(d),
                               d.n_ticks + 2000, jnp.zeros(6), worst)
    assert acc[:3].max() < 5e-3 and acc[3:].max() < 0.3


@pytest.mark.slow
def test_three_links_track_and_hold_with_low_joint_friction():
    ref, d, tr = run_low(3, "lab", (0, 0, 0), (1, 1, 1), extra_s=10.0)
    hold = jnp.abs(tr.x[-20000:, 1:4] - ref.x[-1, 1:4])
    assert not tr.failed.any() and hold.max() < jnp.radians(2.0) and jnp.abs(tr.x[-20000:, 0]).max() < 0.1


def test_two_links_hold_with_low_joint_friction():
    ref, d, tr = run_low(2, "mid", (0, 0), (1, 1), extra_s=5.0)
    assert not tr.failed.any() and jnp.abs(tr.x[-2000:, 1:3] - ref.x[-1, 1:3]).max() < jnp.radians(1.0)


def _hold_with_offset(integral, offsets_known, deg=0.2, seconds=12.0):
    """Two links held at all-up on `mid` (low joint friction) with the last encoder reading `deg` too high:
    (plant failed, cart position at the end, largest link error over the last 2 s)."""
    cfg, p, hw = nominal(2, "mid", joint_friction=LOW_JOINT_FRICTION); hw = quiet(hw)
    off = jnp.zeros(2).at[1].set(jnp.radians(deg))
    ref = load(2, "mid", variant_root(LOW_JOINT_FRICTION),
               model=from_nominal(2, "mid", joint_friction=LOW_JOINT_FRICTION)).reference((1, 1), (1, 1))
    d = design(2, "mid", ref, hw=hw, p=p, integral=integral, offsets=off if offsets_known else None)
    policy = make_policy(2, "mid", d, hw=hw, p=p)
    ticks = round(seconds / cfg.control_dt)
    tr, _, _ = rollout(cfg, p, hw._replace(enc_offset=off), reset(cfg, jax.random.key(0), (1, 1)), policy,
                       init_state(d), ticks)
    tail = tr.x[-round(2.0 / cfg.control_dt):]
    return bool(tr.failed.any()), float(tr.x[-1, 0]), float(jnp.abs(tail[:, 1:3] - ref.x[-1, 1:3]).max())


def test_hold_without_an_integral_state_parks_the_cart_off_centre():
    # the mechanism the integral state is for: the hold balances the links around the cart position that
    # cancels a constant encoder error
    failed, x_end, err = _hold_with_offset(integral=False, offsets_known=False)
    assert not failed and abs(x_end) > 0.05 and err < jnp.radians(2.0)


def test_integral_state_brings_the_cart_back():
    failed, x_end, err = _hold_with_offset(integral=True, offsets_known=False)
    assert not failed and abs(x_end) < 0.025 and err < jnp.radians(2.0)       # measured 0.014 m; 0.254 m without


def test_known_offsets_are_removed_from_the_readings():
    failed, x_end, err = _hold_with_offset(integral=False, offsets_known=True)
    assert not failed and abs(x_end) < 0.01 and err < jnp.radians(2.0)


def test_design_without_options_is_the_earlier_design():
    cfg, p, hw = nominal(1, "mid")
    ref = load(1, "mid", variant_root(), model=from_nominal(1, "mid")).reference((0,), (1,))
    d, di = design(1, "mid", ref), design(1, "mid", ref, integral=True)
    assert d.k_int == 0.0 and d.offsets is None and di.k_int != 0.0
    assert np.array_equal(d.K_fb[:-1], di.K_fb[:-1]) and not np.array_equal(d.K_fb[-1], di.K_fb[-1])   # only the hold row
