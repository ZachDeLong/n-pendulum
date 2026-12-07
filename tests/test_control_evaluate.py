import functools
import shutil

import jax
import numpy as np
import pytest

import npend  # noqa: F401  (enables float64)
from npend.control.evaluate import (BAND, EFFECTS, HOLD_S, SETTLE_S, TRACKERS, TrialStats, _conditions,
                                    controller_settings, deterministic, nearest_planned, run_reference_trials,
                                    run_reference_trials_from,
                                    run_trials, summarize, trial_params, trial_setup)
from npend.control.tracker import init_state, make_policy
from npend.env import reset, rollout_reduce
from npend.params import DESIGN_B, LOW_JOINT_FRICTION, nominal, uncertainty
from npend.planner.library import load
from npend.planner.model import from_nominal

pytestmark = pytest.mark.usefixtures("on_cpu")


def test_one_link_is_reliable_on_mid():
    for start, target in [((0,), (1,)), ((1,), (0,))]:
        s = summarize(run_trials(1, "mid", start, target, trials=200))
        assert s["rate"] >= 0.95 and s["n"] == 200 and s["median_settle_s"] < 2.0


def test_trials_are_actually_randomized():
    st = run_trials(1, "hobby", (0,), (1,), trials=64, seed=3)
    assert np.unique(np.round(st.hold_err, 9)).size > 32 and np.unique(st.track_use).size > 32


def test_weak_feedback_is_scored_as_failure():
    weak = lambda d: d._replace(K_fb=d.K_fb * 0.0)
    s = summarize(run_trials(1, "mid", (0,), (1,), trials=64, d_edit=weak))
    assert s["rate"] < 0.2 and s["failed_track"] + s["failed_band"] == 64 - round(s["rate"] * 64)


def test_frozen_failure_is_not_a_success():              # Review Focus 4
    # Once holding, a small constant push (0.8 N against 0.5 N of cart Coulomb friction) walks the cart off the
    # track at about 0.3 m/s while the link hangs within a degree of the target: the plant fails inside the hold
    # window and the frozen state stays inside the band, so only the `~failed` gate makes this a failure.
    walk = lambda d: d._replace(u_ff=d.u_ff.at[-1].set(0.8), K_fb=d.K_fb.at[-1].set(0.0))
    st = run_trials(1, "mid", (1,), (0,), trials=1, realism="nominal", d_edit=walk)
    assert st.failed.all() and (st.fail_s > st.ref_s + SETTLE_S).all() and (st.hold_err <= BAND).all()
    assert not st.success.any()


def test_failure_time_is_recorded():
    shove = lambda d: d._replace(u_ff=d.u_ff.at[-1].set(1e9), K_fb=d.K_fb.at[-1].set(0.0))   # full force once holding
    st = run_trials(1, "mid", (1,), (0,), trials=1, realism="nominal", d_edit=shove)   # deterministic: one run
    assert ((st.fail_s > st.ref_s) & (st.fail_s <= st.ref_s + SETTLE_S)).all()
    s = summarize(st)
    assert (s["fail_ref"], s["fail_settle"], s["fail_hold"]) == (0, 1, 0)
    ok = run_trials(1, "mid", (1,), (0,), trials=1, realism="nominal")
    assert np.isinf(ok.fail_s).all() and summarize(ok)["failed_track"] == 0


def _stats(success, failed, hold_err, fail_s=None, **cart):
    k = len(success)
    cart = {f: np.asarray(cart.get(f, np.zeros(k)), dtype=float) for f in ("hold_cart", "end_cart", "end_cart_speed")}
    return TrialStats(success=np.asarray(success), failed=np.asarray(failed), hold_err=np.asarray(hold_err, dtype=float),
                      settle_s=np.zeros(k), track_use=np.zeros(k),
                      fail_s=np.full(k, np.inf) if fail_s is None else fail_s, ref_s=np.full(k, 1.5), **cart)


def test_summary_splits_failures_by_phase():
    fail_s = np.array([0.5, 1.5, 1.5 + 1e-3, 1.5 + SETTLE_S, 1.5 + SETTLE_S + 1e-3, np.inf])
    failed = np.isfinite(fail_s)
    st = _stats(~failed, failed, np.zeros(6), fail_s=fail_s)
    s = summarize(st)
    assert (s["fail_ref"], s["fail_settle"], s["fail_hold"], s["failed_track"]) == (2, 2, 1, 5)


def test_summary_reports_cart_and_hunt_of_successful_trials():
    ok = np.array([True] * 11 + [False, False])                       # two trials that fail with large values
    failed = np.array([False] * 11 + [True, False])
    hold = np.radians(np.r_[np.arange(11.0), 80.0, 7.0])              # successes 0..10 deg: median 5, p90 9
    cart = np.r_[np.linspace(0.0, 0.2, 11), 0.75, 0.5]
    s = summarize(_stats(ok, failed, hold, hold_cart=cart, end_cart=-cart / 2, end_cart_speed=np.r_[np.zeros(10), -0.3, 3, 3]))
    assert s["hold_err_median_deg"] == pytest.approx(5.0) and s["hold_err_p90_deg"] == pytest.approx(9.0)
    assert s["hold_cart_median_m"] == pytest.approx(0.1) and s["hold_cart_max_m"] == pytest.approx(0.2)
    assert s["end_cart_median_m"] == pytest.approx(0.05) and s["end_cart_max_m"] == pytest.approx(0.1)
    assert s["end_speed_median_mps"] == pytest.approx(0.0) and s["end_speed_max_mps"] == pytest.approx(0.3)
    none = summarize(_stats([False], [True], [1.0], hold_cart=[0.7]))
    assert all(np.isnan(none[k]) for k in ("hold_err_median_deg", "hold_err_p90_deg", "hold_cart_median_m", "hold_cart_max_m",
                                           "end_cart_median_m", "end_cart_max_m", "end_speed_median_mps", "end_speed_max_mps"))


def test_trials_record_the_cart_in_the_hold_and_at_the_end():
    n, grade, start, target = 1, "mid", (0,), (1,)
    st = run_trials(n, grade, start, target, trials=1, seed=4)       # full realism: the cart wanders a little
    cfg, p, hw, ref, d = trial_setup(n, grade, start, target)
    key = jax.random.split(jax.random.key(4), 1)[0]
    p_i, hw_i = trial_params("full", key, p, hw, uncertainty(grade))
    S, H = round(SETTLE_S / cfg.control_dt), round(HOLD_S / cfg.control_dt); T = d.n_ticks + S + H
    # Record the cart after every tick of the same rollout.  (A stored `rollout` of this trial is not a fit
    # reference: its last-bit differences from `rollout_reduce` grow in the hold to 2 mm by the end.)
    record = lambda acc, t, s, ps, cmd: (acc[0].at[t].set(s.x[0]), acc[1].at[t].set(s.x[n + 1]))
    policy = make_policy(n, grade, d, hw=hw, p=p)
    run = lambda k: rollout_reduce(cfg, p_i, hw_i, reset(cfg, k, start), policy, init_state(d), T,
                                   (np.zeros(T), np.zeros(T)), record)
    (x, v), _, _ = jax.jit(run)(key)
    x, v = np.asarray(x), np.asarray(v)                               # x[t]: cart position after tick t
    assert not st.failed[0] and st.hold_cart[0] > 1e-3
    assert np.abs(x[d.n_ticks + S:]).max() < np.abs(x).max()          # the window peak is not the trial's peak
    assert np.isclose(st.hold_cart[0], np.abs(x[d.n_ticks + S:]).max(), rtol=0, atol=1e-12)
    assert np.isclose(st.end_cart[0], x[-1], rtol=0, atol=1e-12) and np.isclose(st.end_cart_speed[0], v[-1], rtol=0, atol=1e-12)


def test_band_is_measured_against_the_reference_end():   # Review Focus 5
    lib = load(1, "mid"); ref = lib.reference((0,), (1,))
    assert abs(ref.x[-1, 1]) > 1.0 or abs(ref.x[-1, 1]) < 1e-6      # ends at 0 or a whole turn away
    st = run_trials(1, "mid", (0,), (1,), trials=1, realism="nominal")   # deterministic: one run
    assert st.success.all() and st.hold_err.max() < np.radians(1.5)     # measured 1.11 deg (0.51 before Q_ANGLE_HOLD)


def test_realism_levels_order():
    ideal = summarize(run_trials(2, "mid", (0, 0), (1, 1), trials=1, realism="ideal", joint_friction=LOW_JOINT_FRICTION))
    assert ideal["rate"] == 1.0 and ideal["worst_hold_deg"] < 1.0


@pytest.mark.parametrize("n, grade, level, same", [
    (1, "mid", "ideal", True), (1, "mid", "nominal", True), (3, "lab", "nominal+jitter", True),   # lab has no jitter
    (1, "mid", "nominal+jitter", False), (1, "mid", "nominal+pushes", False), (1, "mid", "nominal+offsets", False),
    (1, "mid", "full", False)])
def test_deterministic_levels(n, grade, level, same):
    assert deterministic(grade, level) == same
    if n == 1:
        st = run_trials(n, grade, (0,), (1,), trials=4, seed=3, realism=level)
        assert (np.unique(st.hold_err).size == 1) == same


# fields each single-effect level takes from elsewhere than "nominal": the grade's hardware or the "full" draw
_CHANGED = {"pushes": ("hw", "grade", {"push_rate"}), "jitter": ("hw", "grade", {"jitter_steps"}),
            "offsets": ("hw", "draw", {"enc_offset"}),
            "spread": ("p", "draw", {"m_cart", "m", "l", "c", "J"}),
            "friction": ("p", "draw", {"b_joint", "mu_joint", "b_cart", "mu_cart"})}


@pytest.mark.parametrize("effect", EFFECTS)
def test_single_effect_level_changes_only_its_effect(effect):
    n, grade, jf, frac = 3, "mid", LOW_JOINT_FRICTION, uncertainty("mid")    # mid: its jitter is not zero
    key = jax.random.split(jax.random.key(7), 5)[2]
    _, p_grade, hw_grade = nominal(n, grade, joint_friction=jf)
    _, p_nom, hw_nom = _conditions(n, grade, jf, "nominal")
    p_draw, hw_draw = trial_params("full", key, *_conditions(n, grade, jf, "full")[1:], frac)
    p_i, hw_i = trial_params(f"nominal+{effect}", key, *_conditions(n, grade, jf, f"nominal+{effect}")[1:], frac)

    which, source, fields = _CHANGED[effect]
    src = {("p", "grade"): p_grade, ("p", "draw"): p_draw, ("hw", "grade"): hw_grade, ("hw", "draw"): hw_draw}
    for kind, got, base in (("p", p_i, p_nom), ("hw", hw_i, hw_nom)):
        differs = set()
        for f in got._fields:
            want = getattr(src[kind, source], f) if kind == which and f in fields else getattr(base, f)
            assert np.array_equal(np.asarray(getattr(got, f)), np.asarray(want)), (effect, f)
            if not np.array_equal(np.asarray(getattr(got, f)), np.asarray(getattr(base, f))):
                differs.add(f)
        assert differs == (fields if kind == which else set()), (effect, kind, differs)


def test_unknown_realism_level_raises():
    with pytest.raises(ValueError, match="unknown realism"):
        run_trials(1, "mid", (0,), (1,), trials=2, realism="nominal+wind")
    p, hw = _conditions(1, "mid")[1:]
    with pytest.raises(ValueError, match="unknown realism"):
        trial_params("spread", jax.random.key(0), p, hw, 0.05)


def test_nearest_planned_variant():
    assert [nearest_planned(v) for v in (0.02, 0.05, 0.1, 1.0, 2.0)] == [LOW_JOINT_FRICTION] * 3 + [1.0, 1.0]
    assert [nearest_planned(v, last_tip_mass=0.0) for v in (0.25, 0.3)] == [LOW_JOINT_FRICTION, LOW_JOINT_FRICTION]
    assert [nearest_planned(v, last_tip_mass=0.3) for v in (0.02, 0.3, 1.0)] == [0.3] * 3   # only design B has 0.3 kg
    with pytest.raises(ValueError, match="last_tip_mass 0.5"):
        nearest_planned(0.3, last_tip_mass=0.5)


def test_default_trial_setup_is_unchanged_by_the_tip_mass_argument():
    a = trial_setup(1, "mid", (0,), (1,))
    b = trial_setup(1, "mid", (0,), (1,), last_tip_mass=0.0)
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    sa, sb = (run_trials(1, "mid", (0,), (1,), trials=1, seed=2, **k) for k in ({}, dict(last_tip_mass=0.0)))
    assert all(np.array_equal(x, y) for x, y in zip(sa, sb))


def test_library_root_reads_the_references_from_there(tmp_path):
    shutil.copy("data/references/n1_mid.npz", tmp_path / "n1_mid.npz")
    a = run_trials(1, "mid", (0,), (1,), trials=4, seed=2)
    b = run_trials(1, "mid", (0,), (1,), trials=4, seed=2, library_root=str(tmp_path))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    with pytest.raises(FileNotFoundError):
        run_trials(1, "mid", (0,), (1,), trials=4, seed=2, library_root=str(tmp_path / "missing"))


def test_default_joint_friction_defeats_two_links():      # pins the Task 3 finding
    # nominal is deterministic, so this is one run; measured in the final fix wave: hold error 11.98 deg with the
    # committed Tunables (7.01 deg with the original ones), outside the 5 deg band, plant not failed
    s = summarize(run_trials(2, "mid", (0, 0), (1, 1), trials=1, realism="nominal"))
    assert s["rate"] < 0.5


# Task 5 measurement (seed 0, 200 trials; README "Classical tracker"): with the committed Tunables, 000 to 111
# reaches 0.895 at nominal+spread and 1.000 at nominal+friction (only spread still breaks it); 010 to 101
# reaches 0.725 and 0.380 (both do).  The implementer's analysis of stored trajectories (not pinned by any
# test), made with the original Tunables, was that a link leaves the reference where the gains peak and the
# command saturates; with the committed Tunables a 0.01 rad link error asks for at most 0.79 and 0.95 of
# f_max, so that explanation is not established for them and the cause is unknown.  13 candidates varying
# R_FORCE, Q_CART, Q_CART_RATE, Q_ANGLE, Q_ANGLE_RATE and the observer noise (each within a factor of 10)
# were tried; none reached 0.95.  Keep the assertion; update the mark if a method gets there.
_UNEXPLAINED = "rate {} at full (Task 5): {}; cause not established, see the README"
_SPREAD_ONLY = "only nominal+spread (0.895) still breaks it, nominal+friction is 1.000"
_SPREAD_AND_FRICTION = "nominal+spread (0.725) and nominal+friction (0.380) both break it"


@functools.cache
def _low_friction_summary(n, grade, start, target):
    """summarize of 200 `full` trials, seed 0, joint friction LOW_JOINT_FRICTION; shared by the slow tests below."""
    return summarize(run_trials(n, grade, start, target, trials=200, joint_friction=LOW_JOINT_FRICTION))


def _below_target(rates, why):
    # strict: a pass (XPASS) fails the run, so reaching 0.95 is noticed; raises=AssertionError: a crash is not an xfail
    return pytest.mark.xfail(raises=AssertionError, strict=True, reason=_UNEXPLAINED.format(rates, why))


@pytest.mark.slow
@pytest.mark.parametrize("n, grade, start, target", [
    (2, "mid", (0, 0), (1, 1)), (2, "mid", (1, 1), (0, 0)),
    pytest.param(3, "lab", (0, 0, 0), (1, 1, 1), marks=_below_target("0.875 (seed 0), 0.845 (seed 1)", _SPREAD_ONLY)),
    (3, "lab", (1, 1, 1), (0, 0, 0)),
    pytest.param(3, "lab", (0, 1, 0), (1, 0, 1), marks=_below_target("0.325 (seed 0), 0.37 (seed 1)", _SPREAD_AND_FRICTION))])
def test_multi_link_transitions_are_reliable(n, grade, start, target):
    s = _low_friction_summary(n, grade, start, target)
    assert s["rate"] >= 0.95, s


@pytest.mark.slow
@pytest.mark.parametrize("start, target, floor", [((0, 0, 0), (1, 1, 1), 0.80), ((0, 1, 0), (1, 0, 1), 0.30)])
def test_three_link_rates_below_target_do_not_regress(start, target, floor):
    # Regression floors for the two cases the test above marks xfail.  Measured on seed 0, 200 trials: 0.875 and 0.325
    # (Task 5, re-measured in the final fix wave); with the original Tunables 0.600 and 0.190, below both floors.
    s = _low_friction_summary(3, "lab", start, target)
    assert s["rate"] >= floor, s


def test_design_b_trials_use_its_own_plant_and_library():
    cfg, p, hw, ref, d = trial_setup(3, "lab", (1, 1, 1), (0, 0, 0), realism="nominal", **DESIGN_B)
    assert np.isclose(float(p.m[-1]), 0.32) and np.allclose(np.asarray(p.mu_joint), 3e-4)
    want = load(3, "lab", "data/references_jf0.3_tip0.3", model=from_nominal(3, "lab", **DESIGN_B))
    assert np.array_equal(ref.x, want.reference((1, 1, 1), (0, 0, 0)).x)


# Task 7 (design B: joint friction 0.3, 0.3 kg tip on the last link; docs/reports/stage-3a/design-b.md).  Measured
# with the committed Tunables, `full`, 200 trials, seed 1: 000 to 111 0.185, 111 to 000 0.965, 010 to 101 0.995
# (seed 7: 0.170, 0.985, 0.995).  Floors are the seed-1 rate minus 0.05, rounded down to two decimals.
_DESIGN_B = [((0, 0, 0), (1, 1, 1)), ((1, 1, 1), (0, 0, 0)), ((0, 1, 0), (1, 0, 1))]


@pytest.mark.slow
@pytest.mark.parametrize("start, target", _DESIGN_B)
def test_design_b_three_links_succeed_on_the_nominal_plant(start, target):
    st = run_trials(3, "lab", start, target, trials=1, realism="nominal", **DESIGN_B)    # deterministic: one run
    assert st.success.all(), summarize(st)


@pytest.mark.slow
@pytest.mark.parametrize("start, target, floor", [(*_DESIGN_B[1], 0.91), (*_DESIGN_B[2], 0.94)])
def test_design_b_full_rates_do_not_regress(start, target, floor):
    s = summarize(run_trials(3, "lab", start, target, trials=200, seed=1, **DESIGN_B))
    assert s["rate"] >= floor, s


@pytest.mark.slow
def test_design_b_swing_up_mostly_fails_under_full_realism():
    # Pins a measured failure, not a goal: 000 to 111 on design B reaches 0.185 (seed 1) and 0.170 (seed 7) at
    # `full` with the committed controller; nominal+spread alone gives 0.375 and nominal+pushes 0.540 (seed 1).
    # If a controller is found that does better, update this test with the new measurement; do not delete it.
    s = summarize(run_trials(3, "lab", *_DESIGN_B[0], trials=200, seed=1, **DESIGN_B))
    assert s["rate"] < 0.5, s


def test_reference_trials_are_the_library_trials_for_the_library_reference():
    ref = load(1, "mid").reference((0,), (1,))
    a = run_trials(1, "mid", (0,), (1,), trials=16, seed=3)
    b = run_reference_trials(1, "mid", ref, trials=16, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    with pytest.raises(ValueError, match="control_dt"):
        run_reference_trials(1, "lab", ref, trials=2)


def test_trials_take_a_tracker():
    assert TRACKERS == ("classical", "adaptive", "known")
    ref = load(1, "mid").reference((0,), (1,))
    classical = run_reference_trials(1, "mid", ref, trials=16, seed=3)
    for tracker in ("adaptive", "known"):
        st = run_reference_trials(1, "mid", ref, trials=16, seed=3, tracker=tracker)
        assert st.success.shape == (16,) and st.success.mean() >= 0.9
        assert not np.array_equal(st.hold_err, classical.hold_err)             # another controller ran
    with pytest.raises(ValueError, match="unknown tracker"):
        run_reference_trials(1, "mid", ref, trials=2, tracker="bogus")
    assert controller_settings("classical").keys() < controller_settings("adaptive").keys()
    assert controller_settings("adaptive")["Q_ANGLE_HOLD"] == 0.01


def test_trials_from_a_given_state_continue_where_others_ended():
    ref = load(1, "mid").reference((0,), (1,))
    back = load(1, "mid").reference((1,), (0,))
    cfg, _, _ = _conditions(1, "mid")
    keys = jax.random.split(jax.random.key(3), 8)
    s0 = jax.vmap(lambda k: reset(cfg, k, (0,)))(keys)
    a, s_end = run_reference_trials_from(1, "mid", ref, keys, s0)
    b = run_reference_trials(1, "mid", ref, trials=8, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))                 # from rest it is the ordinary trial
    assert s_end.x.shape == (8, 4) and np.allclose(s_end.x[:, 0], a.end_cart)
    assert np.abs(np.asarray(s_end.x[:, 1]) - ref.x[-1, 1]).max() < BAND   # the link ended up
    c, s_end2 = run_reference_trials_from(1, "mid", back, keys, s_end._replace(x=s_end.x.at[:, 1].add(-ref.x[-1, 1])))
    assert c.success.mean() >= 0.75                                         # and comes down again from there
    assert not np.allclose(s_end2.x[:, 0], s_end.x[:, 0])
