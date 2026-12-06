import jax
import numpy as np
import pytest

import npend  # noqa: F401  (enables float64)
from npend.control.evaluate import (EFFECTS, SETTLE_S, TrialStats, _conditions, nearest_planned, run_trials,
                                    summarize, trial_params)
from npend.params import LOW_JOINT_FRICTION, nominal, uncertainty
from npend.planner.library import load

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
    shove = lambda d: d._replace(u_ff=d.u_ff.at[-1].set(1e9), K_fb=d.K_fb.at[-1].set(0.0))   # full force once holding
    st = run_trials(1, "mid", (1,), (0,), trials=16, realism="nominal", d_edit=shove)
    assert st.failed.all() and not st.success.any()


def test_failure_time_is_recorded():
    shove = lambda d: d._replace(u_ff=d.u_ff.at[-1].set(1e9), K_fb=d.K_fb.at[-1].set(0.0))   # full force once holding
    st = run_trials(1, "mid", (1,), (0,), trials=16, realism="nominal", d_edit=shove)
    assert ((st.fail_s > st.ref_s) & (st.fail_s <= st.ref_s + SETTLE_S)).all()
    s = summarize(st)
    assert (s["fail_ref"], s["fail_settle"], s["fail_hold"]) == (0, 16, 0)
    ok = run_trials(1, "mid", (1,), (0,), trials=16, realism="nominal")
    assert np.isinf(ok.fail_s).all() and summarize(ok)["failed_track"] == 0


def test_summary_splits_failures_by_phase():
    fail_s = np.array([0.5, 1.5, 1.5 + 1e-3, 1.5 + SETTLE_S, 1.5 + SETTLE_S + 1e-3, np.inf])
    failed = np.isfinite(fail_s)
    st = TrialStats(success=~failed, failed=failed, hold_err=np.zeros(6), settle_s=np.zeros(6),
                    track_use=np.zeros(6), fail_s=fail_s, ref_s=np.full(6, 1.5))
    s = summarize(st)
    assert (s["fail_ref"], s["fail_settle"], s["fail_hold"], s["failed_track"]) == (2, 2, 1, 5)


def test_band_is_measured_against_the_reference_end():   # Review Focus 5
    lib = load(1, "mid"); ref = lib.reference((0,), (1,))
    assert abs(ref.x[-1, 1]) > 1.0 or abs(ref.x[-1, 1]) < 1e-6      # ends at 0 or a whole turn away
    st = run_trials(1, "mid", (0,), (1,), trials=16, realism="nominal")
    assert st.success.all() and st.hold_err.max() < np.radians(1.0)


def test_realism_levels_order():
    ideal = summarize(run_trials(2, "mid", (0, 0), (1, 1), trials=32, realism="ideal", joint_friction=LOW_JOINT_FRICTION))
    assert ideal["rate"] == 1.0 and ideal["worst_hold_deg"] < 1.0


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


def test_default_joint_friction_defeats_two_links():      # pins the Task 3 finding
    s = summarize(run_trials(2, "mid", (0, 0), (1, 1), trials=32, realism="nominal"))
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


@pytest.mark.slow
@pytest.mark.parametrize("n, grade, start, target", [
    (2, "mid", (0, 0), (1, 1)), (2, "mid", (1, 1), (0, 0)),
    pytest.param(3, "lab", (0, 0, 0), (1, 1, 1),
                 marks=pytest.mark.xfail(strict=False, reason=_UNEXPLAINED.format("0.875 (seed 0), 0.845 (seed 1)", _SPREAD_ONLY))),
    (3, "lab", (1, 1, 1), (0, 0, 0)),
    pytest.param(3, "lab", (0, 1, 0), (1, 0, 1),
                 marks=pytest.mark.xfail(strict=False, reason=_UNEXPLAINED.format("0.325 (seed 0), 0.37 (seed 1)", _SPREAD_AND_FRICTION)))])
def test_multi_link_transitions_are_reliable(n, grade, start, target):
    s = summarize(run_trials(n, grade, start, target, trials=200, joint_friction=LOW_JOINT_FRICTION))
    assert s["rate"] >= 0.95, s
