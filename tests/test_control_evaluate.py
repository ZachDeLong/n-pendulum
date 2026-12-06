import numpy as np

import npend  # noqa: F401  (enables float64)
from npend.control.evaluate import run_trials, summarize
from npend.params import LOW_JOINT_FRICTION
from npend.planner.library import load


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


def test_band_is_measured_against_the_reference_end():   # Review Focus 5
    lib = load(1, "mid"); ref = lib.reference((0,), (1,))
    assert abs(ref.x[-1, 1]) > 1.0 or abs(ref.x[-1, 1]) < 1e-6      # ends at 0 or a whole turn away
    st = run_trials(1, "mid", (0,), (1,), trials=16, realism="nominal")
    assert st.success.all() and st.hold_err.max() < np.radians(1.0)


def test_realism_levels_order():
    ideal = summarize(run_trials(2, "mid", (0, 0), (1, 1), trials=32, realism="ideal", joint_friction=LOW_JOINT_FRICTION))
    assert ideal["rate"] == 1.0 and ideal["worst_hold_deg"] < 1.0


def test_default_joint_friction_defeats_two_links():      # pins the Task 3 finding
    s = summarize(run_trials(2, "mid", (0, 0), (1, 1), trials=32, realism="nominal"))
    assert s["rate"] < 0.5
