import functools

import numpy as np
import pytest

import npend  # noqa: F401  (enables float64)
from npend.control.trackability import closed_loop_window_growth, feedback_demand, trackability
from npend.control.tracker import design
from npend.params import LOW_JOINT_FRICTION, nominal, variant_root
from npend.planner.library import load
from npend.planner.model import from_nominal

pytestmark = pytest.mark.usefixtures("on_cpu")


@functools.cache
def _design(n, grade, start, target, joint_friction=1.0):
    """(design, hw) of the committed reference start -> target of the variant, on its nominal parameters."""
    _, p, hw = nominal(n, grade, joint_friction=joint_friction)
    lib = load(n, grade, variant_root(joint_friction), model=from_nominal(n, grade, joint_friction=joint_friction))
    return design(n, grade, lib.reference(start, target), hw=hw, p=p), hw, p


def test_feedback_demand_of_the_low_friction_three_link_case():
    # 0.948 is the figure of docs/reports/stage-3a/measurements.md (Task 5) and the motion-variety study (motion 0 of case L)
    d, hw, _ = _design(3, "lab", (0, 1, 0), (1, 0, 1), LOW_JOINT_FRICTION)
    assert feedback_demand(d, float(hw.f_max)) == pytest.approx(0.948, abs=0.002)


def test_window_growth_of_the_low_friction_three_link_case():
    # 4.216 is the study's value for the same motion (predict_L.json, motion 0: 4.21623); pins the
    # error scaling, the 0.25 s window and the stride
    d, hw, p = _design(3, "lab", (0, 1, 0), (1, 0, 1), LOW_JOINT_FRICTION)
    assert closed_loop_window_growth(3, "lab", d, hw=hw, p=p) == pytest.approx(4.216, abs=0.005)


def test_indicators_are_finite_and_positive_for_one_link():
    _, p, hw = nominal(1, "mid")
    t = trackability(1, "mid", load(1, "mid").reference((0,), (1,)), hw=hw, p=p)
    assert set(t) == {"feedback_demand", "closed_loop_window_growth"}
    assert all(np.isfinite(v) and v > 0 for v in t.values()), t


def test_a_hold_grows_no_more_than_the_swing_up():
    hold, hw, p = _design(1, "mid", (1,), (1,))
    swing, _, _ = _design(1, "mid", (0,), (1,))
    assert closed_loop_window_growth(1, "mid", hold, hw=hw, p=p) <= closed_loop_window_growth(1, "mid", swing, hw=hw, p=p)


def test_feedback_demand_scales_with_the_gains():
    d, hw, _ = _design(1, "mid", (0,), (1,))
    f_max = float(hw.f_max)
    assert feedback_demand(d._replace(K_fb=d.K_fb * 3.0), f_max) == pytest.approx(3.0 * feedback_demand(d, f_max), rel=1e-12)
