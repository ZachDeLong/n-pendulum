import importlib.util
import os
from pathlib import Path

import pytest

from npend.control import lqg
from npend.planner.model import from_nominal
from npend.planner.search import fingerprint

pytestmark = pytest.mark.usefixtures("on_cpu")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plan_trackable.py"


@pytest.fixture
def plan_trackable(monkeypatch):
    for name in ("JAX_PLATFORMS", "OMP_NUM_THREADS", "XLA_FLAGS"):      # the script sets them; restored after the test
        monkeypatch.setenv(name, os.environ.get(name, ""))
    spec = importlib.util.spec_from_file_location("plan_trackable", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _c(growth, demand):
    return {"closed_loop_window_growth": growth, "feedback_demand": demand}


def test_choose_takes_the_smallest_growth_then_the_smaller_demand(plan_trackable):
    choose = plan_trackable.choose
    assert choose([]) is None
    assert choose([_c(4.2, 0.1), _c(3.0, 2.0), _c(3.5, 0.2)]) == 1          # growth decides, not demand
    assert choose([_c(3.0, 0.9), _c(3.0, 0.4)]) == 1                        # a tie goes to the smaller demand


def test_choose_never_prefers_an_indicator_that_is_not_finite(plan_trackable):
    choose = plan_trackable.choose
    nan, inf = float("nan"), float("inf")
    assert choose([_c(nan, 0.1), _c(5.0, 1.0)]) == 1                        # a NaN first in the list (the stored motion)
    assert choose([_c(5.0, 1.0), _c(1.0, nan), _c(-inf, 0.1)]) == 0
    assert choose([_c(nan, nan)]) == 0                                      # nothing else to choose


def test_run_fingerprint_keeps_the_planners_keys_and_follows_the_tracker(plan_trackable, monkeypatch):
    model = from_nominal(1, "mid")
    base, fp = fingerprint(model), plan_trackable.run_fingerprint(model)
    assert all(fp[k] == v for k, v in base.items() if not isinstance(v, (tuple, list, dict)))
    assert fp["WINDOW_S"] == base["WINDOW_S"] != fp["TRACK_WINDOW_S"]       # the check's window is not overwritten
    monkeypatch.setattr(lqg, "R_FORCE", lqg.R_FORCE * 2)                    # a retuned tracker: stale indicators
    assert plan_trackable.run_fingerprint(model) != fp
