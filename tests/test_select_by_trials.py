import importlib.util
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("on_cpu")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "select_by_trials.py"


@pytest.fixture
def select_by_trials(monkeypatch):
    for name in ("JAX_PLATFORMS", "OMP_NUM_THREADS", "XLA_FLAGS"):      # the script sets them; restored after the test
        monkeypatch.setenv(name, os.environ.get(name, ""))
    spec = importlib.util.spec_from_file_location("select_by_trials", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _c(rate, growth, demand):
    return {"rate": rate, "closed_loop_window_growth": growth, "feedback_demand": demand}


def test_choose_takes_the_highest_rate_then_the_indicators(select_by_trials):
    choose = select_by_trials.choose
    assert choose([]) is None
    assert choose([_c(0.90, 1.0, 0.1), _c(0.95, 9.0, 9.0), _c(0.60, 0.5, 0.0)]) == 1    # the rate decides
    assert choose([_c(0.95, 4.0, 0.1), _c(0.95, 3.0, 2.0)]) == 1                        # a tie: smaller growth
    assert choose([_c(0.95, 3.0, 0.9), _c(0.95, 3.0, 0.4)]) == 1                        # then smaller demand


def test_choose_breaks_a_tie_against_an_indicator_that_is_not_finite(select_by_trials):
    choose = select_by_trials.choose
    nan = float("nan")
    assert choose([_c(1.0, nan, 0.1), _c(1.0, 5.0, 1.0)]) == 1
    assert choose([_c(1.0, None, 0.1), _c(1.0, 5.0, 1.0)]) == 1
    assert choose([_c(1.0, nan, nan), _c(0.5, 1.0, 1.0)]) == 0                          # the rate still comes first
