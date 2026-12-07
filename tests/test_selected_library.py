"""The low-friction three-link `lab` libraries of docs/reports/method-search/trackable-library.md."""

import json
from pathlib import Path

import pytest

import npend  # noqa: F401  (enables float64)
from npend.control.evaluate import controller_settings, run_reference_trials, summarize
from npend.params import LOW_JOINT_FRICTION
from npend.planner.library import load
from npend.planner.model import from_nominal
from npend.planner.route import best_routes, join
from npend.planner.verify import check

pytestmark = pytest.mark.usefixtures("on_cpu")

DATA = Path(__file__).resolve().parents[1] / "data"
TRACKABLE, SELECTED = DATA / "references_jf0.02_trackable", DATA / "references_jf0.02_selected_adaptive"


def _rates():
    group = json.loads((SELECTED / "selected_candidates.json").read_text())["n3_lab"]
    rate = {}
    for tid, t in group["transitions"].items():
        start, target = (tuple(int(c) for c in part) for part in tid.split("_"))
        rate[(start, target)] = t["candidates"][t["chosen"]]["rate"]
    return group, rate


def test_selected_library_matches_the_committed_controller():
    group, rate = _rates()
    assert group["tracker"] == "adaptive" and group["controller"] == controller_settings("adaptive")
    assert len(rate) == 56
    routes = best_routes(rate)
    assert len(routes) == 56 and sum(len(path) > 2 for path in routes.values()) == 23
    assert routes[((1, 0, 1), (1, 1, 1))] == ((1, 0, 1), (0, 0, 0), (1, 1, 1))


@pytest.mark.slow
@pytest.mark.parametrize("root", [TRACKABLE, SELECTED], ids=["trackable", "selected"])
def test_library_loads_and_every_motion_verifies(root):
    model = from_nominal(3, "lab", joint_friction=LOW_JOINT_FRICTION)
    lib = load(3, "lab", str(root), model=model)
    planned = {k: r for k, r in lib.results.items() if r.status == "planned"}
    assert len(planned) == 56
    for (s, g), r in planned.items():
        assert check(model, r.knots).ok, (s, g)


# Measured: 200 `full` trials on seed 1 with the damping-estimating tracker; the floor is five points under it.
# `before` is the stored motion with the classical tracker and the hold scale of the time (200 trials, seed 3).
FLOORS = [
    # route, measured, floor, before
    ("000>011", 0.970, 0.92, 0.005),
    ("010>001", 1.000, 0.95, 0.120),
    ("010>101", 1.000, 0.95, 0.380),
    ("101>000>111", 0.985, 0.935, 0.180),      # the best direct motion reaches 0.19
]


@pytest.mark.slow
@pytest.mark.parametrize("route, measured, floor, before", FLOORS)
def test_selected_motions_and_routes_do_not_regress(route, measured, floor, before):
    path = [tuple(int(c) for c in name) for name in route.split(">")]
    lib = load(3, "lab", str(SELECTED), model=from_nominal(3, "lab", joint_friction=LOW_JOINT_FRICTION))
    ref = join([lib.reference(a, b) for a, b in zip(path, path[1:])])
    s = summarize(run_reference_trials(3, "lab", ref, trials=200, seed=1, joint_friction=LOW_JOINT_FRICTION,
                                       tracker="adaptive"))
    assert s["rate"] >= floor, (route, measured, s)
