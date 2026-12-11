"""The low-friction three-link `lab` libraries of docs/reports/method-search/trackable-library.md."""

import json
from pathlib import Path

import pytest

import npend  # noqa: F401  (enables float64)
from npend.control.evaluate import controller_settings
from npend.params import LOW_JOINT_FRICTION
from npend.planner.library import load
from npend.planner.model import from_nominal
from npend.planner.route import best_routes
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


# The measured rates of four selected motions and routes, once floors here, are in docs/reports/recorded-measurements.md.
