import dataclasses
import itertools

import numpy as np
import pytest

from npend.params import nominal
from npend.planner.library import (Library, feasibility_markdown, load, mirror_reference, save,
                                   shift_to, stop_point)
from npend.planner.model import from_nominal
from npend.planner.search import Result, plan_transition
from npend.planner.verify import WINDOW_TOL_ANGLE, replay

pytestmark = pytest.mark.usefixtures("on_cpu")


@pytest.fixture(scope="module")
def lib1(tmp_path_factory, on_cpu):
    m = from_nominal(1, "hobby")
    results = [plan_transition(m, (a,), (b,)) for a in (0, 1) for b in (0, 1)]
    root = str(tmp_path_factory.mktemp("refs"))
    save(results, 1, "hobby", m.control_dt, root=root)
    return load(1, "hobby", root)


def fake(n, grade, failing):
    results = {}
    configs = list(itertools.product((0, 1), repeat=n))
    for s, g in itertools.product(configs, configs):
        if s == g:
            r = Result(s, g, "hold", (0,) * n, 1.0, 1.0, None, None, {}, None, None, (), 0.0)
        elif failing == (s, g):
            r = Result(s, g, "not_found", None, None, None, None, None,
                       {"force": 1.35, "speed": None, "track": None}, "force", None, (), 0.0)
        else:
            r = Result(s, g, "planned", (1,) * n, 3.0, 3.0, None, None, {}, None, "linear", (), 0.0)
        results[(s, g)] = r
    return Library(n, grade, 2e-3, results)


def test_round_trip(lib1):
    assert set(lib1.results) == {((a,), (b,)) for a in (0, 1) for b in (0, 1)}
    up = lib1.reference((0,), (1,))
    K = round(lib1.results[(0,), (1,)].T / lib1.control_dt)
    assert up.x.shape == (K + 1, 4) and up.f.shape == (K,) and up.control_dt == 2e-3
    assert np.allclose(up.x[0], [0, np.pi, 0, 0]) and np.allclose(up.x[-1], [0, np.pi + up.net[0] * np.pi, 0, 0], atol=1e-8)
    assert lib1.reference((1,), (1,)).f.max() == 0


def test_unplanned_reference_raises(lib1, tmp_path):
    bad = dataclasses.replace(lib1.results[(0,), (1,)], status="not_found", knots=None, blocking="force", need={"force": 1.4})
    save([bad], 1, "hobby", 2e-3, root=str(tmp_path))
    with pytest.raises(KeyError, match="not_found"): load(1, "hobby", str(tmp_path)).reference((0,), (1,))


def test_references_chain_through_any_winding(lib1):       # Review Focus 5
    up, down = lib1.reference((0,), (1,)), lib1.reference((1,), (0,))
    assert np.allclose(mirror_reference(down).x[-1, 1], -np.pi)                # a down link left at -pi
    for first, second in [(up, down), (down, up), (mirror_reference(up), down), (mirror_reference(down), up)]:
        nxt = shift_to(second, first.x[-1, :2])
        assert np.allclose(nxt.x[0], first.x[-1], atol=1e-8)                   # cart at 0, at rest, same angle
        assert np.allclose(np.diff(nxt.x[:, 1]), np.diff(second.x[:, 1]))      # only whole turns were added


def test_mirror_is_as_good_as_the_original(lib1):
    m = from_nominal(1, "hobby"); up = mirror_reference(lib1.reference((0,), (1,)))
    assert up.net == tuple(-v for v in lib1.reference((0,), (1,)).net)
    assert np.allclose(up.x[0], [0, np.pi, 0, 0])
    _, p, _ = nominal(1, "hobby")
    x = np.asarray(replay(p, up.x[0], up.f[:50], 8))
    assert np.abs(x[-1] - up.x[50]).max() < WINDOW_TOL_ANGLE


def test_table_and_stop_point(lib1):
    ok, bad = fake(3, "lab", None), fake(3, "lab", ((0, 0, 0), (1, 1, 1)))
    assert stop_point([lib1, ok])[0] and not stop_point([lib1, bad])[0]
    assert "000" in stop_point([lib1, bad])[1] and "force" in stop_point([lib1, bad])[1]
    md = feasibility_markdown([lib1, bad])
    assert "## n = 1, hobby" in md and "## n = 3, lab" in md and "force ×1.35" in md and "hold" in md
    assert "local solver" in md
