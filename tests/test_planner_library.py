import dataclasses
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pytest

from npend.params import nominal
from npend.planner import search
from npend.planner.library import (Library, Reference, feasibility_markdown, load, mirror_reference,
                                   save, shift_to, stop_point)
from npend.planner.model import from_nominal
from npend.planner.search import Result, plan_transition
from npend.planner.verify import WINDOW_TOL_ANGLE, check, replay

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


def test_table_says_what_planned_means_and_ends_sentences(lib1):    # F1
    md = feasibility_markdown([lib1])
    assert "nominal parameters" in md and "not evidence that a controller can track" in md
    assert all(s[1].endswith(".") for s in (stop_point([lib1]), stop_point([fake(3, "lab", None)])))


def test_limits_not_probed_are_shown(lib1):                          # F5
    lib = fake(1, "hobby", None)
    lib.results[(0,), (1,)] = Result((0,), (1,), "not_found", None, None, None, None, None, {}, None, None, (), 0.0)
    lib.results[(1,), (0,)] = Result((1,), (0,), "not_found", None, None, None, None, None,
                                     {"force": 0.95, "speed": None}, None, None, (), 0.0)
    md = feasibility_markdown([lib])
    assert "| 0 | hold | not probed |" in md and "| 1 | ✗ | hold |" in md
    assert "- 0_1: not_found; need force not probed, speed not probed, track not probed, all not probed" in md
    assert "- 1_0: not_found; need force ×0.95, speed none, track not probed" in md


def test_shift_to_refuses_a_far_start():                             # M4
    x = np.tile([0.0, np.pi, 0.0, 0.0], (3, 1)); ref = Reference((0,), (0,), (0,), x, np.zeros(2), 2e-3)
    assert np.allclose(shift_to(ref, [0.0, -np.pi + 0.3]).x[0, 1], -np.pi)   # a measured state near down
    with pytest.raises(ValueError, match="link 1"):
        shift_to(ref, [0.0, 1.0])                                     # 2.1 rad from down, whichever turn


@pytest.fixture
def hold_root(tmp_path):
    m = from_nominal(1, "hobby")
    save([plan_transition(m, (0,), (0,))], 1, "hobby", m.control_dt, root=str(tmp_path))
    return str(tmp_path)


def test_library_for_another_model_is_refused(hold_root, monkeypatch):   # F3
    m = from_nominal(1, "hobby")
    assert load(1, "hobby", hold_root, model=m).results[(0,), (0,)].status == "hold"
    with pytest.raises(ValueError, match="mu_cart"):
        load(1, "hobby", hold_root, model=dataclasses.replace(m, mu_cart=0.6))
    monkeypatch.setattr(search, "T_LADDER", (1.0, 2.0))
    with pytest.raises(ValueError, match="T_LADDER"):
        load(1, "hobby", hold_root)


def test_library_without_fingerprint_is_refused(hold_root):          # F3
    path = os.path.join(hold_root, "n1_hobby.npz")
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    header = json.loads(str(arrays.pop("meta")))
    del header["fingerprint"]
    np.savez(path, meta=np.array(json.dumps(header)), **arrays)
    with pytest.raises(ValueError, match="fingerprint"):
        load(1, "hobby", hold_root)


COMMITTED = Path(__file__).resolve().parents[1] / "data" / "references"


@pytest.mark.parametrize("n", [1, 2, pytest.param(3, marks=pytest.mark.slow)])
def test_committed_libraries_load_and_verify(n):                      # F3
    for grade in ("lab", "mid", "hobby"):
        lib, m = load(n, grade, str(COMMITTED)), from_nominal(n, grade)
        assert len(lib.results) == 4 ** n
        for (s, g), r in lib.results.items():
            if r.status in ("planned", "hold"):
                assert check(m, r.knots).ok, (grade, s, g)
