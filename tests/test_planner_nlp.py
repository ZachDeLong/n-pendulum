import dataclasses

import numpy as np
import pytest

from npend.planner import nlp
from npend.planner.model import from_nominal
from npend.planner.nlp import MARGIN, Limits, endpoints, linear_guess, polish, solve

pytestmark = pytest.mark.usefixtures("on_cpu")


def swing_up(grade="mid", T=2.0, **kw):
    m = from_nominal(1, grade); q0, qT = endpoints((0,), (1,), (1,))
    return m, solve(m, q0, qT, T, linear_guess(q0, qT, T), time_limit=20.0, **kw)


def test_endpoints():
    q0, qT = endpoints((0, 1), (1, 1), (1, 0))
    assert np.allclose(q0, [0, np.pi, 0]) and np.allclose(qT, [0, 2 * np.pi, 0])
    q0, qT = endpoints((0,), (1,), (-1,))
    assert np.allclose(qT, [0, 0])
    with pytest.raises(ValueError): endpoints((0, 1), (1, 1), (0, 0))   # link 1 flips: net must be odd
    with pytest.raises(ValueError): endpoints((0, 1), (1, 1), (1, 1))   # link 2 stays: net must be even
    with pytest.raises(ValueError): endpoints((0, 1), (1,), (1,))


def test_one_link_swing_up_respects_everything():
    m, a = swing_up()
    k = a.knots; v = k.x[:, 2]; u = k.f / m.f_max; V = 0.8 * m.v_max
    assert a.ok and a.violation <= 1e-6 and a.scales == MARGIN
    assert np.allclose(k.x[0], [0, np.pi, 0, 0], atol=1e-8) and np.allclose(k.x[-1], [0, 2 * np.pi, 0, 0], atol=1e-8)
    assert k.f[0] == pytest.approx(0, abs=1e-8) and k.f[-1] == pytest.approx(0, abs=1e-8)
    assert np.abs(k.x[:, 0]).max() <= 0.7 * m.track_half + 1e-6 and np.abs(v).max() <= V + 1e-6
    assert (u <= 0.8 * (1 - v / V) + 1e-6).all() and (u >= -0.8 * (1 + v / V) - 1e-6).all()
    assert k.t[-1] == pytest.approx(2.0) and len(k.t) == 101 and k.xd.shape == k.x.shape


def test_failure_is_data_not_an_exception():                       # Review Focus 2
    m, a = swing_up("hobby", T=0.3)                                # too fast for the hobby limits
    assert not a.ok and a.status and a.violation > 1e-3 and a.seconds < 25
    q0, qT = endpoints((0,), (1,), (1,)); bad = linear_guess(q0, qT, 2.0)
    bad = dataclasses.replace(bad, x=bad.x * np.nan)
    b = solve(m, q0, qT, 2.0, bad)
    assert not b.ok and b.status == "Invalid_Guess"


def test_casadi_exception_text_is_kept(monkeypatch):               # M1
    def boom(*a, **k):
        raise RuntimeError("no such plugin")
    monkeypatch.setattr(nlp.ca, "nlpsol", boom)
    m, a = swing_up()
    assert not a.ok and a.status == "CasADi_Exception: RuntimeError: no such plugin"


def test_polish_keeps_the_problem_and_narrows_friction():
    m, a = swing_up(); p = polish(m, a)
    assert p.ok and p.scales == a.scales and len(p.knots.t) == 201 and p.knots.t[-1] == pytest.approx(2.0)
    assert np.allclose(p.knots.x[[0, -1]], a.knots.x[[0, -1]], atol=1e-8)
    assert np.abs(p.knots.x[::2, :2] - a.knots.x[:, :2]).max() < 0.5   # the same motion, not a different one
    with pytest.raises(ValueError): polish(m, swing_up("hobby", T=0.3)[1])


def test_freed_force_limit_finds_what_is_needed():
    wide = swing_up("hobby", T=1.5, free=frozenset({"force"}))[1]
    tight = swing_up("hobby", T=1.5, free=frozenset({"force"}), scales=Limits(0.8, 0.8, 0.3))[1]
    assert wide.ok and tight.ok
    assert 0.05 < wide.scales.force < tight.scales.force           # less track needs more force
    assert np.abs(tight.knots.f).max() <= tight.scales.force * from_nominal(1, "hobby").f_max * (1 + 1e-6)
