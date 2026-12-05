import dataclasses

import numpy as np
import pytest

from npend.planner import search
from npend.planner.model import from_nominal
from npend.planner.nlp import endpoints, linear_guess
from npend.planner.search import BUDGET_S, HOLD_S, SOLVE_S, candidates, plan_transition, probe_limits
from npend.planner.seeds import adapt, mirror, pad_link, reverse, wiggle
from npend.planner.verify import USE_SLACK

pytestmark = pytest.mark.usefixtures("on_cpu")


def test_candidates():
    assert candidates((0, 0, 0), (1, 1, 1)) == [(1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]
    assert candidates((0, 1), (0, 1)) == [(0, 0)]
    assert candidates((1, 0), (0, 0)) == [(1, 0)]
    assert candidates((0, 1), (1, 1), extended=True) == [(1, 0), (1, 2), (1, -2)]


def test_seed_helpers():
    q0, qT = endpoints((0,), (1,), (1,)); g = linear_guess(q0, qT, 2.0)
    r = reverse(g); assert np.allclose(r.x[0], g.x[-1] * [1, 1, -1, -1]) and np.allclose(r.f, g.f[::-1])
    assert np.allclose(mirror(g).x, -g.x)
    p = pad_link(g, np.pi, 0.0); assert p.x.shape[1] == 6 and np.allclose(p.x[[0, -1], 2], [np.pi, 0.0])
    a = adapt(g, q0 + [0, 2 * np.pi], qT, 3.0)
    assert a.t[-1] == pytest.approx(3.0) and np.allclose(a.x[0, :2], q0 + [0, 2 * np.pi]) and np.allclose(a.x[-1, :2], qT)
    w0, w1 = wiggle(from_nominal(1, "mid"), q0, qT, 2.0, 0), wiggle(from_nominal(1, "mid"), q0, qT, 2.0, 0)
    assert np.array_equal(w0.x, w1.x) and np.abs(w0.x[:, 0]).max() > 0.05


def test_hold_needs_no_solver(monkeypatch):               # Review Focus 1
    monkeypatch.setattr(search, "solve", lambda *a, **k: pytest.fail("solver called for a hold"))
    r = plan_transition(from_nominal(3, "mid"), (1, 0, 1), (1, 0, 1))
    assert r.status == "hold" and r.net == (0, 0, 0) and r.T == HOLD_S and not r.attempts
    assert np.abs(r.knots.f).max() == 0 and r.verdict.ok


@pytest.mark.parametrize("start, target", [((0,), (1,)), ((1,), (0,))])
def test_one_link_is_planned_on_hobby(start, target):
    r = plan_transition(from_nominal(1, "hobby"), start, target)
    assert r.status == "planned" and r.verdict.ok and r.T >= r.T_fastest and r.net in [(1,)]
    assert r.verdict.use.force <= 0.8 * USE_SLACK and r.seconds <= BUDGET_S[1] + SOLVE_S[1]


def test_motor_weaker_than_friction_is_blocked_by_force():
    weak = dataclasses.replace(from_nominal(1, "hobby"), f_max=0.3)   # Coulomb friction on the cart is 0.5 N
    r = plan_transition(weak, (0,), (1,), budget_s=30.0)
    assert r.status == "not_found" and r.knots is None and len(r.attempts) >= 1
    r = probe_limits(weak, r, budget_s=60.0)
    assert r.status == "not_found" and r.blocking == "force" and r.need["force"] > 1.5


def _summary(r):
    v = r.verdict
    lines = [f"\n{r.start} -> {r.target}: {r.status}, net {r.net}, T {r.T}, T_fastest {r.T_fastest}, "
             f"seed {r.seed}, {r.seconds:.1f} s"]
    if v is not None:
        lines.append(f"  window {v.window_angle:.2e} rad / {v.window_cart:.2e} m, use {tuple(round(u, 3) for u in v.use)}")
    lines += [f"  {T:4.1f} {net} {seed:24s} {status:32s} {viol:.1e}" for T, net, seed, status, viol in r.attempts]
    return "\n".join(lines)


@pytest.mark.slow
@pytest.mark.parametrize("n, grade", [(2, "mid"), (3, "lab")])
def test_all_down_to_all_up(n, grade):
    r = plan_transition(from_nominal(n, grade), (0,) * n, (1,) * n)
    print(_summary(r))
    assert r.status == "planned" and r.verdict.ok
