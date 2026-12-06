import dataclasses

import numpy as np
import pytest

from npend.planner import search
from npend.planner.model import from_nominal
from npend.planner.nlp import FULL, MARGIN, Attempt, Knots, Limits, endpoints, linear_guess
from npend.planner.search import (BUDGET_S, HOLD_S, SOLVE_S, Result, candidates, plan_transition,
                                  probe_limits)
from npend.planner.seeds import Source, adapt, mirror, pad_link, reverse, wiggle
from npend.planner.verify import USE_SLACK, Verdict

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


class Fakes:
    """`search.solve`, `polish` and `check` replaced by stand-ins with chosen outcomes.

    solve_ok(T, free, scales) says whether a solve succeeds (free is None or the freed name);
    need(T, free) is the factor a successful probe reports; verify(T, scales) is the verdict.
    Each solve costs `cost_s` on a fake clock.
    """

    def __init__(self, monkeypatch, solve_ok=lambda T, free, scales: True,
                 need=lambda T, free: 1.0, verify=lambda T, scales: True, cost_s=0.0):
        self.solve_ok, self.need, self.verify, self.cost_s = solve_ok, need, verify, cost_s
        self.calls = []                                   # (T, free, scales, guess knots)
        self.now = 0.0
        fakes = self

        class Clock:
            def __init__(self, budget_s):
                self.t0, self.budget_s = fakes.now, budget_s
            def elapsed(self):
                return fakes.now - self.t0
            def left(self):
                return self.budget_s - self.elapsed()

        monkeypatch.setattr(search, "_Clock", Clock)
        monkeypatch.setattr(search, "solve", self.solve)
        monkeypatch.setattr(search, "polish", lambda model, a, time_limit=60.0: a)
        monkeypatch.setattr(search, "check", self.check)
        monkeypatch.setattr(search, "plan_transition",
                            lambda *a, **k: pytest.fail("plan_transition restarted from a probe"))

    def solve(self, model, q0, qT, T, guess, scales=MARGIN, free=frozenset(), time_limit=60.0, h=0.02):
        self.now += self.cost_s
        name = next(iter(free)) if free else None
        self.calls.append((float(T), name, scales, guess))
        ok = bool(self.solve_ok(float(T), name, scales))
        solved = scales
        if ok and name == "all":
            solved = Limits(*(self.need(float(T), name) * s for s in scales))
        elif ok and name is not None:
            solved = scales._replace(**{name: self.need(float(T), name) * getattr(MARGIN, name)})
        knots = Knots(guess.t, guess.x, guess.f, np.zeros_like(guess.x))
        return Attempt(ok, "Solve_Succeeded" if ok else "Infeasible_Problem_Detected", 0.0 if ok else 1.0,
                       1.0, 1, 0.0, knots, solved)

    def check(self, model, knots, scales=MARGIN):
        ok = bool(self.verify(float(knots.t[-1]), scales))
        return Verdict(ok, 1e-4 if ok else 5e-3, 0.0, None, 0.0, Limits(0.5, 0.5, 0.5), None, None, None)

    def seeds(self, T, r):
        return [a[2] for a in r.attempts if a[0] == T]


ONE = from_nominal(1, "hobby")


def same_need(got, want):
    """`need` dicts equal: the same keys, None in the same places, numbers equal to rounding."""
    return got.keys() == want.keys() and all(
        (got[k] is None) == (want[k] is None) and (want[k] is None or got[k] == pytest.approx(want[k]))
        for k in want)


def failed(status="not_found", knots=None, verdict=None):
    return Result((0,), (1,), status, None if knots is None else (1,), None, None, knots, verdict,
                  {}, None, None, (), 0.0)


def test_guess_list_takes_sources_of_this_winding_and_its_mirror():         # F6
    m = from_nominal(2, "mid"); start, target, net = (0, 0), (1, 1), (1, 1)
    q0, qT = endpoints(start, target, net); m0, mT = endpoints(start, target, (-1, -1))
    same, mirrored = wiggle(m, q0, qT, 2.0, 5), wiggle(m, m0, mT, 2.0, 7)
    srcs = [Source("lower_n", net, same), Source("reverse", (-1, -1), mirrored),
            Source("other_grade", (1, -1), wiggle(m, *endpoints(start, target, (1, -1)), 2.0, 9))]
    g = search._guesses(m, start, target, net, 2.5, q0, qT, srcs)
    assert [name for name, _ in g] == ["lower_n", "reverse", "linear", "wiggle0", "wiggle1"]
    assert np.allclose(g[0][1].x, adapt(same, q0, qT, 2.5, track_half=m.track_half).x)
    assert np.allclose(g[1][1].x, adapt(mirror(mirrored), q0, qT, 2.5, track_half=m.track_half).x)
    assert np.allclose(g[1][1].x[0, :3], q0) and np.allclose(g[1][1].x[-1, :3], qT)


def test_duplicate_guesses_do_not_use_up_rounds(monkeypatch):               # F4
    fakes = Fakes(monkeypatch, solve_ok=lambda T, free, scales: False)
    q0, qT = endpoints((0,), (1,), (1,)); lin = linear_guess(q0, qT, 2.0)
    srcs = [Source("lower_n", (1,), lin), Source("lower_n", (1,), lin)]   # both the same as `linear`
    r = plan_transition(ONE, (0,), (1,), sources=srcs)
    assert fakes.seeds(1.0, r) == ["lower_n", "wiggle0", "wiggle1"]
    tried = [c[3] for c in fakes.calls if c[0] == 1.0]
    assert not any(np.allclose(a.x, b.x) and np.allclose(a.f, b.f)
                   for i, a in enumerate(tried) for b in tried[i + 1:])


def test_unverified_keeps_the_closest_motion(monkeypatch):                  # F6, M2
    Fakes(monkeypatch, verify=lambda T, scales: False)
    r = plan_transition(ONE, (0,), (1,))
    assert r.status == "unverified" and r.knots is not None and r.verdict is not None and r.T_fastest is None
    polished = [a[3] for a in r.attempts if a[2].endswith("+polish")]
    assert polished and all(s == "Solve_Succeeded; check failed 5.00e-03 rad" for s in polished)
    assert all(a[3] == "Solve_Succeeded" for a in r.attempts if not a[2].endswith("+polish"))


def test_slower_solve_is_stored_only_when_it_verifies(monkeypatch):         # F6, M2
    Fakes(monkeypatch, verify=lambda T, scales: T == 1.0)
    r = plan_transition(ONE, (0,), (1,))
    assert r.status == "planned" and r.T == r.T_fastest == 1.0 and r.seed == "linear"
    assert r.attempts[1][3] == "Solve_Succeeded; verified"
    assert [a[2] for a in r.attempts] == ["linear", "linear+polish", "slower:linear", "slower:linear+polish"]
    Fakes(monkeypatch, verify=lambda T, scales: T in (1.0, 1.5))
    r = plan_transition(ONE, (0,), (1,))
    assert r.status == "planned" and (r.T, r.T_fastest) == (1.5, 1.0) and r.seed == "slower:linear"


def test_budget_runs_out_mid_ladder(monkeypatch):                           # F6
    fakes = Fakes(monkeypatch, solve_ok=lambda T, free, scales: False, cost_s=10.0)
    r = plan_transition(ONE, (0,), (1,), budget_s=45.0)
    assert r.status == "not_found" and [a[0] for a in r.attempts] == [1.0, 1.0, 1.0, 1.5, 1.5]
    assert r.seconds == 50.0 and len(fakes.calls) == 5


def test_hold_that_fails_its_check_is_unverified(monkeypatch):             # M3
    Fakes(monkeypatch, verify=lambda T, scales: False)
    r = plan_transition(from_nominal(2, "mid"), (0, 1), (0, 1))
    assert r.status == "unverified" and r.knots is not None and not r.verdict.ok


def test_probe_inside_the_margins_is_planned_at_its_own_duration(monkeypatch):   # F5, F6
    needs = {"force": 0.9, "speed": 1.3}
    fakes = Fakes(monkeypatch, solve_ok=lambda T, free, scales: free in (None, "force", "speed"),
                  need=lambda T, free: needs[free])
    r = probe_limits(ONE, failed())
    assert r.status == "planned" and r.T == r.T_fastest == 4.0 and r.seed == "probe" and r.net == (1,)
    assert same_need(r.need, {"force": 0.9, "speed": 1.3, "track": None}) and r.blocking is None
    assert [c[1] for c in fakes.calls] == ["force", "speed", "track"] * 2 + [None]   # probes finished first
    probe_knots = next(c[3] for c in fakes.calls if c[1] == "force")
    assert fakes.calls[-1][0] == 4.0 and np.allclose(fakes.calls[-1][3].x, probe_knots.x)


def test_next_probe_is_tried_when_the_first_does_not_verify(monkeypatch):  # F5
    Fakes(monkeypatch, solve_ok=lambda T, free, scales: free in (None, "force"),
          need=lambda T, free: 0.9, verify=lambda T, scales: T == 6.0)
    r = probe_limits(ONE, failed())
    assert r.status == "planned" and r.T == r.T_fastest == 6.0 and r.seed == "probe"


def test_unverified_probe_is_never_blocking(monkeypatch):                   # F5
    knots, verdict = linear_guess(*endpoints((0,), (1,), (1,)), 2.0), object()
    needs = {"force": 0.9, "speed": 1.3}
    Fakes(monkeypatch, solve_ok=lambda T, free, scales: free in (None, "force", "speed") and scales != FULL,
          need=lambda T, free: needs[free], verify=lambda T, scales: False)
    r = probe_limits(ONE, failed("unverified", knots, verdict))
    assert r.status == "unverified" and r.knots is knots and r.verdict is verdict
    assert same_need(r.need, {"force": 0.9, "speed": 1.3, "track": None}) and r.blocking == "speed"


def test_full_limits_only(monkeypatch):                                     # F6
    Fakes(monkeypatch, solve_ok=lambda T, free, scales: free in (None, "force"),
          need=lambda T, free: 1.2, verify=lambda T, scales: scales == FULL and T >= 2.5)
    r = probe_limits(ONE, failed())
    assert r.status == "full_limits_only" and (r.T, r.T_fastest) == (3.0, 2.5) and r.seed == "full"
    assert r.blocking == "force" and same_need(r.need, {"force": 1.2, "speed": None, "track": None})


def test_all_limits_together_when_no_single_one_helps(monkeypatch):         # F6
    Fakes(monkeypatch, solve_ok=lambda T, free, scales: free == "all", need=lambda T, free: 1.4)
    r = probe_limits(ONE, failed())
    assert r.status == "not_found" and r.blocking == "all"
    assert same_need(r.need, {"force": None, "speed": None, "track": None, "all": 1.4})


def test_limits_never_probed_have_no_entry(monkeypatch):                    # F5
    Fakes(monkeypatch, solve_ok=lambda T, free, scales: False, cost_s=10.0)
    r = probe_limits(ONE, failed(), budget_s=15.0)
    assert r.status == "not_found" and same_need(r.need, {"force": None, "speed": None}) and r.blocking is None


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
