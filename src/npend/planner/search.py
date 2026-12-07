"""Planning one transition: windings, durations and initial guesses; limit probes when that fails.

`plan_transition` tries every winding (`candidates`) on a ladder of durations, shortest first,
from several initial guesses, and keeps only solutions that were polished and verified in the
simulator.  `probe_limits` takes a failure and finds how far each limit would have to move to
make the transition solvable.

Imports `verify`, and so runs JAX.
"""

import dataclasses
import itertools
import json
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from npend.planner.model import SIM_EPS_CART, SIM_EPS_JOINT, PlanModel
from npend.planner.nlp import (FULL, H_TARGET, LIMIT_NAMES, MARGIN, POLISH_H, W_RATE, Attempt, Knots,
                               Limits, endpoints, linear_guess, polish, solve)
from npend.planner.seeds import Source, adapt, mirror, wiggle
from npend.planner.verify import (USE_SLACK, WINDOW_S, WINDOW_TOL_ANGLE, WINDOW_TOL_CART, Verdict,
                                  allowed_use, check)

T_LADDER = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)   # s; all multiples of every control period
T_START = {1: 1.0, 2: 1.5, 3: 2.0}
SOLVE_S = {1: 10.0, 2: 30.0, 3: 90.0, 4: 240.0}                  # wall-clock limit per solve
BUDGET_S = {1: 120.0, 2: 600.0, 3: 1800.0, 4: 3600.0}             # wall-clock budget per transition
HOLD_S = 1.0
MAX_ROUNDS = 4            # distinct initial guesses tried per winding and duration
POLISH_FACTOR = 2.0       # polish time limit, in multiples of SOLVE_S[n]
PROBE_T = (4.0, 6.0)      # durations at which the limits are probed
SAME_GUESS_TOL = 1e-9     # guesses whose positions and force agree this closely are one guess


def fingerprint(model: PlanModel) -> dict:
    """What stored results were planned for: the model and every tunable that shapes a plan or its check.

    A flat, JSON-ready dict (tuples become lists): the model's fields by name, then the tunables
    by their constant names.  Results stored with a different fingerprint are stale.
    """
    fp = dict(dataclasses.asdict(model), MARGIN=MARGIN, SIM_EPS_JOINT=SIM_EPS_JOINT,
              SIM_EPS_CART=SIM_EPS_CART, H_TARGET=H_TARGET, POLISH_H=POLISH_H, W_RATE=W_RATE,
              WINDOW_S=WINDOW_S, WINDOW_TOL_ANGLE=WINDOW_TOL_ANGLE, WINDOW_TOL_CART=WINDOW_TOL_CART,
              USE_SLACK=USE_SLACK, T_LADDER=T_LADDER, T_START=T_START[model.n])
    return json.loads(json.dumps(fp))


def fingerprint_diff(stored: dict | None, current: dict) -> list[str]:
    """Names of the fields in which a stored fingerprint differs from the current one (all, if none was stored)."""
    if stored is None:
        return sorted(current)
    return sorted(k for k in set(stored) | set(current) if stored.get(k) != current.get(k))


@dataclass(frozen=True)
class Result:
    start: tuple[int, ...]
    target: tuple[int, ...]
    status: str                  # "planned" | "hold" | "full_limits_only" | "unverified" | "not_found" | "error"
    net: tuple[int, ...] | None
    T: float | None              # duration of the stored reference
    T_fastest: float | None      # shortest duration that solved
    knots: Knots | None
    verdict: Verdict | None
    need: dict[str, float | None]   # per limit: smallest factor on the grade's limit, margin kept, found to make it solvable
    blocking: str | None            # "force" | "speed" | "track" | "all" | None
    seed: str | None                # which initial guess produced the stored reference
    attempts: tuple[tuple[float, tuple[int, ...], str, str, float], ...]   # (T, net, seed name, status, violation)
    seconds: float
    message: str = ""


def candidates(start, target, extended: bool = False) -> list[tuple[int, ...]]:
    """Windings for a transition, one of each mirror pair.

    A link that changes state turns +1 or -1 half-turns; one that keeps it turns 0, or with
    `extended` also +2 or -2.  Of `net` and `-net` the one whose first non-zero entry is
    positive is kept.
    """
    if len(start) != len(target):
        raise ValueError(f"lengths differ: start {start}, target {target}")
    choices = [(1, -1) if s != g else ((0, 2, -2) if extended else (0,))
               for s, g in zip(start, target)]
    out = []
    for net in itertools.product(*choices):
        first = next((v for v in net if v != 0), 0)
        if first >= 0:
            out.append(tuple(net))
    return out


class _Clock:
    """Wall-clock budget: a solve may start only while some budget is left."""

    def __init__(self, budget_s: float):
        self.t0 = time.perf_counter()
        self.budget_s = budget_s

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def left(self) -> float:
        return self.budget_s - self.elapsed()


@dataclass
class _Found:
    """A solve that came back ok, with its polish and verdict if those were reached."""
    T: float
    net: tuple[int, ...]
    seed: str
    attempt: Attempt                  # polished when polished.ok, else the search solve
    verdict: Verdict | None = None


def _badness(v: Verdict, scales: Limits) -> float:
    """How far a verdict is from passing: the worst ratio of a measured value to its tolerance."""
    use = max(u / a for u, a in zip(v.use, allowed_use(scales)))
    return max(v.window_angle / WINDOW_TOL_ANGLE, v.window_cart / WINDOW_TOL_CART, use)


def _hold(model: PlanModel, start: tuple[int, ...], t0: float) -> Result:
    zero = (0,) * model.n
    q, _ = endpoints(start, start, zero)
    g = linear_guess(q, q, HOLD_S)            # constant state, zero velocity, zero force
    knots = Knots(t=g.t, x=g.x, f=g.f, xd=np.zeros_like(g.x))
    verdict = check(model, knots)
    return Result(start=start, target=start, status="hold" if verdict.ok else "unverified", net=zero,
                  T=HOLD_S, T_fastest=HOLD_S if verdict.ok else None, knots=knots, verdict=verdict,
                  need={}, blocking=None, seed=None, attempts=(), seconds=time.perf_counter() - t0)


def _solve_polish_check(model: PlanModel, q0, qT, T: float, guess: Knots, net, seed: str,
                        scales: Limits, log: list) -> _Found | None:
    """Solve, then polish and verify if the solve was ok.  Logs both solver calls; the polish
    entry's status also says whether the check passed."""
    n = model.n
    a = solve(model, q0, qT, T, guess, scales=scales, time_limit=SOLVE_S[n])
    log.append((float(T), tuple(net), seed, a.status, float(a.violation)))
    if not a.ok:
        return None
    p = polish(model, a, time_limit=POLISH_FACTOR * SOLVE_S[n])
    log.append((float(T), tuple(net), seed + "+polish", p.status, float(p.violation)))
    if not p.ok:
        return _Found(T, tuple(net), seed, a)
    v = check(model, p.knots, scales)
    outcome = "verified" if v.ok else f"check failed {v.window_angle:.2e} rad"
    log[-1] = log[-1][:3] + (f"{p.status}; {outcome}",) + log[-1][4:]
    return _Found(T, tuple(net), seed, p, v)


def _same(a: Knots, b: Knots) -> bool:
    """Whether two guesses on one grid have the same positions and force."""
    n1 = a.x.shape[1] // 2
    return (a.x.shape == b.x.shape and np.allclose(a.x[:, :n1], b.x[:, :n1], rtol=0, atol=SAME_GUESS_TOL)
            and np.allclose(a.f, b.f, rtol=0, atol=SAME_GUESS_TOL))


def _guesses(model: PlanModel, start, target, net, T: float, q0, qT,
             sources: Sequence[Source]) -> list[tuple[str, Knots]]:
    """The guess list of one winding and duration, in the order the rounds take them.

    A guess equal to an earlier one (a lower-link-count hold padded with a linear last link is
    `linear` again) is dropped, so the rounds count distinct guesses.
    """
    out = []
    neg = tuple(-v for v in net)
    for src in sources:
        if tuple(src.net) == net:
            k = src.knots
        elif tuple(src.net) == neg:
            k = mirror(src.knots)
        else:
            continue
        out.append((src.name, adapt(k, q0, qT, T, track_half=model.track_half)))
    out.append(("linear", linear_guess(q0, qT, T)))
    for i in (0, 1):
        key = zlib.crc32(repr((model.n, model.grade, start, target, net, T, i)).encode())
        out.append((f"wiggle{i}", wiggle(model, q0, qT, T, key)))
    distinct: list[tuple[str, Knots]] = []
    for name, k in out:
        if not any(_same(k, kept) for _, kept in distinct):
            distinct.append((name, k))
    return distinct


def _next_T(T: float) -> float | None:
    later = [v for v in T_LADDER if v > T + 1e-9]
    return later[0] if later else None


def plan_transition(model: PlanModel, start, target, sources: Sequence[Source] = (),
                    budget_s: float | None = None, extended: bool = False) -> Result:
    """Plan one transition under MARGIN; see the module docstring.  Never raises for a failed solve."""
    t0 = time.perf_counter()
    n = model.n
    start, target = tuple(int(v) for v in start), tuple(int(v) for v in target)
    if start == target:
        return _hold(model, start, t0)

    clock = _Clock(BUDGET_S[n] if budget_s is None else budget_s)
    nets = candidates(start, target, extended)
    ends = {net: endpoints(start, target, net) for net in nets}
    log: list = []
    unverified: list[_Found] = []
    best: _Found | None = None

    for T in (v for v in T_LADDER if v >= T_START[n] - 1e-9):
        guesses = {net: _guesses(model, start, target, net, T, *ends[net], sources) for net in nets}
        for r in range(MAX_ROUNDS):
            verified = []
            for net in nets:
                if r >= len(guesses[net]) or clock.left() <= 0:
                    continue
                seed, guess = guesses[net][r]
                found = _solve_polish_check(model, *ends[net], T, guess, net, seed, MARGIN, log)
                if found is None:
                    continue
                if found.verdict is not None and found.verdict.ok:
                    verified.append(found)
                else:
                    unverified.append(found)
            if verified:
                best = min(verified, key=lambda f: f.attempt.cost)
                break
            if clock.left() <= 0:
                break
        if best is not None or clock.left() <= 0:
            break

    if best is not None:
        stored = best
        T_next = _next_T(best.T)
        if T_next is not None and clock.left() > 0:
            q0, qT = ends[best.net]
            guess = adapt(best.attempt.knots, q0, qT, T_next, track_half=model.track_half)
            slower = _solve_polish_check(model, q0, qT, T_next, guess, best.net,
                                         f"slower:{best.seed}", MARGIN, log)
            if slower is not None and slower.verdict is not None and slower.verdict.ok:
                stored = slower
        return Result(start=start, target=target, status="planned", net=stored.net, T=stored.T,
                      T_fastest=best.T, knots=stored.attempt.knots, verdict=stored.verdict,
                      need={}, blocking=None, seed=stored.seed, attempts=tuple(log),
                      seconds=clock.elapsed())

    if unverified:
        # Prefer a polished solution that came closest to passing, then any ok solve.
        checked = [f for f in unverified if f.verdict is not None]
        keep = (min(checked, key=lambda f: _badness(f.verdict, MARGIN)) if checked
                else min(unverified, key=lambda f: f.T))
        return Result(start=start, target=target, status="unverified", net=keep.net, T=keep.T,
                      T_fastest=None, knots=keep.attempt.knots, verdict=keep.verdict, need={},
                      blocking=None, seed=keep.seed, attempts=tuple(log), seconds=clock.elapsed())

    return Result(start=start, target=target, status="not_found", net=None, T=None,
                  T_fastest=None, knots=None, verdict=None, need={}, blocking=None, seed=None,
                  attempts=tuple(log), seconds=clock.elapsed())


def _blocking(need: dict[str, float | None]) -> str | None:
    """The single limit with the smallest need above 1, else "all" if that needs more than 1, else None.

    A need at or under 1 is a probe inside the margins that did not verify: never blocking.
    """
    over = {k: v for k, v in need.items() if k in LIMIT_NAMES and v is not None and v > 1.0}
    if over:
        return min(over, key=over.get)
    if need.get("all") is not None and need["all"] > 1.0:
        return "all"
    return None


def probe_limits(model: PlanModel, failed: Result, budget_s: float | None = None) -> Result:
    """For a transition that was not planned: how far each limit must move to make it solvable.

    Frees one limit at a time (the others at MARGIN) at durations PROBE_T, from `linear_guess`,
    for every default winding; if no single limit helps, frees all of them by a common factor.
    `need` has a key for every limit that was probed (None when no probe of it solved) and none
    for a limit the budget never reached.  The probes are estimates: search-grade solves (wide
    friction smoothing, H_TARGET grid), neither polished nor verified.

    A probe inside the margins (`need <= 1`) is solved again under MARGIN at its own duration and
    winding, from its knots, then polished and checked; the first that verifies is returned as
    `planned` with seed "probe".  Otherwise `blocking` is the limit with the smallest need above 1
    (or "all"), and that limit's best probe seeds solves under FULL down the ladder.
    """
    if failed.status not in ("not_found", "unverified"):
        raise ValueError(f"probe_limits takes a not_found or unverified result, got {failed.status!r}")
    n = model.n
    clock = _Clock(BUDGET_S[n] if budget_s is None else budget_s)
    start, target = failed.start, failed.target
    nets = candidates(start, target)
    log: list = []
    need: dict[str, float | None] = {}
    probes: list[tuple[float, str, float, tuple[int, ...], Knots]] = []   # ok probes: (need, limit, T, net, knots)

    def finish(**changes) -> Result:
        base = dict(need=dict(need), blocking=_blocking(need),
                    attempts=failed.attempts + tuple(log), seconds=failed.seconds + clock.elapsed())
        base.update(changes)
        return dataclasses.replace(failed, **base)

    def probe(T: float, net, free: str) -> None:
        """One probe solve, recorded in `log`, `need` and `probes`."""
        need.setdefault(free, None)
        q0, qT = endpoints(start, target, net)
        a = solve(model, q0, qT, T, linear_guess(q0, qT, T), scales=MARGIN,
                  free=frozenset({free}), time_limit=SOLVE_S[n])
        log.append((float(T), tuple(net), f"probe:{free}", a.status, float(a.violation)))
        if not a.ok:
            return
        name = "force" if free == "all" else free
        factor = getattr(a.scales, name) / getattr(MARGIN, name)
        probes.append((factor, free, float(T), tuple(net), a.knots))
        if need[free] is None or factor < need[free]:
            need[free] = factor

    for T, net, free in itertools.product(PROBE_T, nets, LIMIT_NAMES):
        if clock.left() <= 0:
            break
        probe(T, net, free)
    if not probes:                                # no single limit helps: move them all together
        for T, net in itertools.product(PROBE_T, nets):
            if clock.left() <= 0:
                break
            probe(T, net, "all")

    # A probe inside the margins: plan from it at its own duration and winding.
    for factor, _, T, net, knots in probes:
        if factor > 1.0:
            continue
        if clock.left() <= 0:
            break
        found = _solve_polish_check(model, *endpoints(start, target, net), T, knots, net, "probe",
                                    MARGIN, log)
        if found is not None and found.verdict is not None and found.verdict.ok:
            return finish(status="planned", net=net, T=T, T_fastest=T, knots=found.attempt.knots,
                          verdict=found.verdict, seed="probe", blocking=None)

    blocking = _blocking(need)
    if blocking is None:
        return finish()

    # The blocking limit needs more than the margins: try the full limits, slowest first, from its best probe.
    _, _, T_probe, net, knots = min((p for p in probes if p[1] == blocking), key=lambda p: p[0])
    q0, qT = endpoints(start, target, net)
    verified: list[_Found] = []
    for T in sorted((v for v in T_LADDER if v <= T_probe + 1e-9), reverse=True):
        if clock.left() <= 0:
            break
        guess = adapt(knots, q0, qT, T, track_half=model.track_half)
        found = _solve_polish_check(model, q0, qT, T, guess, net, "full", FULL, log)
        if found is None or found.verdict is None or not found.verdict.ok:
            break
        verified.append(found)
        knots = found.attempt.knots
    if not verified:
        return finish()
    fastest = verified[-1]
    stored = verified[-2] if len(verified) > 1 else fastest      # one ladder step slower, as in planning
    return finish(status="full_limits_only", net=net, T=stored.T, T_fastest=fastest.T,
                  knots=stored.attempt.knots, verdict=stored.verdict, seed="full")
