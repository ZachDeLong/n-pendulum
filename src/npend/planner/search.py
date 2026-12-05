"""Planning one transition: windings, durations and initial guesses; limit probes when that fails.

`plan_transition` tries every winding (`candidates`) on a ladder of durations, shortest first,
from several initial guesses, and keeps only solutions that were polished and verified in the
simulator.  `probe_limits` takes a failure and finds how far each limit would have to move to
make the transition solvable.

Imports `verify`, and so runs JAX.
"""

import dataclasses
import itertools
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from npend.planner.model import PlanModel
from npend.planner.nlp import (FULL, LIMIT_NAMES, MARGIN, Attempt, Knots, Limits, endpoints,
                               linear_guess, polish, solve)
from npend.planner.seeds import Source, adapt, mirror, wiggle
from npend.planner.verify import USE_SLACK, WINDOW_TOL_ANGLE, WINDOW_TOL_CART, Verdict, check

T_LADDER = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)   # s; all multiples of every control period
T_START = {1: 1.0, 2: 1.5, 3: 2.0}
SOLVE_S = {1: 10.0, 2: 30.0, 3: 90.0}                  # wall-clock limit per solve
BUDGET_S = {1: 120.0, 2: 600.0, 3: 1800.0}             # wall-clock budget per transition
HOLD_S = 1.0
MAX_ROUNDS = 4            # initial guesses tried per winding and duration
POLISH_FACTOR = 2.0       # polish time limit, in multiples of SOLVE_S[n]
PROBE_T = (4.0, 6.0)      # durations at which the limits are probed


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
    use = max(u / (USE_SLACK * s) for u, s in zip(v.use, scales))
    return max(v.window_angle / WINDOW_TOL_ANGLE, v.window_cart / WINDOW_TOL_CART, use)


def _hold(model: PlanModel, start: tuple[int, ...], t0: float) -> Result:
    zero = (0,) * model.n
    q, _ = endpoints(start, start, zero)
    g = linear_guess(q, q, HOLD_S)            # constant state, zero velocity, zero force
    knots = Knots(t=g.t, x=g.x, f=g.f, xd=np.zeros_like(g.x))
    verdict = check(model, knots)
    return Result(start=start, target=start, status="hold", net=zero, T=HOLD_S, T_fastest=HOLD_S,
                  knots=knots, verdict=verdict, need={}, blocking=None, seed=None, attempts=(),
                  seconds=time.perf_counter() - t0)


def _solve_polish_check(model: PlanModel, q0, qT, T: float, guess: Knots, net, seed: str,
                        scales: Limits, log: list) -> _Found | None:
    """Solve, then polish and verify if the solve was ok.  Logs both solver calls."""
    n = model.n
    a = solve(model, q0, qT, T, guess, scales=scales, time_limit=SOLVE_S[n])
    log.append((float(T), tuple(net), seed, a.status, float(a.violation)))
    if not a.ok:
        return None
    p = polish(model, a, time_limit=POLISH_FACTOR * SOLVE_S[n])
    log.append((float(T), tuple(net), seed + "+polish", p.status, float(p.violation)))
    if not p.ok:
        return _Found(T, tuple(net), seed, a)
    return _Found(T, tuple(net), seed, p, check(model, p.knots, scales))


def _guesses(model: PlanModel, start, target, net, T: float, q0, qT,
             sources: Sequence[Source]) -> list[tuple[str, Knots]]:
    """The guess list of one winding and duration, in the order the rounds take them."""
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
    return out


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


def probe_limits(model: PlanModel, failed: Result, budget_s: float | None = None) -> Result:
    """For a transition that was not planned: how far each limit must move to make it solvable.

    Frees one limit at a time (the others at MARGIN) at durations PROBE_T, from `linear_guess`,
    for every default winding; if no single limit helps, frees all of them by a common factor.
    A probe inside the margins re-runs `plan_transition` from its solution.  Otherwise the best
    probe seeds solves under FULL down the ladder.
    """
    if failed.status not in ("not_found", "unverified"):
        raise ValueError(f"probe_limits takes a not_found or unverified result, got {failed.status!r}")
    n = model.n
    clock = _Clock(BUDGET_S[n] if budget_s is None else budget_s)
    start, target = failed.start, failed.target
    nets = candidates(start, target)
    log: list = []
    need: dict[str, float | None] = {name: None for name in LIMIT_NAMES}
    best: dict[str, tuple[float, float, tuple[int, ...], Knots]] = {}   # limit -> (need, T, net, knots)

    def finish(**changes) -> Result:
        blocking = min(best, key=lambda k: best[k][0]) if best else None
        base = dict(need=dict(need), blocking=blocking,
                    attempts=failed.attempts + tuple(log), seconds=failed.seconds + clock.elapsed())
        base.update(changes)
        return dataclasses.replace(failed, **base)

    def probe(T: float, net, free: str) -> bool:
        """One probe solve; records it and returns True when it lands inside the margins."""
        q0, qT = endpoints(start, target, net)
        a = solve(model, q0, qT, T, linear_guess(q0, qT, T), scales=MARGIN,
                  free=frozenset({free}), time_limit=SOLVE_S[n])
        log.append((float(T), tuple(net), f"probe:{free}", a.status, float(a.violation)))
        if not a.ok:
            return False
        name = "force" if free == "all" else free
        factor = getattr(a.scales, name) / getattr(MARGIN, name)
        if need.get(free) is None or factor < need[free]:
            need[free] = factor
            best[free] = (factor, float(T), tuple(net), a.knots)
        return factor <= 1.0

    def replan(free: str) -> Result:
        _, _, net, knots = best[free]
        out = finish()
        again = plan_transition(model, start, target, sources=(Source("probe", net, knots),),
                                budget_s=max(clock.left(), 0.0))
        return dataclasses.replace(again, need=out.need, blocking=out.blocking,
                                   attempts=out.attempts + again.attempts,
                                   seconds=out.seconds + again.seconds)

    for T, net, free in itertools.product(PROBE_T, nets, LIMIT_NAMES):
        if clock.left() <= 0:
            break
        if probe(T, net, free):
            return replan(free)
    if not best:                                  # no single limit helps: move them all together
        need["all"] = None
        for T, net in itertools.product(PROBE_T, nets):
            if clock.left() <= 0:
                break
            if probe(T, net, "all"):
                return replan("all")

    if not best:
        return finish()

    # Every probe needs more than the margins: try the full limits, slowest first, from the best probe.
    blocking = min(best, key=lambda k: best[k][0])
    _, T_probe, net, knots = best[blocking]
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
