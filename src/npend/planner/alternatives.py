"""Several distinct verified motions for one transition, instead of the planner's cheapest one.

`plan_transition` stores the cheapest verified motion it finds (one ladder step slower).  The
motion-variety study (docs/reports/method-search/motion-variety.md) found that, for one
three-link transition, verified motions of the same transition differ widely in how reliably
the classical tracker follows them, and that the cheapest ones are often poor.  `alternatives`
collects many verified motions so that another criterion (`npend.control.trackability`) can
choose among them.

For each winding (`search.candidates`), each duration and each initial guess (`linear_guess`,
then `wiggle` with the keys `plan_transition` uses for its rounds "wiggle0" and "wiggle1"), it
solves under MARGIN, polishes and checks, as `plan_transition` does each attempt.  Polished
attempts whose verdict is ok are kept; two motions are duplicates when their link angles,
resampled to DUPLICATE_GRID points of normalised time, differ by at most DUPLICATE_TOL
everywhere, and of duplicates the one with the smaller `effort_cost` is kept.  The definitions
come from the study's `gen.py` and `dedup.py` (`.superpowers/sdd/motion_variety/`, throwaway
scripts not in the repository); the study tried seven guesses and five durations, this module
defaults to ALT_GUESSES and ALT_DURATIONS.

Imports `verify`, and so runs JAX; workers run it on the CPU (see `batch`).
"""

import itertools
import time
import zlib
from collections.abc import Sequence

import numpy as np

from npend.planner.model import PlanModel
from npend.planner.nlp import MARGIN, W_RATE, Knots, endpoints, linear_guess, polish, solve
from npend.planner.search import BUDGET_S, POLISH_FACTOR, SOLVE_S, Result, candidates
from npend.planner.seeds import wiggle
from npend.planner.verify import check

ALT_DURATIONS = (2.5, 4.0)    # s
ALT_GUESSES = 3               # linear_guess, then wiggle keys 0 and 1
DUPLICATE_TOL = 0.05          # rad
DUPLICATE_GRID = 501          # points of normalised time on which motions are compared


def effort_cost(knots: Knots, f_max: float) -> float:
    """The planner's effort objective (`nlp.solve`, U = f / f_max) evaluated on `knots`: the
    trapezoidal integral of U^2 plus W_RATE times the summed squared force steps over the knot
    spacing."""
    t = np.asarray(knots.t, float)
    U = np.asarray(knots.f, float) / f_max
    d = (t[-1] - t[0]) / (len(t) - 1)
    return float(d * (np.sum(U ** 2) - (U[0] ** 2 + U[-1] ** 2) / 2) + W_RATE * np.sum(np.diff(U) ** 2) / d)


def _angles(k: Knots) -> np.ndarray:
    """Link angles on DUPLICATE_GRID points of normalised time, (DUPLICATE_GRID, n)."""
    t = np.asarray(k.t, float)
    x = np.asarray(k.x, float)
    n = x.shape[1] // 2 - 1
    s = np.linspace(0.0, 1.0, DUPLICATE_GRID)
    tt = (t - t[0]) / (t[-1] - t[0])
    return np.column_stack([np.interp(s, tt, x[:, 1 + i]) for i in range(n)])


def distance(a: Knots, b: Knots) -> float:
    """Largest link-angle difference, rad, between two motions compared on normalised time."""
    return float(np.abs(_angles(a) - _angles(b)).max())


def _guess(model: PlanModel, start, target, net, T: float, i: int, q0, qT) -> tuple[str, Knots]:
    """Guess i of a winding and duration: 0 is `linear_guess`, i >= 1 is `wiggle` key i - 1."""
    if i == 0:
        return "linear", linear_guess(q0, qT, T)
    j = i - 1
    key = zlib.crc32(repr((model.n, model.grade, start, target, net, T, j)).encode())   # as search._guesses
    return f"wiggle{j}", wiggle(model, q0, qT, T, key)


def alternatives(model: PlanModel, start, target, durations: Sequence[float] = ALT_DURATIONS,
                 guesses: int = ALT_GUESSES, extended: bool = False, solve_s: float | None = None,
                 budget_s: float | None = None, log: list | None = None) -> list[Result]:
    """Every distinct verified motion found for start -> target (see the module docstring),
    cheapest first by `effort_cost`.

    Attempts run guess by guess, then duration, then winding, so a budget cut drops the last
    wiggles first.  `solve_s` (default `SOLVE_S[n]`) limits each solve and POLISH_FACTOR times it
    each polish; no attempt starts after `budget_s` (default `BUDGET_S[n]`) of wall time.  Each
    Result has status "planned", its own knots, net, T (also as T_fastest), verdict, the guess's
    name as seed, its two solver calls as attempts and their wall time as seconds.  When `log` is
    given, one entry per attempt is appended to it: (T, net, guess, outcome) with outcome
    "solve failed: <status>", "polish failed: <status>", "check failed" or "verified".  A hold
    (start == target) returns [].
    """
    t0 = time.perf_counter()
    n = model.n
    start, target = tuple(int(v) for v in start), tuple(int(v) for v in target)
    if start == target:
        return []
    if guesses < 1:
        raise ValueError(f"guesses must be at least 1, got {guesses}")
    solve_s = SOLVE_S[n] if solve_s is None else solve_s
    budget_s = BUDGET_S[n] if budget_s is None else budget_s
    nets = candidates(start, target, extended)

    found: list[tuple[float, Result]] = []
    for i, T, net in itertools.product(range(guesses), durations, nets):
        if time.perf_counter() - t0 >= budget_s:
            break
        T = float(T)
        q0, qT = endpoints(start, target, net)
        name, g = _guess(model, start, target, net, T, i, q0, qT)
        a = solve(model, q0, qT, T, g, scales=MARGIN, time_limit=solve_s)
        calls = [(T, tuple(net), name, a.status, float(a.violation))]
        outcome = f"solve failed: {a.status}"
        if a.ok:
            p = polish(model, a, time_limit=POLISH_FACTOR * solve_s)
            calls.append((T, tuple(net), name + "+polish", p.status, float(p.violation)))
            outcome = f"polish failed: {p.status}"
            if p.ok:
                v = check(model, p.knots, MARGIN)
                outcome = "verified" if v.ok else "check failed"
                if v.ok:
                    r = Result(start=start, target=target, status="planned", net=tuple(net), T=T,
                               T_fastest=T, knots=p.knots, verdict=v, need={}, blocking=None, seed=name,
                               attempts=tuple(calls), seconds=a.seconds + p.seconds)
                    found.append((effort_cost(p.knots, model.f_max), r))
        if log is not None:
            log.append((T, tuple(net), name, outcome))

    kept: list[Result] = []
    for _, r in sorted(found, key=lambda cr: cr[0]):
        if all(distance(r.knots, k.knots) > DUPLICATE_TOL for k in kept):
            kept.append(r)
    return kept
