"""One trajectory solve: Hermite-Simpson direct collocation for one transition, solved by IPOPT.

Uses numpy and casadi, and of npend only the planner model; it adds no JAX use of its own.
Importing it still loads `jax`, through `npend/__init__.py`; worker processes are kept off the
GPU by the environment `batch` sets for them, not by this module.
"""

import dataclasses
import math
import time
from dataclasses import dataclass
from typing import NamedTuple

import casadi as ca
import numpy as np

from npend.planner.model import SIM_EPS_CART, SIM_EPS_JOINT, PlanModel, xdot_fn

H_TARGET = 0.02        # s between knots
POLISH_H = 0.01        # s between knots in the polish solve
W_RATE = 1e-3          # s^2, weight on the force rate
VIOLATION_TOL = 1e-6

THETA_MAX = 8 * math.pi    # rad
RATE_MAX = 100.0           # rad/s
FREE_RANGE = (0.05, 20.0)  # bounds on a freed limit fraction (or the common factor k)
PROBE_WEIGHT = 1e-3        # weight on the effort cost when limits are free
OK_STATUSES = ("Solve_Succeeded", "Solved_To_Acceptable_Level")
LIMIT_NAMES = ("force", "speed", "track")


class Limits(NamedTuple):
    """Fractions of the grade's force limit, top speed and track half-length."""
    force: float
    speed: float
    track: float


MARGIN = Limits(0.8, 0.8, 0.7)
FULL = Limits(1.0, 1.0, 1.0)


@dataclass(frozen=True)
class Knots:
    t: np.ndarray                 # (N+1,) seconds from 0 to T
    x: np.ndarray                 # (N+1, 2n+2)
    f: np.ndarray                 # (N+1,) newtons, linear between knots
    xd: np.ndarray | None = None  # (N+1, 2n+2) state derivative at the knots; set by solve


@dataclass(frozen=True)
class Attempt:
    ok: bool            # solver reported success, violation <= VIOLATION_TOL, everything finite
    status: str         # IPOPT return status, "Invalid_Guess", or "CasADi_Exception: <type>: <text>"
    violation: float    # largest constraint violation at the returned point
    cost: float
    iters: int
    seconds: float
    knots: Knots        # the returned point, feasible or not
    scales: Limits      # limits the returned point was solved under


def endpoints(start: tuple[int, ...], target: tuple[int, ...],
              net: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """(q0, qT) for a transition: link i turns by net[i] * pi from its start equilibrium angle.

    Link up (config 1) is theta = 0, down (config 0) is theta = pi; the cart is at 0.  net[i]
    must be odd exactly when link i changes between up and down.
    """
    if not len(start) == len(target) == len(net):
        raise ValueError(f"lengths differ: start {start}, target {target}, net {net}")
    for i, (s, g, k) in enumerate(zip(start, target, net)):
        if (k % 2 == 1) != (s != g):
            raise ValueError(f"link {i + 1}: net {k} has the wrong parity for {s} -> {g}")
    a0 = np.array([math.pi * (1 - s) for s in start], dtype=float)
    q0 = np.concatenate([[0.0], a0])
    qT = np.concatenate([[0.0], a0 + math.pi * np.asarray(net, dtype=float)])
    return q0, qT


def _intervals(T: float, h: float) -> int:
    return max(1, math.ceil(T / h - 1e-9))   # tolerance: 2.0 / 0.02 must give 100, not 101


def linear_guess(q0: np.ndarray, qT: np.ndarray, T: float, h: float = H_TARGET) -> Knots:
    """Positions linear in time from q0 to qT, the matching constant velocity, zero force."""
    q0, qT = np.asarray(q0, dtype=float), np.asarray(qT, dtype=float)
    t = np.linspace(0.0, T, _intervals(T, h) + 1)
    s = (t / T)[:, None]
    q = q0 + s * (qT - q0)
    qd = np.broadcast_to((qT - q0) / T, q.shape)
    return Knots(t=t, x=np.hstack([q, qd]), f=np.zeros_like(t))


def _check_free(free: frozenset[str]) -> None:
    if "all" in free:
        if len(free) != 1:
            raise ValueError(f'"all" must be freed alone, got {sorted(free)}')
    elif not set(free) <= set(LIMIT_NAMES):
        raise ValueError(f"unknown limit names: {sorted(set(free) - set(LIMIT_NAMES))}")


def _resample(guess: Knots, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gt = np.asarray(guess.t, dtype=float)
    gx = np.asarray(guess.x, dtype=float)
    x = np.column_stack([np.interp(t, gt, gx[:, j]) for j in range(gx.shape[1])])
    f = np.interp(t, gt, np.asarray(guess.f, dtype=float))
    return x, f


def solve(model: PlanModel, q0, qT, T: float, guess: Knots, scales: Limits = MARGIN,
          free: frozenset[str] = frozenset(), time_limit: float = 60.0,
          h: float = H_TARGET) -> Attempt:
    """Minimum-effort motion from rest at q0 to rest at qT in T seconds, within the limits.

    With limits in `free`, those fractions become unknowns and the cost is their sum (a probe
    for how much of each limit the transition needs).  Never raises for a failed solve.
    """
    t_start = time.perf_counter()
    _check_free(free)
    scales = Limits(*map(float, scales))

    if not all(np.isfinite(np.asarray(a, dtype=float)).all() for a in (guess.t, guess.x, guess.f)):
        return Attempt(ok=False, status="Invalid_Guess", violation=math.inf, cost=math.nan,
                       iters=0, seconds=time.perf_counter() - t_start, knots=guess, scales=scales)

    n, f_max = model.n, model.f_max
    nx = 2 * n + 2
    N = _intervals(T, h)
    d = T / N
    t = np.linspace(0.0, T, N + 1)
    xg, fg = _resample(guess, t)

    # Decision variables: per knot [x_k; u_k] (column-major, so knots are interleaved), then
    # the freed limit fractions (or the common factor k).
    W = ca.MX.sym("W", nx + 1, N + 1)
    X, U = W[:nx, :], W[nx, :]
    n_free = len(free)
    S = ca.MX.sym("S", n_free)
    w = ca.vertcat(ca.vec(W), S)

    names = [name for name in LIMIT_NAMES if name in free]
    if "all" in free:
        frac = {name: S[0] * getattr(scales, name) for name in LIMIT_NAMES}
        s_init = [1.0]
    else:
        frac = {name: getattr(scales, name) for name in LIMIT_NAMES}
        frac.update({name: S[i] for i, name in enumerate(names)})
        s_init = [getattr(scales, name) for name in names]
    Fl = frac["force"]
    Vl = frac["speed"] * model.v_max
    Xl = frac["track"] * model.track_half

    # Hermite-Simpson collocation, compressed form; force linear between knots.
    fn = xdot_fn(model)
    G = fn.map(N + 1)(X, U * f_max)
    x_mid = (X[:, :-1] + X[:, 1:]) / 2 + d / 8 * (G[:, :-1] - G[:, 1:])
    u_mid = (U[0, :-1] + U[0, 1:]) / 2
    G_mid = fn.map(N)(x_mid, u_mid * f_max)
    defect = X[:, 1:] - X[:, :-1] - d / 6 * (G[:, :-1] + 4 * G_mid + G[:, 1:])

    g = [ca.vec(defect)]
    lbg = [np.zeros(nx * N)]
    ubg = [np.zeros(nx * N)]

    def add(expr, lo, hi):
        g.append(ca.vec(expr))
        lbg.append(np.full(N + 1, lo))
        ubg.append(np.full(N + 1, hi))

    vel = X[n + 1, :]
    slope = U + Fl * vel / Vl                    # the motor's force-speed lines, restricted to |v| <= V
    add(slope - Fl, -np.inf, 0.0)
    add(slope + Fl, 0.0, np.inf)

    # Box limits: plain variable bounds when fixed, constraint rows when free.
    lbW = np.full((nx + 1, N + 1), -np.inf)
    ubW = np.full((nx + 1, N + 1), np.inf)
    lbW[1:n + 1], ubW[1:n + 1] = -THETA_MAX, THETA_MAX
    lbW[n + 2:nx], ubW[n + 2:nx] = -RATE_MAX, RATE_MAX
    for row, lim in ((0, Xl), (n + 1, Vl), (nx, Fl)):
        if isinstance(lim, ca.MX):
            z = W[row, :]
            add(lim - z, 0.0, np.inf)
            add(lim + z, 0.0, np.inf)
        else:
            lbW[row], ubW[row] = -lim, lim

    # Boundary conditions: at rest at q0 and qT, zero force at both ends.
    for k, q in ((0, q0), (N, qT)):
        lbW[:nx, k] = ubW[:nx, k] = np.concatenate([np.asarray(q, dtype=float), np.zeros(n + 1)])
        lbW[nx, k] = ubW[nx, k] = 0.0

    lbx = np.concatenate([lbW.ravel(order="F"), np.full(n_free, FREE_RANGE[0])])
    ubx = np.concatenate([ubW.ravel(order="F"), np.full(n_free, FREE_RANGE[1])])
    x0 = np.concatenate([np.vstack([xg.T, fg[None, :] / f_max]).ravel(order="F"), s_init])

    effort = d * (ca.sumsqr(U) - (U[0, 0] ** 2 + U[0, N] ** 2) / 2) \
        + W_RATE * ca.sumsqr(U[0, 1:] - U[0, :-1]) / d
    J = ca.sum1(S) + PROBE_WEIGHT * effort if n_free else effort

    g = ca.vertcat(*g)
    lbg, ubg = np.concatenate(lbg), np.concatenate(ubg)
    opts = {
        "expand": True, "print_time": False, "error_on_fail": False,
        "ipopt": {
            "max_iter": 3000, "max_wall_time": float(time_limit), "tol": 1e-8,
            "acceptable_tol": 1e-6, "acceptable_iter": 10, "mu_strategy": "adaptive",
            "print_level": 0, "sb": "yes",
        },
    }

    wsol, iters = x0, 0
    try:
        solver = ca.nlpsol("collocation", "ipopt", {"x": w, "f": J, "g": g}, opts)
        sol = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        stats = solver.stats()
    except Exception as exc:  # a CasADi or IPOPT error is a failed attempt, not a crash
        status = f"CasADi_Exception: {type(exc).__name__}: {exc}"
    else:
        wsol = np.asarray(sol["x"], dtype=float).ravel()
        status = str(stats.get("return_status", "Unknown"))
        iters = int(stats.get("iter_count", 0))

    # Judge the returned point ourselves: violation of every constraint and bound.
    out = ca.Function("judge", [w], [J, g])
    try:
        Jv, gv = out(wsol)
        cost = float(Jv)
        gv = np.asarray(gv, dtype=float).ravel()
        viol = max(np.max(lbg - gv, initial=0.0), np.max(gv - ubg, initial=0.0),
                   np.max(lbx - wsol, initial=0.0), np.max(wsol - ubx, initial=0.0))
        finite = np.isfinite(wsol).all() and np.isfinite(gv).all() and math.isfinite(cost)
    except Exception:
        cost, viol, finite = math.nan, math.inf, False
    if not finite or not math.isfinite(viol):
        viol = math.inf

    Wsol = wsol[:(nx + 1) * (N + 1)].reshape((nx + 1, N + 1), order="F")
    xs, us = Wsol[:nx].T.copy(), Wsol[nx].copy()
    xd = np.asarray(fn.map(N + 1)(xs.T, us[None, :] * f_max), dtype=float).T
    s = wsol[(nx + 1) * (N + 1):]
    if not free:
        solved = scales
    elif "all" in free:
        solved = Limits(*(float(s[0]) * v for v in scales))
    else:
        solved = scales._replace(**{name: float(s[i]) for i, name in enumerate(names)})

    ok = bool(status in OK_STATUSES and viol <= VIOLATION_TOL and finite
              and np.isfinite(xd).all())
    return Attempt(ok=ok, status=status, violation=float(viol), cost=cost, iters=iters,
                   seconds=time.perf_counter() - t_start,
                   knots=Knots(t=t, x=xs, f=us * f_max, xd=xd), scales=solved)


def polish(model: PlanModel, attempt: Attempt, time_limit: float = 60.0) -> Attempt:
    """Re-solve a successful attempt with the simulator's friction widths at h = POLISH_H.

    Same endpoints (the first and last knot positions), duration and limits, nothing free,
    warm-started from the attempt's knots.  The wide widths of the search solve smooth Coulomb
    friction enough that the plan drifts in the simulator; this narrows them.
    """
    if not attempt.ok:
        raise ValueError(f"cannot polish a failed attempt (status {attempt.status!r})")
    k = attempt.knots
    n1 = model.n + 1
    narrow = dataclasses.replace(model, eps_joint=SIM_EPS_JOINT, eps_cart=SIM_EPS_CART)
    return solve(narrow, k.x[0, :n1], k.x[-1, :n1], float(k.t[-1]), k, scales=attempt.scales,
                 time_limit=time_limit, h=POLISH_H)
