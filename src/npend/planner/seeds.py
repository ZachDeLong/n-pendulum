"""Initial guesses for a trajectory solve: earlier solutions reshaped, and randomized cart motions.

Uses numpy, and of npend only the planner model and nlp; it adds no JAX use of its own.
Importing it still loads `jax`, through `npend/__init__.py`; worker processes are kept off the
GPU by the environment `batch` sets for them, not by this module.
"""

import math
from typing import NamedTuple

import numpy as np

from npend.planner.model import PlanModel
from npend.planner.nlp import H_TARGET, Knots, linear_guess

TRACK_GUESS = 0.7   # fraction of the track half-length a guess's cart motion may use


class Source(NamedTuple):
    """An earlier solution offered as an initial guess."""
    name: str                    # "lower_n" | "other_grade" | "reverse" | "probe"
    net: tuple[int, ...]
    knots: Knots


def _split(x: np.ndarray) -> int:
    """n + 1, the number of positions in a state of width 2n + 2."""
    return x.shape[1] // 2


def adapt(src: Knots, q0, qT, T: float, h: float = H_TARGET, *,
          track_half: float | None = None) -> Knots:
    """`src` stretched in time onto [0, T], then corrected to run from q0 to qT exactly.

    Velocities are scaled by the stretch; the force is kept.  The correction added to the
    positions is linear in time.  With `track_half` given, the cart motion is scaled down
    when it would exceed TRACK_GUESS of it.
    """
    q0, qT = np.asarray(q0, dtype=float), np.asarray(qT, dtype=float)
    n1 = len(q0)
    st = np.asarray(src.t, dtype=float) - float(src.t[0])
    sx = np.asarray(src.x, dtype=float)
    if sx.shape[1] != 2 * n1:
        raise ValueError(f"source state width {sx.shape[1]} does not match {n1} positions")
    stretch = T / st[-1]

    t = linear_guess(q0, qT, T, h).t
    tau = t / stretch
    x = np.column_stack([np.interp(tau, st, sx[:, j]) for j in range(sx.shape[1])])
    x[:, n1:] /= stretch
    f = np.interp(tau, st, np.asarray(src.f, dtype=float))

    if track_half is not None:
        peak, lim = float(np.abs(x[:, 0]).max()), TRACK_GUESS * track_half
        if peak > lim:
            x[:, 0] *= lim / peak
            x[:, n1] *= lim / peak

    d0, d1 = q0 - x[0, :n1], qT - x[-1, :n1]
    x[:, :n1] += d0 + (t / T)[:, None] * (d1 - d0)
    x[:, n1:] += (d1 - d0) / T
    return Knots(t=t, x=x, f=f)


def pad_link(src: Knots, a0: float, aT: float) -> Knots:
    """`src` with one more link appended, its angle linear in time from a0 to aT."""
    sx = np.asarray(src.x, dtype=float)
    n1 = _split(sx)
    t = np.asarray(src.t, dtype=float)
    T = t[-1] - t[0]
    a = a0 + (t - t[0]) / T * (aT - a0)
    ad = np.full_like(t, (aT - a0) / T)
    x = np.column_stack([sx[:, :n1], a, sx[:, n1:], ad])
    return Knots(t=t.copy(), x=x, f=np.asarray(src.f, dtype=float).copy())


def reverse(src: Knots) -> Knots:
    """The same path run backwards: positions in reverse order, velocities negated, force kept."""
    sx = np.asarray(src.x, dtype=float)
    n1 = _split(sx)
    t = np.asarray(src.t, dtype=float)
    x = sx[::-1].copy()
    x[:, n1:] *= -1
    return Knots(t=t[-1] - t[::-1], x=x, f=np.asarray(src.f, dtype=float)[::-1].copy())


def mirror(src: Knots) -> Knots:
    """The left-right mirror image: cart position, angles, velocities and force negated."""
    xd = None if src.xd is None else -np.asarray(src.xd, dtype=float)
    return Knots(t=np.asarray(src.t, dtype=float).copy(), x=-np.asarray(src.x, dtype=float),
                 f=-np.asarray(src.f, dtype=float), xd=xd)


def wiggle(model: PlanModel, q0, qT, T: float, key: int, h: float = H_TARGET) -> Knots:
    """`linear_guess` plus a cart motion A sin(2 pi j t / T) and the force it needs on the total mass.

    A is uniform in 0.2 to 0.7 of TRACK_GUESS * track_half and j is 1, 2 or 3, both drawn from
    `numpy.random.default_rng(key)`.
    """
    g = linear_guess(q0, qT, T, h)
    rng = np.random.default_rng(key)
    A = rng.uniform(0.2, 0.7) * TRACK_GUESS * model.track_half
    j = int(rng.integers(1, 4))
    w = 2 * math.pi * j / T
    x = g.x.copy()
    x[:, 0] += A * np.sin(w * g.t)
    x[:, model.n + 1] += A * w * np.cos(w * g.t)
    mass = model.m_cart + sum(model.m)
    f = -mass * A * w ** 2 * np.sin(w * g.t)
    return Knots(t=g.t, x=x, f=f)
