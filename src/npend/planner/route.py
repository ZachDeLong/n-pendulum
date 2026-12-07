"""Routes: a transition done as a chain of library transitions through waypoint configurations.

Some transitions have no direct motion that survives the parameter spread (three links, lab,
joint friction 0.02: 101 -> 111 succeeds in 19% of trials at best), while each leg of a detour
through another configuration (101 -> 000 -> 111) is reliable.  `join` makes one reference of the
legs, with a dwell at rest at each waypoint, for the tracker to follow like any other reference.
`best_routes` picks, from the success rates of the direct transitions, the chain whose product of
rates is highest.
"""

from itertools import permutations
from typing import Mapping, Sequence

import numpy as np

from npend.planner.library import Config, Reference, shift_to, transition_id

JOIN_TOL = 1e-3            # largest difference of a leg's start state from the end of the one before (rad, rad/s, m/s)
DWELL_S = 0.5              # s at rest at a waypoint
MAX_LEGS = 3
MIN_GAIN = 0.01            # a longer chain is taken only if its product of rates is higher by more than this


def join(refs: Sequence[Reference], dwell_s: float = DWELL_S) -> Reference:
    """One reference that follows `refs` one after the other, resting `dwell_s` at each waypoint.

    Each leg is moved to start where the one before ended: whole turns on the link angles
    (`shift_to`) and the cart position.  Raises ValueError when a leg does not start at the
    configuration the one before ends at, the control rates differ, or the end and start states
    differ by more than JOIN_TOL after the move (the legs are expected to start and end at rest).
    """
    if not refs:
        raise ValueError("no legs")
    first = refs[0]
    n, dt = len(first.start), first.control_dt
    dwell = round(dwell_s / dt)
    xs, fs, net = [np.asarray(first.x, dtype=float)], [np.asarray(first.f, dtype=float)], np.asarray(first.net)
    target = first.target
    for ref in refs[1:]:
        if tuple(ref.start) != tuple(target):
            raise ValueError(f"{transition_id(ref.start, ref.target)} does not start at {''.join(map(str, target))}")
        if not np.isclose(ref.control_dt, dt):
            raise ValueError(f"control_dt {ref.control_dt} != {dt}")
        end = xs[-1][-1]
        leg = shift_to(ref, end[:n + 1])
        x = np.array(leg.x, dtype=float)
        x[:, 0] += end[0] - x[0, 0]
        gap = np.abs(x[0] - end).max()
        if gap > JOIN_TOL:
            raise ValueError(f"{transition_id(ref.start, ref.target)} starts {gap:.2g} from the end of the leg before")
        xs += [np.tile(x[0], (dwell, 1)), x[1:]]
        fs += [np.zeros(dwell), np.asarray(leg.f, dtype=float)]
        net = net + np.asarray(leg.net)
        target = ref.target
    return Reference(tuple(first.start), tuple(target), tuple(int(v) for v in net), np.concatenate(xs),
                     np.concatenate(fs), dt)


def best_routes(rate: Mapping[tuple[Config, Config], float], max_legs: int = MAX_LEGS,
                min_gain: float = MIN_GAIN) -> dict[tuple[Config, Config], tuple[Config, ...]]:
    """For every ordered pair of the configurations in `rate` (success rate of each direct
    transition): the chain of configurations (start, ..., target), at most `max_legs` legs, with
    the highest product of rates.  A chain with more legs replaces a shorter one only when its
    product is higher by more than `min_gain`; a pair without any chain of rated legs is left out.
    """
    configs = sorted({c for pair in rate for c in pair})
    out = {}
    for s in configs:
        for t in configs:
            if s == t:
                continue
            others = [c for c in configs if c not in (s, t)]
            best, best_p = None, -1.0
            for legs in range(1, max_legs + 1):               # fewer legs first: they keep ties
                for mid in permutations(others, legs - 1):
                    path = (s, *mid, t)
                    if any(pair not in rate for pair in zip(path, path[1:])):
                        continue
                    p = float(np.prod([rate[pair] for pair in zip(path, path[1:])]))
                    if best is None or p > best_p + (min_gain if len(path) > len(best) else 0.0):
                        best, best_p = path, p
            if best is not None:
                out[(s, t)] = best
    return out
