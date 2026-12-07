import functools
import itertools

import pytest

from npend.planner.alternatives import ALT_DURATIONS, DUPLICATE_TOL, alternatives, distance, effort_cost
from npend.planner.model import from_nominal

pytestmark = pytest.mark.usefixtures("on_cpu")


@functools.cache
def _one_link(durations=ALT_DURATIONS, guesses=3):
    return alternatives(from_nominal(1, "mid"), (0,), (1,), durations=durations, guesses=guesses)


def test_alternatives_are_verified_and_distinct():
    rs = _one_link()
    assert len(rs) >= 2
    assert all(r.status == "planned" and r.verdict.ok and r.T in ALT_DURATIONS for r in rs)
    for a, b in itertools.combinations(rs, 2):
        assert distance(a.knots, b.knots) > DUPLICATE_TOL
    costs = [effort_cost(r.knots, from_nominal(1, "mid").f_max) for r in rs]
    assert costs == sorted(costs)                           # documented: cheapest first


def test_one_duration_and_one_guess_give_a_motion():
    rs = _one_link(durations=(2.0,), guesses=1)
    assert len(rs) >= 1 and all(r.verdict.ok and r.T == 2.0 and r.seed == "linear" for r in rs)
