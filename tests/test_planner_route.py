import numpy as np
import pytest

from npend.planner.library import Reference
from npend.planner.route import best_routes, join


def _ref(start, target, x0, x1, net, K=4, dt=0.01, cart_end=0.0):
    """A straight-line stand-in for a reference: at rest at both ends."""
    n = len(start)
    s = np.linspace(0.0, 1.0, K + 1)[:, None]
    q = np.concatenate([[0.0], x0]) * (1 - s) + np.concatenate([[cart_end], x1]) * s
    x = np.concatenate([q, np.zeros((K + 1, n + 1))], axis=1)
    return Reference(tuple(start), tuple(target), tuple(net), x, np.arange(1.0, K + 1), dt)


def test_join_chains_the_legs_with_a_dwell():
    pi = np.pi
    a = _ref((0, 0), (1, 0), [pi, pi], [2 * pi, pi], (1, 0), cart_end=0.3)       # ends a turn on, cart at 0.3
    b = _ref((1, 0), (1, 1), [0.0, pi], [0.0, 0.0], (0, -1), K=3)                  # starts at angle 0, cart at 0
    r = join([a, b], dwell_s=0.02)
    assert (r.start, r.target, r.net, r.control_dt) == ((0, 0), (1, 1), (1, -1), 0.01)
    assert r.x.shape == (4 + 2 + 3 + 1, 6) and r.f.shape == (9,)
    assert np.array_equal(r.x[:5], a.x) and np.array_equal(r.f[:4], a.f)
    assert np.allclose(r.x[5:7], a.x[-1]) and np.array_equal(r.f[4:6], [0.0, 0.0])
    assert np.allclose(r.x[6:, 0], 0.3)                                            # the cart carries on from 0.3
    assert np.allclose(r.x[6:, 1], 2 * pi) and np.isclose(r.x[-1, 2], 0.0)         # a whole turn added to the first link only
    assert np.array_equal(r.f[6:], b.f)
    assert np.array_equal(join([a]).x, a.x)


def test_join_refuses_legs_that_do_not_meet():
    pi = np.pi
    a = _ref((0, 0), (1, 0), [pi, pi], [2 * pi, pi], (1, 0))
    with pytest.raises(ValueError, match="does not start at 10"):
        join([a, _ref((0, 0), (1, 1), [pi, pi], [0.0, 0.0], (0, 0))])
    with pytest.raises(ValueError, match="control_dt"):
        join([a, _ref((1, 0), (1, 1), [0.0, pi], [0.0, 0.0], (0, -1), dt=0.02)])
    off = _ref((1, 0), (1, 1), [0.0, pi + 0.01], [0.0, 0.0], (0, -1))              # 0.01 rad from the end of `a`
    with pytest.raises(ValueError, match="from the end of the leg before"):
        join([a, off])
    with pytest.raises(ValueError, match="no legs"):
        join([])


def test_best_routes_takes_the_chain_with_the_highest_product():
    A, B, C, D = (0, 0), (0, 1), (1, 0), (1, 1)
    rate = {(A, B): 0.2, (A, C): 1.0, (C, B): 0.97, (A, D): 0.99, (D, C): 1.0, (B, A): 0.9, (C, A): 1.0, (B, C): 0.99}
    routes = best_routes(rate)
    assert routes[(A, B)] == (A, C, B)                       # 0.97 against 0.2 direct
    assert routes[(A, C)] == (A, C)
    assert routes[(B, A)] == (B, C, A)                       # 0.99 against 0.9
    assert routes[(A, D)] == (A, D)
    assert (D, A) in routes and routes[(D, A)] == (D, C, A)  # no direct leg is rated
    assert (D, B) in routes and routes[(D, B)] == (D, C, B)
    assert (B, D) in routes and routes[(B, D)] == (B, C, A, D)
    assert best_routes(rate, max_legs=2)[(B, D)] == (B, A, D)
    assert (D, B) not in best_routes(rate, max_legs=1)
    assert best_routes(rate, min_gain=0.1)[(B, A)] == (B, A)  # a gain of 0.09 is not worth a leg


def test_best_routes_keeps_the_shorter_chain_on_a_tie():
    A, B, C = (0,), (1,), (2,)
    rate = {(A, B): 1.0, (A, C): 1.0, (C, B): 1.0, (B, A): 1.0, (B, C): 1.0, (C, A): 1.0}
    assert all(len(path) == 2 for path in best_routes(rate).values())
