import dataclasses
import itertools
import pickle

import jax.numpy as jnp
import numpy as np
import pytest

import npend  # noqa: F401  (enables float64)
from npend.dynamics import COULOMB_EPS_CART, COULOMB_EPS_JOINT, equilibrium, xdot
from npend.params import DESIGN_B, nominal
from npend.planner.model import (PLAN_EPS_CART, PLAN_EPS_JOINT, SIM_EPS_CART, SIM_EPS_JOINT,
                                 from_nominal, xdot_fn)

pytestmark = pytest.mark.usefixtures("on_cpu")

WIDTHS = [(PLAN_EPS_JOINT, PLAN_EPS_CART), (COULOMB_EPS_JOINT, COULOMB_EPS_CART)]


@pytest.mark.parametrize("ej, ec", WIDTHS)
@pytest.mark.parametrize("grade", ["hobby", "mid", "lab"])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_matches_simulator(n, grade, ej, ec):
    _, p, hw = nominal(n, grade)
    fn = xdot_fn(dataclasses.replace(from_nominal(n, grade), eps_joint=ej, eps_cart=ec))
    rng = np.random.default_rng(n)
    for i in range(200):
        q = rng.uniform(-2 * np.pi, 2 * np.pi, n + 1)
        scale = 10.0 ** rng.uniform(-4, 0)          # velocities from deep inside the tanh to far outside
        qd = scale * rng.uniform(-1, 1, n + 1) * np.array([float(hw.v_max)] + [20.0] * n)
        f = rng.uniform(-1, 1) * float(hw.f_max)
        x = np.concatenate([q, qd])
        want = np.asarray(xdot(p, jnp.asarray(x), f, jnp.zeros(n + 1), ej, ec))
        got = np.asarray(fn(x, f)).ravel()
        assert np.allclose(got, want, rtol=1e-9, atol=1e-9), i


def test_width_argument_matters_only_at_low_speed():
    _, p, _ = nominal(2, "mid"); tau = jnp.zeros(3)
    fast = jnp.array([0.0, 0.3, 2.0, 1.0, 9.0, -9.0]); slow = fast.at[3:].set(jnp.array([0.02, 0.2, -0.2]))
    assert jnp.allclose(xdot(p, fast, 1.0, tau), xdot(p, fast, 1.0, tau, PLAN_EPS_JOINT, PLAN_EPS_CART), atol=1e-6)
    assert not jnp.allclose(xdot(p, slow, 1.0, tau), xdot(p, slow, 1.0, tau, PLAN_EPS_JOINT, PLAN_EPS_CART), atol=1e-3)


def test_sim_widths_match_the_simulator():
    assert (SIM_EPS_JOINT, SIM_EPS_CART) == (COULOMB_EPS_JOINT, COULOMB_EPS_CART)


def test_plan_model_is_plain_and_picklable():
    m = from_nominal(3, "lab")
    assert pickle.loads(pickle.dumps(m)) == m
    assert all(type(v) in (int, float, str, tuple) for v in dataclasses.asdict(m).values())
    assert m.f_max == pytest.approx(108.75) and m.control_dt == 5e-4 and m.track_half == 1.0


def test_from_nominal_joint_friction():
    m = from_nominal(2, "lab", joint_friction=0.02)
    assert m.mu_joint == pytest.approx((2e-5, 2e-5)) and from_nominal(2, "lab").mu_joint == pytest.approx((1e-3, 1e-3))


def test_from_nominal_design_b():
    m = from_nominal(3, "lab", **DESIGN_B)
    _, p, hw = nominal(3, "lab", **DESIGN_B)
    assert m.m == pytest.approx(tuple(float(v) for v in p.m)) and m.m[-1] == pytest.approx(0.32)
    assert m.c == pytest.approx(tuple(float(v) for v in p.c)) and m.J == pytest.approx(tuple(float(v) for v in p.J))
    assert m.f_max == pytest.approx(float(hw.f_max)) and m.mu_joint == pytest.approx((3e-4,) * 3)


@pytest.mark.parametrize("config", [c for n in (1, 2, 3) for c in itertools.product((0, 1), repeat=n)])
def test_equilibria_are_fixed_points(config):
    n = len(config); fn = xdot_fn(from_nominal(n, "mid"))
    x = np.concatenate([np.asarray(equilibrium(config)), np.zeros(n + 1)])
    assert np.abs(np.asarray(fn(x, 0.0))).max() < 1e-12
