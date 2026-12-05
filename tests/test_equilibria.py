import itertools

import jax
import jax.numpy as jnp
import pytest
from conftest import point_mass_cartpole, rand_state
from ref import lagrangian_qdd

from npend.dynamics import (COULOMB_EPS_JOINT, equilibrium, friction, kinetic, linearize,
                            mass_matrix, potential, rk4, xdot)
from npend.params import G, PHYS_DT, nominal

pytestmark = pytest.mark.usefixtures("on_cpu")

ALL = [c for n in (1, 2, 3) for c in itertools.product((0, 1), repeat=n)]


@pytest.mark.parametrize("config", ALL)
def test_equilibria_are_fixed_points(config):
    n = len(config); _, p, _ = nominal(n, "mid")
    x = jnp.concatenate([equilibrium(config), jnp.zeros(n + 1)])
    assert jnp.allclose(xdot(p, x, 0.0, jnp.zeros(n + 1)), 0, atol=1e-12)


@pytest.mark.parametrize("config", ALL)
def test_unstable_mode_count(config):
    _, p, _ = nominal(len(config), "mid")
    p = p._replace(b_joint=p.b_joint * 0, b_cart=p.b_cart * 0)
    A, _ = linearize(p, config)
    assert int((jnp.linalg.eigvals(A).real > 1e-6).sum()) == sum(config)


@pytest.mark.parametrize("config", ALL)
def test_linearization_matches_reference(config):
    n = len(config); _, p, _ = nominal(n, "mid")
    q0 = equilibrium(config)

    def q_visc(qd):  # viscous-only generalized force, written out independently
        b = p.b_joint
        phid = jnp.stack([qd[1 + i] - (qd[i] if i > 0 else 0.0) for i in range(n)])
        tau = [-b[i] * phid[i] for i in range(n)] + [0.0]
        return jnp.stack([-p.b_cart * qd[0]] + [tau[i] - tau[i + 1] for i in range(n)])

    def qdd(q, qd):
        return lagrangian_qdd(p, q, qd, q_visc(qd))

    qd0 = jnp.zeros(n + 1)
    dq = jax.jacfwd(qdd, 0)(q0, qd0)
    dqd = jax.jacfwd(qdd, 1)(q0, qd0)
    A, _ = linearize(p, config)
    assert jnp.allclose(A[n + 1:, :n + 1], dq, atol=1e-7)
    assert jnp.allclose(A[n + 1:, n + 1:], dqd, atol=1e-7)
    assert jnp.allclose(A[:n + 1, :n + 1], 0)
    assert jnp.allclose(A[:n + 1, n + 1:], jnp.eye(n + 1))


@pytest.mark.parametrize("config", ALL)
def test_input_matrix(config):
    n = len(config); _, p, _ = nominal(n, "mid")
    _, B = linearize(p, config)
    e0 = jnp.zeros(n + 1).at[0].set(1.0)
    assert B.shape == (2 * n + 2,)
    assert (B[:n + 1] == 0).all()
    assert jnp.allclose(B[n + 1:], jnp.linalg.solve(mass_matrix(p, equilibrium(config)), e0),
                        rtol=1e-12, atol=1e-12)


def test_upright_pole_point_mass():
    M, m, l = 1.0, 0.1, 0.5
    p = point_mass_cartpole(M, m, l)
    A, _ = linearize(p, (1,))
    assert jnp.isclose(jnp.linalg.eigvals(A).real.max(), jnp.sqrt(G * (M + m) / (M * l)), rtol=1e-9)


def test_joint_friction_acts_on_relative_velocity():
    _, p, _ = nominal(3, "mid"); w = 2.0
    f = friction(p, jnp.array([0.0, w, w, w]))
    tau1 = -(p.b_joint[0] * w + p.mu_joint[0] * jnp.tanh(w / COULOMB_EPS_JOINT))
    assert jnp.allclose(f, jnp.array([0.0, tau1, 0.0, 0.0]), atol=1e-12)


def test_coulomb_couples_neighbouring_links():
    _, p, _ = nominal(3, "mid")
    p = p._replace(b_joint=p.b_joint * 0, b_cart=p.b_cart * 0)
    assert jnp.allclose(p.mu_joint, 1e-3) and COULOMB_EPS_JOINT == 1e-2
    # Only link 2 turns, at w = 1 rad/s: relative joint speeds phid = [0, w, -w].
    # tau_i = -mu_i tanh(phid_i / eps) = [0, -1e-3, +1e-3]  (tanh(100) == 1 in float64)
    # Q_i = tau_i - tau_{i+1}: Q_1 = 0 + 1e-3, Q_2 = -1e-3 - 1e-3, Q_3 = 1e-3; cart at rest: 0.
    f = friction(p, jnp.array([0.0, 0.0, 1.0, 0.0]))
    assert jnp.allclose(f, jnp.array([0.0, 1e-3, -2e-3, 1e-3]), rtol=0, atol=1e-15)


def test_friction_dissipates():
    n = 3
    _, p, _ = nominal(n, "mid"); q, qd = rand_state(n, 2)
    zero_tau = jnp.zeros(n + 1)

    def energy(x):
        return kinetic(p, x[:n + 1], x[n + 1:]) + potential(p, x[:n + 1])

    def step(x, _):
        x = rk4(p, x, 0.0, zero_tau, PHYS_DT)
        return x, energy(x)

    x0 = jnp.concatenate([q, qd])
    _, E = jax.lax.scan(step, x0, None, length=20_000)
    E = jnp.concatenate([energy(x0)[None], E])
    assert jnp.diff(E).max() <= 1e-9
    assert E[-1] < E[0]
