import jax
import jax.numpy as jnp
import pytest
from conftest import frictionless, rand_state
from ref import lagrangian_qdd

from npend.dynamics import kinetic, mass_matrix, potential, rk4, xdot
from npend.params import G, PHYS_DT, nominal


@pytest.mark.parametrize("n", [1, 2, 3])
def test_mass_matrix_matches_kinetic_hessian(n):
    _, p, _ = nominal(n, "mid"); q, qd = rand_state(n, 0)
    assert jnp.allclose(mass_matrix(p, q), jax.hessian(kinetic, 2)(p, q, qd), atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_matches_lagrangian(n):
    p = frictionless(nominal(n, "mid")[1])
    for seed in range(20):
        q, qd = rand_state(n, seed)
        tau = jax.random.normal(jax.random.key(100 + seed), (n + 1,))
        Q = tau.at[0].add(3.0)
        got = xdot(p, jnp.concatenate([q, qd]), 3.0, tau)[n + 1:]
        assert jnp.allclose(got, lagrangian_qdd(p, q, qd, Q), atol=1e-9)


def test_one_link_textbook():
    M, m, l, th, thd, u = 1.0, 0.1, 0.5, 0.7, -1.3, 2.0
    p = frictionless(nominal(1, "mid")[1])._replace(m_cart=jnp.array(M), m=jnp.array([m]), l=jnp.array([l]),
                                      c=jnp.array([l]), J=jnp.array([0.0]))
    xdd = (u + m * jnp.sin(th) * (l * thd**2 - G * jnp.cos(th))) / (M + m * jnp.sin(th)**2)
    thdd = (G * jnp.sin(th) - jnp.cos(th) * xdd) / l
    got = xdot(p, jnp.array([0.2, th, 0.4, thd]), u, jnp.zeros(2))
    assert jnp.allclose(got, jnp.array([0.4, thd, xdd, thdd]), atol=1e-12)


def test_energy_conserved():
    p = frictionless(nominal(3, "mid")[1]); q, qd = rand_state(3, 1)
    x0 = jnp.concatenate([q, qd])
    zero_tau = jnp.zeros(4)

    def step(x, _):
        x = rk4(p, x, 0.0, zero_tau, PHYS_DT)
        return x, kinetic(p, x[:4], x[4:]) + potential(p, x[:4])

    _, E = jax.lax.scan(step, x0, None, length=40_000)
    E = jnp.concatenate([jnp.atleast_1d(kinetic(p, q, qd) + potential(p, q)), E])
    scale = potential(p, jnp.zeros(4)) - potential(p, jnp.array([0, jnp.pi, jnp.pi, jnp.pi]))
    drift = jnp.abs(E - E[0]).max()
    assert drift < 1e-6 * scale


def test_outputs_are_float64():
    _, p, _ = nominal(2, "mid"); q, qd = rand_state(2, 0)
    assert xdot(p, jnp.concatenate([q, qd]), 0.0, jnp.zeros(3)).dtype == jnp.float64
