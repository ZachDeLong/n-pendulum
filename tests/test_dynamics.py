import jax
import jax.numpy as jnp
import pytest
from conftest import frictionless, point_mass_cartpole, rand_state
from ref import lagrangian_qdd

from npend.dynamics import com_positions, kinetic, mass_matrix, potential, rk4, xdot
from npend.params import G, PHYS_DT, nominal

pytestmark = pytest.mark.usefixtures("on_cpu")


@pytest.mark.parametrize("n", [1, 2, 3])
def test_mass_matrix_matches_kinetic_hessian(n):
    _, p, _ = nominal(n, "mid"); q, qd = rand_state(n, 0)
    assert jnp.allclose(mass_matrix(p, q), jax.hessian(kinetic, 2)(p, q, qd), atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_matches_lagrangian(n):
    p = frictionless(nominal(n, "mid")[1])

    def one(seed):
        q, qd = rand_state(n, seed)
        tau = jax.random.normal(jax.random.key(100 + seed), (n + 1,))
        Q = tau.at[0].add(3.0)
        return xdot(p, jnp.concatenate([q, qd]), 3.0, tau)[n + 1:], lagrangian_qdd(p, q, qd, Q)

    got, want = jax.jit(jax.vmap(one))(jnp.arange(20))
    assert got.shape == (20, n + 1)
    assert jnp.allclose(got, want, atol=1e-9)


def test_com_positions_two_links_by_hand():
    _, p, _ = nominal(2, "mid")
    p = p._replace(l=jnp.array([0.3, 0.25]), c=jnp.array([0.1, 0.2]))
    q = jnp.array([0.5, jnp.pi / 6, jnp.pi / 2])  # link 1 at 30 degrees, link 2 horizontal
    # link 1 centre: (0.5 + 0.1 sin 30, 0.1 cos 30); its far joint: (0.5 + 0.3 sin 30, 0.3 cos 30)
    # link 2 centre: that joint + (0.2, 0)
    want = jnp.array([[0.55, 0.08660254037844387],
                      [0.85, 0.25980762113533160]])
    assert jnp.allclose(com_positions(p, q), want, rtol=0, atol=1e-12)


def test_one_link_textbook():
    M, m, l, th, thd, u = 1.0, 0.1, 0.5, 0.7, -1.3, 2.0
    p = point_mass_cartpole(M, m, l)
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
