import jax
import jax.numpy as jnp
import pytest

import npend  # noqa: F401  (enables float64)
from npend.params import nominal


@pytest.fixture(scope="module")
def on_cpu():
    """Run a module's tests on the CPU: small physics checks compile and run faster there."""
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def rand_state(n, seed):
    """Random (q, qd): cart position 0, angles uniform in +-pi, velocities in +-3."""
    k1, k2 = jax.random.split(jax.random.key(seed))
    q = jax.random.uniform(k1, (n + 1,), minval=-jnp.pi, maxval=jnp.pi)
    q = q.at[0].set(0.0)
    qd = jax.random.uniform(k2, (n + 1,), minval=-3.0, maxval=3.0)
    return q, qd


def frictionless(p):
    """These parameters with every friction coefficient zeroed."""
    return p._replace(b_joint=p.b_joint * 0, mu_joint=p.mu_joint * 0,
                      b_cart=p.b_cart * 0, mu_cart=p.mu_cart * 0)


def point_mass_cartpole(M, m, l):
    """Frictionless one-link cart-pole: cart mass M, point mass m at the end of a massless rod l."""
    return frictionless(nominal(1, "mid")[1])._replace(
        m_cart=jnp.array(M), m=jnp.array([m]), l=jnp.array([l]),
        c=jnp.array([l]), J=jnp.array([0.0]))
