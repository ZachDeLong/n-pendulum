import jax
import jax.numpy as jnp

import npend  # noqa: F401  (enables float64)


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
