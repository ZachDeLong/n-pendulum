import jax
import jax.numpy as jnp


def rand_state(n, seed):
    """Random (q, qd): angles uniform in +-pi, cart position and velocities in +-3."""
    k1, k2 = jax.random.split(jax.random.key(seed))
    q = jax.random.uniform(k1, (n + 1,), minval=-jnp.pi, maxval=jnp.pi)
    q = q.at[0].set(0.0)
    qd = jax.random.uniform(k2, (n + 1,), minval=-3.0, maxval=3.0)
    return q, qd
