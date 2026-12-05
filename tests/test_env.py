def test_x64_enabled():
    import npend, jax.numpy as jnp
    assert jnp.ones(1).dtype == jnp.float64


def test_gpu_visible():
    import jax
    assert jax.devices()[0].platform == "gpu"
