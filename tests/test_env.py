def test_x64_enabled():
    import npend, jax.numpy as jnp
    assert jnp.ones(1).dtype == jnp.float64


def test_gpu_visible():
    """A machine with an NVIDIA GPU must show it to JAX. One without, or one told to use the CPU, has nothing to check."""
    import os, shutil
    import jax, pytest
    if shutil.which("nvidia-smi") is None:
        pytest.skip("no NVIDIA GPU on this machine")
    if os.environ.get("JAX_PLATFORMS", "").strip().lower() == "cpu":
        pytest.skip("JAX_PLATFORMS=cpu")
    assert jax.devices()[0].platform == "gpu"
