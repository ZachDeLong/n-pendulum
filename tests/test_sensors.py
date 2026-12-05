import jax
import jax.numpy as jnp

from npend.params import nominal
from npend.realism import force_limits, observe


def test_force_limits():
    _, _, hw = nominal(3, "mid"); F = hw.f_max
    assert force_limits(hw, 0.0) == (-F, F)
    assert jnp.allclose(jnp.array(force_limits(hw, 2.0)), jnp.array([-F, F / 2]))
    assert jnp.allclose(jnp.array(force_limits(hw, -2.0)), jnp.array([-F / 2, F]))
    assert force_limits(hw, 5.0)[1] == 0 and force_limits(hw, -5.0)[0] == 0


def test_observe_is_relative_and_quantized():
    _, _, hw = nominal(3, "hobby")
    y = observe(hw, jnp.array([0.1234567, 0.3, 0.5, 0.4, 9.0, 9.0, 9.0, 9.0]))
    assert y.shape == (4,)
    assert jnp.allclose(y, jnp.array([0.1234567, 0.3, 0.2, -0.1]), atol=hw.enc_res / 2 + 1e-12)
    counts = y[1:] / hw.enc_res
    assert jnp.allclose(counts, jnp.round(counts), atol=1e-9)
    assert jnp.isclose(y[0] / hw.cart_res, jnp.round(y[0] / hw.cart_res), atol=1e-9)


def test_observe_ignores_velocity():
    _, _, hw = nominal(2, "mid"); base = jnp.array([0.0, 0.3, 0.1, 0.0, 0.0, 0.0])
    assert (observe(hw, base) == observe(hw, base.at[3:].set(7.0))).all()


def test_encoder_does_not_wrap():           # Review Focus 2
    _, _, hw = nominal(1, "mid")
    y = observe(hw, jnp.array([0.0, 7 * jnp.pi + 0.1, 0.0, 0.0]))
    assert jnp.isclose(y[1], 7 * jnp.pi + 0.1, atol=hw.enc_res)


def test_zero_resolution_means_no_quantization():
    _, _, hw = nominal(2, "mid")
    x = jnp.array([0.1234567, 0.3, 0.5, 0.0, 0.0, 0.0])
    quantized = observe(hw, x)
    with jax.debug_nans(True):  # no NaN in any intermediate either
        exact_cart = observe(hw._replace(cart_res=jnp.array(0.0)), x)
        exact_joints = observe(hw._replace(enc_res=jnp.array(0.0)), x)
    assert exact_cart[0] == x[0] and jnp.array_equal(exact_cart[1:], quantized[1:])
    assert jnp.array_equal(exact_joints[1:], jnp.array([x[1], x[2] - x[1]]))
    assert exact_joints[0] == quantized[0]


def test_encoder_offset():
    _, _, hw = nominal(1, "mid"); hw = hw._replace(enc_offset=jnp.array([0.01]))
    assert jnp.isclose(observe(hw, jnp.zeros(4))[1], 0.01, atol=hw.enc_res)
