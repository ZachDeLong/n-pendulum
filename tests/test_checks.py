import jax.numpy as jnp
import pytest

import npend  # noqa: F401  (enables float64)
from npend.checks import STIFFNESS_LIMIT, validate
from npend.dynamics import stiffness
from npend.params import D_MAX, GRADES, PHYS_DT, nominal, uncertainty


@pytest.mark.parametrize("grade", sorted(GRADES))
@pytest.mark.parametrize("n", [1, 2, 3])
def test_validate_passes_at_full_scale(n, grade):
    cfg, p, hw = nominal(n, grade)
    validate(cfg, p, hw, uncertainty(grade))


def test_short_links_are_rejected():
    with pytest.raises(ValueError, match="stiff"):
        nominal(3, "mid", 0.25)


def test_stiffness_is_a_host_float_and_grows_with_friction():
    _, p, _ = nominal(2, "mid")
    k = stiffness(p)
    assert isinstance(k, float) and k > 0
    assert stiffness(p._replace(mu_joint=p.mu_joint * 4)) > k


def test_stiffness_matches_one_link_by_hand():
    # One link, cart held by infinite mass: qdd_1 = -(b + mu/eps) qd_1 / (J + m c^2).
    _, p, _ = nominal(1, "mid")
    p = p._replace(m_cart=jnp.array(1e12), b_cart=jnp.array(0.0), mu_cart=jnp.array(0.0))
    want = (1e-4 + 1e-3 / 1e-2) / (float(p.J[0]) + 0.03 * 0.15 ** 2)
    assert stiffness(p) == pytest.approx(want, rel=1e-9)


def test_validate_names_the_worst_case_value():
    cfg, p, hw = nominal(3, "mid")
    stiff = p._replace(mu_joint=p.mu_joint * 100)
    with pytest.raises(ValueError, match="stiff") as e:
        validate(cfg, stiff, hw, uncertainty("mid"))
    assert f"{STIFFNESS_LIMIT}" in str(e.value) and f"{PHYS_DT}" in str(e.value)


def test_delay_beyond_buffer_is_rejected():
    cfg, p, hw = nominal(3, "mid")
    frac = uncertainty("mid")
    validate(cfg, p, hw._replace(delay_steps=jnp.int32(D_MAX - 2), jitter_steps=jnp.int32(1)), frac)
    with pytest.raises(ValueError, match="delay"):
        validate(cfg, p, hw._replace(delay_steps=jnp.int32(D_MAX - 2), jitter_steps=jnp.int32(2)), frac)
    with pytest.raises(ValueError, match="delay"):
        validate(cfg, p, hw._replace(delay_steps=jnp.int32(200), jitter_steps=jnp.int32(0)), frac)


def test_negative_delay_is_rejected():
    cfg, p, hw = nominal(3, "mid")
    with pytest.raises(ValueError, match="delay"):
        validate(cfg, p, hw._replace(delay_steps=jnp.int32(-1)), uncertainty("mid"))

def test_negative_jitter_is_rejected():
    cfg, p, hw = nominal(3, "mid")
    with pytest.raises(ValueError, match="jitter"):
        validate(cfg, p, hw._replace(jitter_steps=jnp.int32(-1)), uncertainty("mid"))
