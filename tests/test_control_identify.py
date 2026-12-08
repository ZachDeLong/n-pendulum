import jax
import jax.numpy as jnp
import numpy as np
import pytest

from npend.control import identify as ident
from npend.control.evaluate import _conditions

pytestmark = pytest.mark.usefixtures("on_cpu")

SECONDS = 6.0


def test_cart_motion_starts_and_ends_at_rest_inside_the_track():
    cfg, _, hw = _conditions(1, "mid", realism="nominal")
    x, v = ident.cart_motion(cfg, hw, SECONDS)
    assert x.shape == v.shape == (round(SECONDS / cfg.control_dt) + 1,)
    assert x[0] == 0.0 and abs(x[-1]) < 1e-9 and np.isclose(np.abs(x).max(), ident.TRAVEL * float(hw.track_half))


def test_multipliers_scale_every_field():
    _, p, _ = _conditions(2, "mid", realism="nominal")
    D = ident.n_multipliers(p)
    assert D == 1 + 6 * 2 + 2
    q = ident.with_multipliers(p, jnp.full(D, np.log(2.0)))
    assert all(np.allclose(getattr(q, f), 2 * getattr(p, f)) for f in ident.FIELDS)
    same = ident.with_multipliers(p, jnp.zeros(D))
    assert all(np.array_equal(getattr(same, f), getattr(p, f)) for f in ident.FIELDS)


def test_identify_recovers_a_rig_that_is_off_nominal():
    cfg, p, hw = _conditions(1, "mid", realism="nominal")              # no pushes: the record is the rig's alone
    true = p._replace(m_cart=p.m_cart * 0.95, m=p.m * 1.05, c=p.c * 0.96, b_joint=p.b_joint * 1.6,
                      b_cart=p.b_cart * 1.4, mu_cart=p.mu_cart * 0.8)
    rig_hw = hw._replace(enc_offset=jnp.array([6e-4]))
    rec = ident.calibration_run(cfg, p, true, rig_hw, jax.random.key(0), SECONDS)
    assert not rec.failed and rec.y.shape == (round(SECONDS / cfg.control_dt) + 1, 2)
    assert np.ptp(rec.y[:, 1]) > 0.5                                    # the link was actually swung
    fit = ident.make_identify(cfg, p, hw, 0.05, SECONDS)(rec)
    assert fit.cost < 0.02 * fit.cost0                                  # the fitted model predicts the record
    assert abs(fit.offsets[0] - 6e-4) <= float(hw.enc_res)              # the offset is read off at rest
    names = ["m_cart", "m", "l", "c", "J", "b_joint", "mu_joint", "b_cart", "mu_cart"]
    got = dict(zip(names, fit.theta))
    assert abs(got["m_cart"] - np.log(0.95)) < 0.01 and abs(got["b_cart"] - np.log(1.4)) < 0.05
    assert abs(got["mu_cart"] - np.log(0.8)) < 0.05 and abs(got["b_joint"] - np.log(1.6)) < 0.1
    # mass and centre of mass enter one link's motion only as products; the gravity moment m c is what is fixed
    assert abs(got["m"] + got["c"] - np.log(1.05 * 0.96)) < 0.01
