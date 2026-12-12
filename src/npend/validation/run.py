"""Run the repository's calibration and its tracker against the validation plant (`plant.Plant`).

Both loops are plain Python: one `Plant.step` per control tick, the controller called in between.  The
controller is the one of `npend.control` unchanged; here it only ever sees `Plant.observe` readings.
"""

import jax
import jax.numpy as jnp
import numpy as np

from npend.control import identify as ident
from npend.control.evaluate import BAND, CART_REST_S, HOLD_S, SETTLE_S, cart_ok
from npend.control.tracker import init_state, make_policy
from npend.validation.plant import Plant


def calibration_run(plant: Plant, cfg, p_nom, hw, seconds: float) -> ident.Record:
    """`identify.calibration_run` on the validation plant: from hanging at rest, the cart follows the same sum of
    sines under the same position loop, and the readings and commands are recorded."""
    dt = cfg.control_dt
    x_ref, v_ref = ident.cart_motion(cfg, hw, seconds)
    K = x_ref.shape[0] - 1
    total = float(p_nom.m_cart + p_nom.m.sum())
    w = 2 * np.pi * ident.LOOP_HZ
    kp, kd, cap = total * w * w, 1.4 * total * w, ident.FORCE_CAP * float(hw.f_max)
    y = plant.reset((0,) * cfg.n)
    ys, us, prev = [y], [], 0.0
    for t in range(K):
        speed = (y[0] - prev) / dt
        prev = y[0]
        u = float(np.clip(kp * (x_ref[t] - y[0]) + kd * (v_ref[t] - speed), -cap, cap))
        y = plant.step(u)
        ys.append(y)
        us.append(u)
    return ident.Record(np.asarray(ys), np.asarray(us), bool(plant.failed))


def follow(plant: Plant, cfg, n: int, grade: str, d, hw, p_model, start) -> dict:
    """One scored trial: from rest at `start`, the tracker of design `d` (model `p_model`) follows its reference
    and holds the target for SETTLE_S + HOLD_S.  Returns the figures `scripts/score_calibrated.py` records, judged
    on the plant's true state by the same rules."""
    dt = cfg.control_dt
    K, S, H, R = d.n_ticks, round(SETTLE_S / dt), round(HOLD_S / dt), round(CART_REST_S / dt)
    target = np.asarray(d.z_ref[K, 1:n + 1])
    x_end = float(d.z_ref[K, 0])
    policy = jax.jit(make_policy(n, grade, d, hw=hw, p=p_model))
    ps = init_state(d)
    y = plant.reset(start)
    hold = peak = hold_cart = rest_v = 0.0
    fail_s = None
    for t in range(K + S + H):
        ps, cmd = policy(ps, jnp.asarray(y), t)
        y = plant.step(float(cmd))
        if plant.failed:
            fail_s = (t + 1) * dt
            break
        q, qd = plant.truth()
        peak = max(peak, abs(q[0]) / plant.track_half)
        if t >= K + S:
            hold = max(hold, float(np.abs(q[1:] - target).max()))
            hold_cart = max(hold_cart, abs(q[0] - x_end))
        if t >= K + S + H - R:
            rest_v += abs(qd[0]) / R
    q, qd = plant.truth()
    failed = bool(plant.failed)
    ok = bool(not failed and hold <= BAND)
    return dict(success=ok, failed=failed, hold_err_deg=float(np.degrees(hold)), track_use=float(peak),
                hold_cart_m=float(hold_cart), end_cart_m=float(q[0]), end_cart_speed_mps=float(qd[0]),
                end_cart_mean_speed_mps=float(rest_v), fail_s=fail_s, ref_s=K * dt,
                success_cart=bool(ok and cart_ok(float(q[0]), rest_v, x_end)))
