"""How hard a reference is for the classical tracker to follow, from its design alone (no trials).

Two indicators, both computed from `tracker.design` on the grade's nominal parameters:

- `feedback_demand`: the largest share of the force limit that a 0.01 rad link error asks for
  through the feedback gains, over the reference's ticks and links.
- `closed_loop_window_growth`: the largest growth, over any `WINDOW_S` window along the
  reference, of the closed-loop tick maps (A_k - B_k K_k), measured as the log of the largest
  singular value of their product with the state in the controller's error scales.

Both definitions are ported from the motion-variety study's `predict.py`
(`.superpowers/sdd/motion_variety/`, not in the repository; report:
docs/reports/method-search/motion-variety.md), where they are "fb demand" and "CL win*".  There,
over 113 verified motions for one three-link transition (lab, joint friction 0.02, 010 to 101),
they had Spearman correlations of -0.68 and -0.71 with the success rate at `full` realism; the
planner's effort cost had -0.17.  The scaling of the state for the singular values is the
study's choice: the cost scales of `lqg` (Q_CART, Q_ANGLE, Q_CART_RATE, Q_ANGLE_RATE) and, for
the applied force, R_FORCE * f_max.  Windows start every STRIDE_S along the reference (the
study's script used 50 ticks, which is STRIDE_S on lab, the only grade it ran on).

Runs JAX (the linearization) and NumPy.
"""

import jax
import jax.numpy as jnp
import numpy as np

from npend.control.lqg import Q_ANGLE, Q_ANGLE_RATE, Q_CART, Q_CART_RATE, R_FORCE
from npend.control.model import linearize_tick
from npend.control.tracker import Design, design
from npend.params import nominal
from npend.planner.library import Reference

WINDOW_S = 0.25         # s, length of a window of `closed_loop_window_growth`
STRIDE_S = 0.025        # s between window starts (50 ticks on lab, as in the study's script)
LINK_ERROR = 0.01       # rad, the link error of `feedback_demand`


def _n(d: Design) -> int:
    return (int(np.shape(d.z_ref)[1]) - 3) // 2


def feedback_demand(d: Design, f_max: float) -> float:
    """Largest over the reference's ticks (rows 0 .. K-1 of the gains, not the hold row) and links
    of |K_fb[k, 1 + i]| * LINK_ERROR / f_max: the share of the force limit a 0.01 rad error of one
    link asks for."""
    n, K = _n(d), d.n_ticks
    gains = np.abs(np.asarray(d.K_fb)[:K, 1:n + 1])
    return float(gains.max() * LINK_ERROR / f_max)


def _log_sv(Ms: np.ndarray) -> float:
    """log of the largest singular value of Ms[-1] @ ... @ Ms[0], renormalised every step."""
    M = np.eye(Ms.shape[1])
    acc = 0.0
    for A in Ms:
        M = A @ M
        s = np.linalg.norm(M)
        M /= s
        acc += np.log(s)
    return float(acc + np.log(np.linalg.norm(M, 2)))


def _window_max(Ms: np.ndarray, w: int, stride: int) -> float:
    """Largest `_log_sv` over windows of `w` maps starting every `stride` ticks (the whole product
    when there are no more than `w` maps)."""
    K = len(Ms)
    if K <= w:
        return _log_sv(Ms)
    return float(np.max([_log_sv(Ms[s:s + w]) for s in range(0, K - w + 1, stride)]))   # NaN if any window is


def closed_loop_window_growth(n: int, grade: str, d: Design, hw=None, p=None,
                              window_s: float = WINDOW_S) -> float:
    """Largest, over windows of `window_s` along the reference (starting every STRIDE_S), of the
    log of the largest singular value of the product of the closed-loop tick maps A_k - B_k K_k
    across the window, with the state in the controller's error scales (see the module
    docstring).  A_k, B_k linearize one tick at the design's reference (`linearize_tick`) on the
    grade's nominal parameters, `hw` and `p` replacing them when given, as in `design`."""
    cfg, p_nom, hw_nom = nominal(n, grade)
    hw = hw_nom if hw is None else hw
    p = p_nom if p is None else p
    f_max = float(hw.f_max)
    K = d.n_ticks
    z_ref, u_ff, K_fb = (np.asarray(a) for a in (d.z_ref, d.u_ff, d.K_fb))
    lin = jax.jit(jax.vmap(lambda z, u: linearize_tick(cfg, p, hw, z, u)))
    As, Bs = (np.asarray(a) for a in lin(jnp.asarray(z_ref[:K]), jnp.asarray(u_ff[:K])))
    Acl = As - Bs[:, :, None] * K_fb[:K, None, :]
    scale = np.concatenate([[Q_CART], np.full(n, Q_ANGLE), [Q_CART_RATE], np.full(n, Q_ANGLE_RATE),
                            [R_FORCE * f_max]])
    Acl = Acl / scale[None, :, None] * scale[None, None, :]
    dt = cfg.control_dt
    return _window_max(Acl, round(window_s / dt), round(STRIDE_S / dt))


def trackability(n: int, grade: str, ref: Reference, hw=None, p=None) -> dict:
    """{"feedback_demand", "closed_loop_window_growth"} of `design(n, grade, ref, hw, p)`; `hw` and
    `p` default to the grade's nominal ones, and f_max is `hw`'s."""
    cfg, p_nom, hw_nom = nominal(n, grade)
    hw = hw_nom if hw is None else hw
    p = p_nom if p is None else p
    d = design(n, grade, ref, hw=hw, p=p)
    return {"feedback_demand": feedback_demand(d, float(hw.f_max)),
            "closed_loop_window_growth": closed_loop_window_growth(n, grade, d, hw=hw, p=p)}
