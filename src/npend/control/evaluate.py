"""Randomized tracker trials, scored inside the rollout.

`run_trials` runs one transition of the reference library many times through `jax.vmap` of
`env.rollout_reduce`: each trial tracks the reference, then holds its target for SETTLE_S +
HOLD_S.  Nothing is stored per tick; a reducer keeps whether the plant ever failed, the worst
link-angle error in the hold window (the last HOLD_S), the last tick a link was outside BAND,
the peak cart excursion, the peak cart excursion in the hold window and the tick the plant failed
in; the cart position and speed at the end of the trial come from the final state.  A trial
succeeds when its plant never failed and its hold error is within BAND; the cart figures are
reported, not judged (the spec's "cart at rest near the centre" is not yet part of the rule).
`summarize` turns the per-trial results into a few numbers.

Realism levels: "ideal", "nominal" and "full" (see `_conditions`), and five single-effect levels
"nominal+<effect>" that add one part of "full" to "nominal" (see `trial_params`): "pushes",
"spread", "friction", "offsets" and "jitter".  The design is built on the level's nominal
parameters, never on a trial's draw.
"""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from npend.control.model import delay_ticks
from npend.control.tracker import Design, design, init_state, make_policy
from npend.env import reset, rollout_reduce
from npend.params import DESIGN_B, LOW_JOINT_FRICTION, nominal, sample, uncertainty, variant_root
from npend.planner.library import load
from npend.planner.model import from_nominal

SETTLE_S = 2.0              # s after the reference ends before the hold window opens
HOLD_S = 10.0               # s, the hold window
BAND = math.radians(5)      # rad, largest link-angle error in the hold window of a success
TRIALS = 1000

EFFECTS = ("pushes", "spread", "friction", "offsets", "jitter")
REALISM = ("full", "nominal", "ideal") + tuple(f"nominal+{e}" for e in EFFECTS)
_SPREAD = ("m_cart", "m", "l", "c", "J")                      # PhysParams fields of "spread"
_FRICTION = ("b_joint", "mu_joint", "b_cart", "mu_cart")      # PhysParams fields of "friction"
# (joint_friction, last_tip_mass) of the variants with planned reference libraries
# Design B's three-link libraries are partial (lab: 59 of 64 transitions; mid: only 000->111; hobby:
# none), so run_trials with design B fails with a file or key error on those three-link grades.
PLANNED_VARIANTS = ((1.0, 0.0), (LOW_JOINT_FRICTION, 0.0), (DESIGN_B["joint_friction"], DESIGN_B["last_tip_mass"]))


class TrialStats(NamedTuple):     # one entry per trial
    success: np.ndarray           # bool
    failed: np.ndarray            # bool: the plant failed (track end, non-finite state or command)
    hold_err: np.ndarray          # rad: worst link-angle error in the hold window
    settle_s: np.ndarray          # s after the reference ends until the links are inside the band for good; inf if never
    track_use: np.ndarray         # peak |cart position| / track_half
    fail_s: np.ndarray            # s from the trial start to the end of the tick the plant failed in; inf if never
    ref_s: np.ndarray             # s, duration of the reference (the same for every trial)
    hold_cart: np.ndarray         # m: peak |cart position| in the hold window (the success rule does not use it)
    end_cart: np.ndarray          # m: cart position at the end of the trial (0 is the track centre)
    end_cart_speed: np.ndarray    # m/s: cart speed at the end of the trial


def _conditions(n: int, grade: str, joint_friction: float = 1.0, realism: str = "full",
                last_tip_mass: float = 0.0):
    """(cfg, p, hw) of a realism level: the variant's nominal parameters; for "nominal" without
    pushes or timing jitter; for "ideal" also without delay, motor lag (1e-6 s) or quantization;
    for "nominal+pushes" and "nominal+jitter" the "nominal" ones with the grade's own pushes or
    jitter back.  Encoder offsets stay zero (only `sample` draws them, see `trial_params`)."""
    if realism not in REALISM:
        raise ValueError(f"unknown realism {realism!r}; expected one of {REALISM}")
    cfg, p, hw = nominal(n, grade, joint_friction=joint_friction, last_tip_mass=last_tip_mass)
    if realism != "full":
        quiet = hw._replace(push_rate=jnp.zeros((), jnp.float64), jitter_steps=jnp.zeros((), jnp.int32))
        keep = {"nominal+pushes": ("push_rate", "push_scale"), "nominal+jitter": ("jitter_steps",)}.get(realism, ())
        hw = quiet._replace(**{f: getattr(hw, f) for f in keep})
    if realism == "ideal":
        hw = hw._replace(delay_steps=jnp.zeros((), jnp.int32), tau_motor=jnp.asarray(1e-6, jnp.float64),
                         cart_res=jnp.zeros((), jnp.float64), enc_res=jnp.zeros((), jnp.float64))
    return cfg, p, hw


def deterministic(grade: str, realism: str) -> bool:
    """True when every trial of the realism level on this grade is the same run: no parameter or
    offset draw, no pushes and no timing jitter ("ideal", "nominal", and "nominal+jitter" on a
    grade without jitter).  Such a level is one measurement, whatever the trial count."""
    if realism not in REALISM:
        raise ValueError(f"unknown realism {realism!r}; expected one of {REALISM}")
    if realism in ("full", "nominal+spread", "nominal+friction", "nominal+offsets"):
        return False
    _, _, hw = _conditions(1, grade, realism=realism)
    return float(hw.push_rate) == 0.0 and int(hw.jitter_steps) == 0


def trial_params(realism: str, key, p, hw, frac: float):
    """(p_i, hw_i) of one trial from the realism level's (p, hw) (see `_conditions`): for "full"
    the whole `sample` draw; for "nominal+spread", "+friction" and "+offsets" only the named
    fields of that same draw (masses, lengths, centres of mass and inertias; the four friction
    coefficients; the encoder offsets); otherwise (p, hw) unchanged.  Pure, works under vmap."""
    if realism not in REALISM:
        raise ValueError(f"unknown realism {realism!r}; expected one of {REALISM}")
    if realism not in ("full", "nominal+spread", "nominal+friction", "nominal+offsets"):
        return p, hw
    ps, hs = sample(key, p, hw, frac)
    if realism == "full":
        return ps, hs
    if realism == "nominal+offsets":
        return p, hw._replace(enc_offset=hs.enc_offset)
    fields = _SPREAD if realism == "nominal+spread" else _FRICTION
    return p._replace(**{f: getattr(ps, f) for f in fields}), hw


@functools.cache
def _batched(n: int, grade: str, joint_friction: float, last_tip_mass: float, realism: str, K: int):
    """Jitted fn(z_ref, u_ff, K_fb, L, target, keys, s0) -> (failed, hold_err, last_out, track_use,
    fail_tick, hold_cart, end_cart, end_cart_speed), one entry per trial; one per (n, grade,
    joint_friction, last_tip_mass, realism, K)."""
    cfg, p, hw = _conditions(n, grade, joint_friction, realism, last_tip_mass)
    dt = cfg.control_dt
    S, H = round(SETTLE_S / dt), round(HOLD_S / dt)
    delay, frac = delay_ticks(cfg, hw), uncertainty(grade)

    def run(z_ref, u_ff, K_fb, L, target, keys, s0):
        d = Design(z_ref=z_ref, u_ff=u_ff, K_fb=K_fb, L=L, n_ticks=K, delay=delay)
        with jax.ensure_compile_time_eval():      # make_policy checks the nominal parameters on the host
            policy = make_policy(n, grade, d, hw=hw, p=p)

        def one(key, s0_i):
            p_i, hw_i = trial_params(realism, key, p, hw, frac)

            def reduce(acc, t, s, ps, cmd):
                failed, hold, last_out, peak, fail_t, hold_cart = acc
                err = jnp.abs(s.x[1:n + 1] - target).max()
                in_hold = t >= K + S
                return (failed | s.failed,
                        jnp.where(in_hold, jnp.maximum(hold, err), hold),
                        jnp.where((t >= K) & (err > BAND), t, last_out),
                        jnp.maximum(peak, jnp.abs(s.x[0]) / hw_i.track_half),
                        jnp.where(s.failed & ~failed, t, fail_t),
                        jnp.where(in_hold, jnp.maximum(hold_cart, jnp.abs(s.x[0])), hold_cart))

            acc0 = (jnp.zeros((), bool), jnp.zeros(()), jnp.full((), -1, jnp.int32), jnp.zeros(()),
                    jnp.full((), -1, jnp.int32), jnp.zeros(()))
            acc, s_end, _ = rollout_reduce(cfg, p_i, hw_i, s0_i, policy, init_state(d), K + S + H, acc0, reduce)
            return acc + (s_end.x[0], s_end.x[n + 1])

        return jax.vmap(one)(keys, s0)

    return jax.jit(run), S + H, dt


def trial_setup(n: int, grade: str, start, target, joint_friction: float = 1.0, realism: str = "full",
                ref_joint_friction: float | None = None, last_tip_mass: float = 0.0,
                library_root: str | None = None):
    """(cfg, p, hw, ref, d) shared by every trial of `run_trials`: the realism level's nominal
    conditions (`_conditions`) of the variant (`joint_friction`, `last_tip_mass`), the reference
    start -> target from the library of the variant with the same tip mass and joint friction
    `ref_joint_friction` (default: `joint_friction`) and the design for it.  The library is read
    from `library_root` when given (it must have been saved for that variant's model, as
    `scripts/plan_trackable.py` saves its libraries), else from the variant's `variant_root`."""
    cfg, p, hw = _conditions(n, grade, joint_friction, realism, last_tip_mass)
    ref_jf = joint_friction if ref_joint_friction is None else ref_joint_friction
    model = from_nominal(n, grade, joint_friction=ref_jf, last_tip_mass=last_tip_mass)
    root = variant_root(ref_jf, last_tip_mass) if library_root is None else library_root
    ref = load(n, grade, root, model=model).reference(tuple(start), tuple(target))
    if not math.isclose(ref.control_dt, cfg.control_dt):
        raise ValueError(f"reference control_dt {ref.control_dt} != plant control_dt {cfg.control_dt}")
    return cfg, p, hw, ref, design(n, grade, ref, hw=hw, p=p)


def nearest_planned(joint_friction: float, last_tip_mass: float = 0.0) -> float:
    """The joint friction, of the variants with a planned reference library and this
    `last_tip_mass`, nearest `joint_friction`.  Raises ValueError if no planned variant has this
    tip mass."""
    same = [jf for jf, tip in PLANNED_VARIANTS if tip == last_tip_mass]
    if not same:
        raise ValueError(f"no planned reference library has last_tip_mass {last_tip_mass:g} kg; planned "
                         f"(joint_friction, last_tip_mass): {PLANNED_VARIANTS}")
    return min(same, key=lambda v: abs(v - joint_friction))


def run_trials(n: int, grade: str, start, target, trials: int = TRIALS, seed: int = 0,
               joint_friction: float = 1.0, realism: str = "full", d_edit=None,
               ref_joint_friction: float | None = None, last_tip_mass: float = 0.0,
               library_root: str | None = None) -> TrialStats:
    """`trials` randomized runs of the variant's reference start -> target, each tracked and then
    held for SETTLE_S + HOLD_S.  Trial i uses key i of `split(key(seed), trials)` for its
    parameters (`trial_params`) and its plant.  The design is built on the realism level's nominal
    hardware; `d_edit`, when given, edits it before the policy is built (for tests).
    `ref_joint_friction` takes the reference from the library of the variant with that joint
    friction and the same `last_tip_mass`; `library_root` reads that library from another
    directory than the variant's default (see `trial_setup`)."""
    start, target = tuple(start), tuple(target)
    cfg, p, hw, ref, d = trial_setup(n, grade, start, target, joint_friction, realism, ref_joint_friction,
                                     last_tip_mass, library_root)
    K, delay = d.n_ticks, d.delay
    if d_edit is not None:
        d = d_edit(d)
        if (d.n_ticks, d.delay) != (K, delay):
            raise ValueError("d_edit may change the tables only, not n_ticks or delay")

    fn, tail, dt = _batched(n, grade, float(joint_friction), float(last_tip_mass), realism, K)
    keys = jax.random.split(jax.random.key(seed), trials)
    s0 = jax.vmap(lambda k: reset(cfg, k, start))(keys)
    target_angles = jnp.asarray(ref.x[-1, 1:n + 1], dtype=jnp.float64)
    out = fn(d.z_ref, d.u_ff, d.K_fb, d.L, target_angles, keys, s0)
    failed, hold, last_out, peak, fail_t, hold_cart, end_cart, end_v = (np.asarray(a) for a in out)

    last_tick = K + tail - 1
    settle = np.where(last_out < K, 0.0, (last_out - K + 1) * dt)
    settle = np.where(failed | (last_out == last_tick), np.inf, settle)
    fail_s = np.where(failed, (fail_t + 1) * dt, np.inf)
    return TrialStats(success=~failed & (hold <= BAND), failed=failed, hold_err=hold,
                      settle_s=settle, track_use=peak, fail_s=fail_s, ref_s=np.full(failed.shape, K * dt),
                      hold_cart=hold_cart, end_cart=end_cart, end_cart_speed=end_v)


def summarize(stats: TrialStats) -> dict:
    """rate (fraction successful), n, median_settle_s (successful trials; nan if none),
    failed_track (plant failed), failed_band (did not fail, hold error over BAND), worst_hold_deg
    (largest hold error of trials that did not fail, degrees; nan if none), max_track_use, and
    when the plant failures happened: fail_ref (during the reference), fail_settle (within
    SETTLE_S after it), fail_hold (later).

    Over the successful trials only (nan if none), what the success rule does not judge: the
    link hunt, hold_err_median_deg and hold_err_p90_deg (90th percentile); the cart wander,
    hold_cart_median_m and hold_cart_max_m (peak |cart position| in the hold window); and the cart
    at the end of the trial, end_cart_median_m / end_cart_max_m (|position|) and
    end_speed_median_mps / end_speed_max_mps (|speed|)."""
    ok, alive = stats.success, ~stats.failed
    eps = 1e-9                                       # s: the boundaries are whole ticks
    in_ref = stats.failed & (stats.fail_s <= stats.ref_s + eps)
    in_settle = stats.failed & ~in_ref & (stats.fail_s <= stats.ref_s + SETTLE_S + eps)

    def over_ok(values, how):
        return float(how(np.asarray(values)[ok])) if ok.any() else math.nan

    median, top, p90 = np.median, np.max, lambda a: np.quantile(a, 0.9)
    hold_deg = np.degrees(stats.hold_err)
    end_x, end_v = np.abs(stats.end_cart), np.abs(stats.end_cart_speed)
    return dict(
        rate=float(ok.mean()),
        n=int(ok.size),
        median_settle_s=float(np.median(stats.settle_s[ok])) if ok.any() else math.nan,
        failed_track=int(stats.failed.sum()),
        failed_band=int((alive & (stats.hold_err > BAND)).sum()),
        worst_hold_deg=float(np.degrees(stats.hold_err[alive].max())) if alive.any() else math.nan,
        max_track_use=float(stats.track_use.max()),
        fail_ref=int(in_ref.sum()),
        fail_settle=int(in_settle.sum()),
        fail_hold=int((stats.failed & ~in_ref & ~in_settle).sum()),
        hold_err_median_deg=over_ok(hold_deg, median),
        hold_err_p90_deg=over_ok(hold_deg, p90),
        hold_cart_median_m=over_ok(stats.hold_cart, median),
        hold_cart_max_m=over_ok(stats.hold_cart, top),
        end_cart_median_m=over_ok(end_x, median),
        end_cart_max_m=over_ok(end_x, top),
        end_speed_median_mps=over_ok(end_v, median),
        end_speed_max_mps=over_ok(end_v, top),
    )
