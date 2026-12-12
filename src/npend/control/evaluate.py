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

Trackers (TRACKERS): "classical" (`tracker.py`); "adaptive" (`adaptive.py`, estimates the joints'
viscous damping while it tracks); "known" (`adaptive.py` without the estimation, started with
each trial's true joint damping: what a tracker could do after a perfect identification of that
one quantity, not something a rig can run).
"""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from npend.control import adaptive
from npend.control.adaptive import AdaptiveDesign, design_adaptive
from npend.control.model import delay_ticks
from npend.control.tracker import Design, design, init_state, make_policy
from npend.env import reset, rollout_reduce
from npend.params import DESIGN_B, LOW_JOINT_FRICTION, nominal, sample, uncertainty, variant_root
from npend.planner.library import Reference, load
from npend.planner.model import from_nominal

SETTLE_S = 2.0              # s after the reference ends before the hold window opens
HOLD_S = 10.0               # s, the hold window
BAND = math.radians(5)      # rad, largest link-angle error in the hold window of a success
TRIALS = 1000
# The cart part of the rule (ruling of 2026-12-10 in docs/reports/rulings.md: a transition must end with the cart at
# rest near the centre).  The spec gives no figures.  Zach's ruling 8 (2026-12-10): within 0.10 m of where the
# reference ends at the end of the trial, and a mean speed (mean of |v|) under 0.10 m/s over its last CART_REST_S
# seconds.  The first form judged the speed at the last tick alone, which failed carts sitting a centimetre from
# the centre; records without "rest_s" in their "cart_rule" were judged that way.  `success` stays the links-only rule so earlier results stay
# comparable; `cart_ok` (and "success_cart" in the calibrated scoring's records) adds this.
CART_END_M = 0.10
CART_END_SPEED = 0.10
CART_REST_S = 1.0


def cart_ok(end_cart, end_cart_speed, target_cart=0.0):
    """Whether the cart ends at rest near where the reference ends: within CART_END_M, and `end_cart_speed`
    (the mean of |v| over the last CART_REST_S seconds) within CART_END_SPEED."""
    return (np.abs(np.asarray(end_cart) - target_cart) <= CART_END_M) & (np.abs(np.asarray(end_cart_speed)) <= CART_END_SPEED)

TRACKERS = ("classical", "adaptive", "known")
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
                last_tip_mass: float = 0.0, link_mass: float = 1.0, cart_mass: float = 1.0,
                cart_drive: float | None = None):
    """(cfg, p, hw) of a realism level: the variant's nominal parameters; for "nominal" without
    pushes or timing jitter; for "ideal" also without delay, motor lag (1e-6 s) or quantization;
    for "nominal+pushes" and "nominal+jitter" the "nominal" ones with the grade's own pushes or
    jitter back.  Encoder offsets stay zero (only `sample` draws them, see `trial_params`)."""
    if realism not in REALISM:
        raise ValueError(f"unknown realism {realism!r}; expected one of {REALISM}")
    cfg, p, hw = nominal(n, grade, joint_friction=joint_friction, last_tip_mass=last_tip_mass, link_mass=link_mass, cart_mass=cart_mass,
                         cart_drive=cart_drive)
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


def controller_settings(tracker: str) -> dict:
    """The tuning constants of `tracker` (the `lqg` scales, and those of `adaptive` for its trackers), for a
    run's settings: results scored with other constants are not this run's."""
    from npend.control import lqg
    out = {k: getattr(lqg, k) for k in ("Q_CART", "Q_ANGLE", "Q_ANGLE_HOLD", "Q_CART_RATE", "Q_ANGLE_RATE", "Q_FORCE",
                                        "R_FORCE", "W_POS", "W_CART_RATE", "W_ANGLE_RATE", "W_FORCE", "V_FLOOR")}
    out.update({k: getattr(lqg, k) for k in ("HOLD_DOWN_ANGLE", "HOLD_DOWN_RATE") if getattr(lqg, k) != 1.0})   # a probe's knobs
    if tracker != "classical":
        out.update({k: getattr(adaptive, k) for k in ("SIGMA", "W_THETA", "W_SCALE", "THETA_MAX")})
    return out


def tracker_design(tracker: str, n: int, grade: str, ref: Reference, hw, p):
    """The design of `tracker` (one of TRACKERS) for `ref`: a `Design` for "classical", else an
    `AdaptiveDesign` for every joint's damping, estimating it only for "adaptive"."""
    if tracker not in TRACKERS:
        raise ValueError(f"unknown tracker {tracker!r}; expected one of {TRACKERS}")
    if tracker == "classical":
        return design(n, grade, ref, hw=hw, p=p)
    return design_adaptive(n, grade, ref, hw=hw, p=p, estimate=tracker == "adaptive")


def _tables(d) -> tuple:
    """The arrays of a design, in field order (what `_batched`'s function takes)."""
    return tuple(d)[:6 if isinstance(d, AdaptiveDesign) else 4]


@functools.cache
def _batched(n: int, grade: str, joint_friction: float, last_tip_mass: float, realism: str, K: int,
             tracker: str = "classical", link_mass: float = 1.0, cart_mass: float = 1.0):
    """Jitted fn(tables, target, keys, s0) -> (failed, hold_err, last_out, track_use, fail_tick,
    hold_cart, end_cart, end_cart_speed, final plant state), one entry per trial; `tables` are the arrays of the
    tracker's design (`_tables`).  One per (n, grade, joint_friction, last_tip_mass, realism, K,
    tracker)."""
    cfg, p, hw = _conditions(n, grade, joint_friction, realism, last_tip_mass, link_mass, cart_mass)
    dt = cfg.control_dt
    S, H = round(SETTLE_S / dt), round(HOLD_S / dt)
    delay, frac = delay_ticks(cfg, hw), uncertainty(grade)
    joints = tuple(range(n))                      # as `tracker_design`

    def run(tables, target, keys, s0):
        with jax.ensure_compile_time_eval():      # make_policy checks the nominal parameters on the host
            if tracker == "classical":
                d = Design(*tables, n_ticks=K, delay=delay)
                policy = make_policy(n, grade, d, hw=hw, p=p)
            else:
                d = AdaptiveDesign(*tables, joints=joints, n_ticks=K, delay=delay)
                policy = adaptive.make_policy(n, grade, d, hw=hw, p=p)

        def first(p_i):                            # the policy's state at the start of a trial
            if tracker == "classical":
                return init_state(d)
            return adaptive.init_state(d, adaptive.theta_of(p, p_i, joints) if tracker == "known" else None)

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
            acc, s_end, _ = rollout_reduce(cfg, p_i, hw_i, s0_i, policy, first(p_i), K + S + H, acc0, reduce)
            return acc + (s_end.x[0], s_end.x[n + 1], s_end)

        return jax.vmap(one)(keys, s0)

    return jax.jit(run), S + H, dt


def trial_setup(n: int, grade: str, start, target, joint_friction: float = 1.0, realism: str = "full",
                ref_joint_friction: float | None = None, last_tip_mass: float = 0.0,
                library_root: str | None = None, tracker: str = "classical", link_mass: float = 1.0, cart_mass: float = 1.0):
    """(cfg, p, hw, ref, d) shared by every trial of `run_trials`: the realism level's nominal
    conditions (`_conditions`) of the variant (`joint_friction`, `last_tip_mass`), the reference
    start -> target from the library of the variant with the same tip mass and joint friction
    `ref_joint_friction` (default: `joint_friction`) and the design of `tracker` for it.  The library is read
    from `library_root` when given (it must have been saved for that variant's model, as
    `scripts/plan_trackable.py` saves its libraries), else from the variant's `variant_root`."""
    cfg, p, hw = _conditions(n, grade, joint_friction, realism, last_tip_mass, link_mass, cart_mass)
    ref_jf = joint_friction if ref_joint_friction is None else ref_joint_friction
    model = from_nominal(n, grade, joint_friction=ref_jf, last_tip_mass=last_tip_mass, link_mass=link_mass, cart_mass=cart_mass)
    root = variant_root(ref_jf, last_tip_mass, link_mass, cart_mass) if library_root is None else library_root
    ref = load(n, grade, root, model=model).reference(tuple(start), tuple(target))
    if not math.isclose(ref.control_dt, cfg.control_dt):
        raise ValueError(f"reference control_dt {ref.control_dt} != plant control_dt {cfg.control_dt}")
    return cfg, p, hw, ref, tracker_design(tracker, n, grade, ref, hw, p)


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
               library_root: str | None = None, tracker: str = "classical", link_mass: float = 1.0, cart_mass: float = 1.0) -> TrialStats:
    """`trials` randomized runs of the variant's reference start -> target, each tracked and then
    held for SETTLE_S + HOLD_S.  Trial i uses key i of `split(key(seed), trials)` for its
    parameters (`trial_params`) and its plant.  The design is built on the realism level's nominal
    hardware; `d_edit`, when given, edits it before the policy is built (for tests).
    `ref_joint_friction` takes the reference from the library of the variant with that joint
    friction and the same `last_tip_mass`; `library_root` reads that library from another
    directory than the variant's default (see `trial_setup`); `tracker` is one of TRACKERS."""
    start, target = tuple(start), tuple(target)
    cfg, p, hw, ref, d = trial_setup(n, grade, start, target, joint_friction, realism, ref_joint_friction,
                                     last_tip_mass, library_root, tracker, link_mass, cart_mass)
    return _run(n, grade, cfg, ref, d, trials, seed, joint_friction, realism, d_edit, last_tip_mass, tracker,
                link_mass=link_mass, cart_mass=cart_mass)


def run_reference_trials(n: int, grade: str, ref: Reference, trials: int = TRIALS, seed: int = 0,
                         joint_friction: float = 1.0, realism: str = "full", last_tip_mass: float = 0.0,
                         tracker: str = "classical") -> TrialStats:
    """`run_trials` for a reference that is in no library (a candidate motion): the same conditions,
    design, keys, plant and scoring, with `ref` (at the plant's control_dt, for the variant's model)
    in place of the library's reference ref.start -> ref.target."""
    cfg, p, hw = _conditions(n, grade, joint_friction, realism, last_tip_mass)
    if not math.isclose(ref.control_dt, cfg.control_dt):
        raise ValueError(f"reference control_dt {ref.control_dt} != plant control_dt {cfg.control_dt}")
    return _run(n, grade, cfg, ref, tracker_design(tracker, n, grade, ref, hw, p), trials, seed, joint_friction,
                realism, None, last_tip_mass, tracker)


def run_reference_trials_from(n: int, grade: str, ref: Reference, keys, s0, joint_friction: float = 1.0,
                              realism: str = "full", last_tip_mass: float = 0.0, tracker: str = "classical", d=None):
    """`run_reference_trials` for trials that do not start from rest: trial i has the hardware draw of
    `keys[i]` (as `trial_params` draws it) and starts from the plant state `s0[i]` (a batched
    `PlantState`, for instance the one another call ended in), with the tracker started afresh at the
    reference start.  Returns (TrialStats, the batched plant state at the end of the trials).  `d` is the
    tracker's design for `ref` when the caller already has it."""
    cfg, p, hw = _conditions(n, grade, joint_friction, realism, last_tip_mass)
    if not math.isclose(ref.control_dt, cfg.control_dt):
        raise ValueError(f"reference control_dt {ref.control_dt} != plant control_dt {cfg.control_dt}")
    d = tracker_design(tracker, n, grade, ref, hw, p) if d is None else d
    return _run(n, grade, cfg, ref, d, len(keys), 0, joint_friction, realism, None, last_tip_mass, tracker,
                start=(keys, s0))


def _run(n: int, grade: str, cfg, ref: Reference, d, trials: int, seed: int, joint_friction: float,
         realism: str, d_edit, last_tip_mass: float, tracker: str = "classical", start=None,
         link_mass: float = 1.0, cart_mass: float = 1.0):
    """The trials of `run_trials` for the reference `ref` and its design `d`.  With `start` = (keys, s0)
    the trials use those keys and plant states in place of `seed`'s and rest, and the result is
    (TrialStats, final plant states)."""
    K, delay = d.n_ticks, d.delay
    if d_edit is not None:
        d = d_edit(d)
        if (d.n_ticks, d.delay) != (K, delay):
            raise ValueError("d_edit may change the tables only, not n_ticks or delay")

    if isinstance(d, AdaptiveDesign) != (tracker != "classical"):
        raise ValueError(f"the design is not one of the {tracker!r} tracker")
    fn, tail, dt = _batched(n, grade, float(joint_friction), float(last_tip_mass), realism, K, tracker,
                            float(link_mass), float(cart_mass))
    if start is None:
        keys = jax.random.split(jax.random.key(seed), trials)
        s0 = jax.vmap(lambda k: reset(cfg, k, tuple(ref.start)))(keys)
    else:
        keys, s0 = start
    target_angles = jnp.asarray(ref.x[-1, 1:n + 1], dtype=jnp.float64)
    *out, s_end = fn(_tables(d), target_angles, keys, s0)
    failed, hold, last_out, peak, fail_t, hold_cart, end_cart, end_v = (np.asarray(a) for a in out)

    last_tick = K + tail - 1
    settle = np.where(last_out < K, 0.0, (last_out - K + 1) * dt)
    settle = np.where(failed | (last_out == last_tick), np.inf, settle)
    fail_s = np.where(failed, (fail_t + 1) * dt, np.inf)
    stats = TrialStats(success=~failed & (hold <= BAND), failed=failed, hold_err=hold,
                       settle_s=settle, track_use=peak, fail_s=fail_s, ref_s=np.full(failed.shape, K * dt),
                       hold_cart=hold_cart, end_cart=end_cart, end_cart_speed=end_v)
    return stats if start is None else (stats, s_end)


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
