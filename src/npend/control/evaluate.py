"""Randomized tracker trials, scored inside the rollout.

`run_trials` runs one transition of the reference library many times through `jax.vmap` of
`env.rollout_reduce`: each trial tracks the reference, then holds its target for SETTLE_S +
HOLD_S.  Nothing is stored per tick; a reducer keeps whether the plant ever failed, the worst
link-angle error in the hold window (the last HOLD_S), the last tick a link was outside BAND
and the peak cart excursion.  A trial succeeds when its plant never failed and its hold error
is within BAND.  `summarize` turns the per-trial results into a few numbers.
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
from npend.params import nominal, sample, uncertainty, variant_root
from npend.planner.library import load
from npend.planner.model import from_nominal

SETTLE_S = 2.0              # s after the reference ends before the hold window opens
HOLD_S = 10.0               # s, the hold window
BAND = math.radians(5)      # rad, largest link-angle error in the hold window of a success
TRIALS = 1000

REALISM = ("full", "nominal", "ideal")


class TrialStats(NamedTuple):     # one entry per trial
    success: np.ndarray           # bool
    failed: np.ndarray            # bool: the plant failed (track end, non-finite state or command)
    hold_err: np.ndarray          # rad: worst link-angle error in the hold window
    settle_s: np.ndarray          # s after the reference ends until the links are inside the band for good; inf if never
    track_use: np.ndarray         # peak |cart position| / track_half


def _conditions(n: int, grade: str, joint_friction: float = 1.0, realism: str = "full"):
    """(cfg, p, hw) of a realism level: the variant's nominal parameters; for "nominal" without
    pushes or timing jitter; for "ideal" also without delay, motor lag (1e-6 s) or quantization.
    Encoder offsets stay zero (only `sample` draws them, in "full")."""
    if realism not in REALISM:
        raise ValueError(f"unknown realism {realism!r}; expected one of {REALISM}")
    cfg, p, hw = nominal(n, grade, joint_friction=joint_friction)
    if realism in ("nominal", "ideal"):
        hw = hw._replace(push_rate=jnp.zeros((), jnp.float64), jitter_steps=jnp.zeros((), jnp.int32))
    if realism == "ideal":
        hw = hw._replace(delay_steps=jnp.zeros((), jnp.int32), tau_motor=jnp.asarray(1e-6, jnp.float64),
                         cart_res=jnp.zeros((), jnp.float64), enc_res=jnp.zeros((), jnp.float64))
    return cfg, p, hw


@functools.cache
def _batched(n: int, grade: str, joint_friction: float, realism: str, K: int):
    """Jitted fn(z_ref, u_ff, K_fb, L, target, keys, s0) -> (failed, hold_err, last_out, track_use),
    one entry per trial; one per (n, grade, joint_friction, realism, K)."""
    cfg, p, hw = _conditions(n, grade, joint_friction, realism)
    dt = cfg.control_dt
    S, H = round(SETTLE_S / dt), round(HOLD_S / dt)
    delay, frac = delay_ticks(cfg, hw), uncertainty(grade)

    def run(z_ref, u_ff, K_fb, L, target, keys, s0):
        d = Design(z_ref=z_ref, u_ff=u_ff, K_fb=K_fb, L=L, n_ticks=K, delay=delay)
        with jax.ensure_compile_time_eval():      # make_policy checks the nominal parameters on the host
            policy = make_policy(n, grade, d, hw=hw, p=p)

        def one(key, s0_i):
            p_i, hw_i = sample(key, p, hw, frac) if realism == "full" else (p, hw)

            def reduce(acc, t, s, ps, cmd):
                failed, hold, last_out, peak = acc
                err = jnp.abs(s.x[1:n + 1] - target).max()
                return (failed | s.failed,
                        jnp.where(t >= K + S, jnp.maximum(hold, err), hold),
                        jnp.where((t >= K) & (err > BAND), t, last_out),
                        jnp.maximum(peak, jnp.abs(s.x[0]) / hw_i.track_half))

            acc0 = (jnp.zeros((), bool), jnp.zeros(()), jnp.full((), -1, jnp.int32), jnp.zeros(()))
            acc, _, _ = rollout_reduce(cfg, p_i, hw_i, s0_i, policy, init_state(d), K + S + H, acc0, reduce)
            return acc

        return jax.vmap(one)(keys, s0)

    return jax.jit(run), S + H, dt


def run_trials(n: int, grade: str, start, target, trials: int = TRIALS, seed: int = 0,
               joint_friction: float = 1.0, realism: str = "full", d_edit=None) -> TrialStats:
    """`trials` randomized runs of the variant's reference start -> target, each tracked and then
    held for SETTLE_S + HOLD_S.  Trial i uses key i of `split(key(seed), trials)` for its
    parameters ("full" only) and its plant.  The design is built on the realism level's nominal
    hardware; `d_edit`, when given, edits it before the policy is built (for tests)."""
    start, target = tuple(start), tuple(target)
    cfg, p, hw = _conditions(n, grade, joint_friction, realism)
    model = from_nominal(n, grade, joint_friction=joint_friction)
    ref = load(n, grade, variant_root(joint_friction), model=model).reference(start, target)
    if not math.isclose(ref.control_dt, cfg.control_dt):
        raise ValueError(f"reference control_dt {ref.control_dt} != plant control_dt {cfg.control_dt}")
    d = design(n, grade, ref, hw=hw, p=p)
    K, delay = d.n_ticks, d.delay
    if d_edit is not None:
        d = d_edit(d)
        if (d.n_ticks, d.delay) != (K, delay):
            raise ValueError("d_edit may change the tables only, not n_ticks or delay")

    fn, tail, dt = _batched(n, grade, float(joint_friction), realism, K)
    keys = jax.random.split(jax.random.key(seed), trials)
    s0 = jax.vmap(lambda k: reset(cfg, k, start))(keys)
    target_angles = jnp.asarray(ref.x[-1, 1:n + 1], dtype=jnp.float64)
    failed, hold, last_out, peak = (np.asarray(a) for a in fn(d.z_ref, d.u_ff, d.K_fb, d.L, target_angles, keys, s0))

    last_tick = K + tail - 1
    settle = np.where(last_out < K, 0.0, (last_out - K + 1) * dt)
    settle = np.where(failed | (last_out == last_tick), np.inf, settle)
    return TrialStats(success=~failed & (hold <= BAND), failed=failed, hold_err=hold,
                      settle_s=settle, track_use=peak)


def summarize(stats: TrialStats) -> dict:
    """rate (fraction successful), n, median_settle_s (successful trials; nan if none),
    failed_track (plant failed), failed_band (did not fail, hold error over BAND), worst_hold_deg
    (largest hold error of trials that did not fail, degrees; nan if none), max_track_use."""
    ok, alive = stats.success, ~stats.failed
    return dict(
        rate=float(ok.mean()),
        n=int(ok.size),
        median_settle_s=float(np.median(stats.settle_s[ok])) if ok.any() else math.nan,
        failed_track=int(stats.failed.sum()),
        failed_band=int((alive & (stats.hold_err > BAND)).sum()),
        worst_hold_deg=float(np.degrees(stats.hold_err[alive].max())) if alive.any() else math.nan,
        max_track_use=float(stats.track_use.max()),
    )
