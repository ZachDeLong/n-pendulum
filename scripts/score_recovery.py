"""Compare a continuous calibration-to-upright run with the Stage 6 reset.

    bash dev python scripts/score_recovery.py --stop 6
    bash dev python scripts/score_recovery.py
    bash dev python scripts/score_recovery.py --matched-reset --start 30 --stop 31

The cohort is always split into 60 keys. Completed trials in the output directory
are skipped. Use a fresh directory after changing the protocol. Simulation time
excludes computation. The reset arm starts a new random stream as in Stage 6.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from npend.control import identify
from npend.control.evaluate import (BAND, CART_REST_S, HOLD_S, SETTLE_S, _conditions,
                                    cart_ok, trial_params)
from npend.control.tracker import design, init_state, make_policy
from npend.env import reset, rollout
from npend.params import BASE_RIG, uncertainty, variant_root
from npend.planner.library import Reference, load
from npend.planner.model import from_nominal
from npend.planner.rig import replan
from npend.realism import observe

N, GRADE, SEED, TRIALS = 3, "mid", 21, 60
DOWN, UP = (0,) * N, (1,) * N
CAL_S, MAX_WAIT_S, CATCH_S = 2, 600, 10
SWITCH_DEG, WINDOWS = 30, 2


def absolute_angles(y, offsets):
    """Unwrapped link angles from the relative encoder readings."""
    return np.cumsum(np.asarray(y)[..., 1:] - offsets, axis=-1)


def inside_gate(y, offsets):
    angles = absolute_angles(y, offsets)
    return np.max(np.abs(angles % (2 * np.pi) - np.pi)) < np.radians(SWITCH_DEG)


def align(d, y):
    """Move the reference by whole turns without modifying the plant or its readings."""
    angles = absolute_angles(y, d.offsets)
    turns = np.rint((angles - np.asarray(d.z_ref[0, 1:N + 1])) / (2 * np.pi))
    return d._replace(z_ref=d.z_ref.at[:, 1:N + 1].add(2 * np.pi * turns))


def score(tr, goal, dt):
    x = np.asarray(tr.x)
    hold = x[-round(HOLD_S / dt):, 1:N + 1]
    error = np.max(np.abs(hold - np.asarray(goal[1:N + 1])))
    speed = np.mean(np.abs(x[-round(CART_REST_S / dt):, N + 1]))
    failed = bool(tr.failed[-1])  # sticky even if the plant fails before the hold
    ok = not failed and error <= BAND
    return dict(success=bool(ok), success_cart=bool(ok and cart_ok(x[-1, 0], speed, float(goal[0]))),
                failed=failed, hold_err_deg=float(np.degrees(error)), end_cart_m=float(x[-1, 0]),
                end_cart_mean_speed_mps=float(speed))


def reset_for_replay(cfg, state):
    """Restart the mechanics at rest but replay jitter and pushes, including any in progress."""
    return reset(cfg, state.key, DOWN)._replace(push=state.push, push_left=state.push_left)


def experiment(matched_reset=False):
    cfg, p, hw = _conditions(N, GRADE, **BASE_RIG)
    model = from_nominal(N, GRADE, **BASE_RIG)
    lib = load(N, GRADE, variant_root(**BASE_RIG), model=model)
    dt = cfg.control_dt
    frac = uncertainty(GRADE)
    keys = jax.random.split(jax.random.key(SEED), TRIALS)
    fit_record = identify.make_identify(cfg, p, hw, frac, CAL_S)
    cart, ticks = identify.calibration_policy(cfg, p, hw, CAL_S)
    # Only encoder offsets vary in hw. Keep plant and cart loop state between chunks.
    calibrate = jax.jit(lambda pi, hi, s: rollout(cfg, pi, hi, s, cart, jnp.zeros(()), ticks))
    wait = jax.jit(lambda pi, hi, s, prev: rollout(
        cfg, pi, hi, s, lambda a, y, t: cart(a, y, t + ticks), prev, round(1 / dt)))
    # The last row of the tracker is the stationary integral hold.
    rest = np.zeros((2, 2 * N + 2))
    rest[:, 1:N + 1] = np.pi
    down = Reference(DOWN, DOWN, (0,) * N, rest, np.zeros(1), dt)

    def trial(i):
        key = keys[i]
        pi, hi = trial_params("full", key, p, hw, frac)
        row = dict(trial=i, seed=SEED, trials=TRIALS, grade=GRADE, **BASE_RIG,
                   success=False, success_cart=False, reset_success=False, reset_success_cart=False)
        s0 = reset(cfg, jax.random.fold_in(key, 1), DOWN)
        tr, state, prev = calibrate(pi, hi, s0)
        if state.failed:
            return dict(row, phase="calibration")
        record = identify.Record(np.asarray(tr.y), np.asarray(tr.cmd), False)
        start = perf_counter()
        fit = fit_record(record)
        row["fit_wall_s"] = perf_counter() - start
        streak = 0
        for seconds in range(1, MAX_WAIT_S + 1):
            tr, state, prev = wait(pi, hi, state, prev)
            if state.failed:
                break
            streak = streak + 1 if inside_gate(tr.y[1:], fit.offsets) else 0
            if streak == WINDOWS:
                break
        row.update(wait_s=seconds, gate=streak == WINDOWS)
        start = perf_counter()
        ref, status = replan(model, lib, fit.p, [DOWN, UP])
        row.update(plan_wall_s=perf_counter() - start, plan_status=status)
        if ref is None:
            return dict(row, phase="planning")
        opts = dict(hw=hw, p=fit.p, integral=True, offsets=fit.offsets)
        d = design(N, GRADE, ref, **opts)
        duration = d.n_ticks + round((SETTLE_S + HOLD_S) / dt)
        policy = make_policy(N, GRADE, d, hw=hw, p=fit.p)

        # Translate readings to the plan's angle convention once at launch.
        @jax.jit
        def swing(s, shift):
            def track(ps, y, t):
                return policy(ps, y.at[1:].add(-shift), t)
            return rollout(cfg, pi, hi, s, track, init_state(d), duration)[0]

        control = swing(reset(cfg, key, DOWN), jnp.zeros(N))
        row.update({"reset_" + k: v for k, v in score(control, d.z_ref[-1], dt).items()})
        if not row["gate"]:
            return dict(row, phase="wait" if state.failed else "timeout")

        catch = align(design(N, GRADE, down, **opts), observe(hi, state.x))
        hold = make_policy(N, GRADE, catch, hw=hw, p=fit.p)
        run_catch = jax.jit(lambda s: rollout(cfg, pi, hi, s, lambda a, y, t: hold(a, y, t + catch.n_ticks),
                                              init_state(catch), round(CATCH_S / dt)))
        tr, state, _ = run_catch(state)
        row["catch_peak_m"] = float(np.max(np.abs(tr.x[:, 0])))
        if state.failed:
            return dict(row, phase="catch")
        aligned = align(d, observe(hi, state.x))
        shift = jnp.diff((aligned.z_ref[0] - d.z_ref[0])[:N + 1])
        tr = swing(state, shift)
        row.update(score(tr, aligned.z_ref[-1], dt))
        if matched_reset:
            replay = swing(reset_for_replay(cfg, state), jnp.zeros(N))
            row.update({"matched_" + k: v for k, v in score(replay, d.z_ref[-1], dt).items()})
        row.update(phase="passed" if row["success"] else "swing" if row["failed"] else "hold",
                   simulated_s=CAL_S + seconds + CATCH_S + duration * dt)
        return row

    return trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--matched-reset", action="store_true",
                        help="also reset to rest with the continuous run's launch-time disturbances")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=TRIALS)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.start < args.stop <= TRIALS or args.stride < 1:
        parser.error("Invalid trial range")
    if args.out is None:
        args.out = Path("out/recovery") / ("matched" if args.matched_reset else "base")
    args.out.mkdir(parents=True, exist_ok=True)
    trial = experiment(args.matched_reset)
    for i in range(args.start, args.stop, args.stride):
        path = args.out / f"{i:02}.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing.get("trial") != i or existing.get("seed") != SEED or existing.get("trials") != TRIALS:
                parser.error(f"{path} belongs to another cohort. Use a fresh output directory.")
            if args.matched_reset and "simulated_s" in existing and "matched_success" not in existing:
                parser.error(f"{path} has no matched replay. Use a fresh output directory.")
            continue
        start = perf_counter()
        row = trial(i)
        row["wall_s"] = perf_counter() - start
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
        print(i, row["phase"], "reset", row["reset_success"], "wait", row.get("wait_s"),
              "wall", round(row["wall_s"], 1), flush=True)


if __name__ == "__main__":
    main()
