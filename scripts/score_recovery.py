"""Compare a continuous calibration-to-upright run with the Stage 6 reset.

    bash dev python scripts/score_recovery.py --stop 6
    bash dev python scripts/score_recovery.py
    bash dev python scripts/score_recovery.py --matched-reset --start 30 --stop 31

With no rig options this is the Stage 6 base rig on mid, seed 21, split into 60 keys.
Another rig, grade, seed or split needs --out:

    RIG="--joint-friction 0.02 --link-mass 1 --cart-mass 1 --seed 1 --cohort 120 --stop 60"
    bash dev python scripts/score_recovery.py $RIG --out out/probe26/stage6_hold
    bash dev python scripts/score_recovery.py $RIG --plain-hold --catch-only --out out/probe26/plain_hold

--no-integral and --no-offsets take the hold's two Stage 6 changes away one at a time;
--plain-hold takes both, which is the tracker probe 21 used. --catch-only stops after the
all-down hold. --gate-deg sets how far from hanging the links may be when the hold is
switched on (30). --route 000 101 111 scores each motion from where the last one ended.

--walk 20 gives every rig the random walk of scripts/score_calibrated_chains.py (001 to 011
through 000, as there). Its reset arm is that script's chain: from rest at all-down, each
motion from where the last ended. Each arm stops at its first failure. A walk is long, so
the rig's state is kept in a .partial.npz beside the records after every motion, and a run
that was stopped, or given --leg-budget N and so stopped itself after N motions, carries on
from it the next time.

Completed trials in the output directory are skipped. Use a fresh directory after
changing the protocol. Simulation time excludes computation. The reset arm starts a new
random stream as in Stage 6.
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
from npend.realism import PlantState, observe

N, GRADE, SEED, TRIALS = 3, "mid", 21, 60
DOWN, UP = (0,) * N, (1,) * N
CAL_S, MAX_WAIT_S, CATCH_S = 2, 600, 10
SWITCH_DEG, WINDOWS = 30, 2


def absolute_angles(y, offsets):
    """Unwrapped link angles from the relative encoder readings."""
    return np.cumsum(np.asarray(y)[..., 1:] - offsets, axis=-1)


def inside_gate(y, offsets, degrees=SWITCH_DEG):
    angles = absolute_angles(y, offsets)
    return np.max(np.abs(angles % (2 * np.pi) - np.pi)) < np.radians(degrees)


def align(d, y):
    """Move the reference by whole turns without modifying the plant or its readings."""
    angles = absolute_angles(y, 0.0 if d.offsets is None else d.offsets)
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


def reset_for_replay(cfg, state, config=DOWN):
    """Restart the mechanics at rest but replay jitter and pushes, including any in progress."""
    return reset(cfg, state.key, config)._replace(push=state.push, push_left=state.push_left)


def label(config):
    return "".join(str(c) for c in config)


class OutOfBudget(Exception):
    """The leg budget ran out part-way through a rig; its state is in the checkpoint."""


_PLANT = ("x", "f_applied", "cmd_buf", "push", "push_left", "failed")


def pack(prefix, state):
    """A plant state as arrays for np.savez, random key included."""
    out = {prefix + name: np.asarray(getattr(state, name)) for name in _PLANT}
    out[prefix + "key"] = np.asarray(jax.random.key_data(state.key))
    return out


def unpack(prefix, stored):
    return PlantState(*(jnp.asarray(stored[prefix + name]) for name in _PLANT),
                      key=jax.random.wrap_key_data(jnp.asarray(stored[prefix + "key"])))


def save_checkpoint(path, meta, state, chain):
    arrays = dict(meta=np.asarray(json.dumps(meta)), **pack("state_", state))
    if chain is not None:
        arrays.update(pack("chain_", chain))
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    tmp.replace(path)


def load_checkpoint(path):
    """(meta, continuous state, reset chain's state or None) of a rig stopped part-way, or None."""
    if path is None or not path.exists():
        return None
    with np.load(path) as stored:
        meta = json.loads(str(stored["meta"]))
        return meta, unpack("state_", stored), unpack("chain_", stored) if "chain_x" in stored else None


VIA = {((0, 0, 1), (0, 1, 1)): [DOWN]}  # the walk's 001 to 011 goes through 000, as in Stage 6


def walk_route(seed, rig, length):
    """Rig `rig`'s random walk from all-down: the one scripts/score_calibrated_chains.py draws."""
    rng = np.random.default_rng([seed, rig])
    configs = [tuple(int(c) for c in format(i, f"0{N}b")) for i in range(2 ** N)]
    out = [configs[0]]
    for _ in range(length):
        out.append(configs[rng.choice([i for i, c in enumerate(configs) if c != out[-1]])])
    return out


def parse_route(names):
    """Configurations from strings such as "101". A route starts hanging and moves at every step."""
    route = [tuple(int(c) for c in name) for name in names]
    if any(len(c) != N or set(c) - {0, 1} for c in route):
        raise ValueError(f"a configuration is {N} digits, each 0 or 1")
    if len(route) < 2 or route[0] != DOWN or any(a == b for a, b in zip(route, route[1:])):
        raise ValueError("a route starts at 000 and changes configuration at every step")
    return route


HOLDS = {(True, True): "stage6", (False, False): "plain", (True, False): "integral_only",
         (False, True): "offsets_only"}  # (integral state, offsets removed)


def experiment(matched_reset=False, *, grade=GRADE, seed=SEED, cohort=TRIALS, rig=None, integral=True,
               use_offsets=True, catch_only=False, route=(DOWN, UP), gate_deg=SWITCH_DEG, walk=0,
               checkpoint=None, budget=None):
    """trial(i) -> record of one rig. The defaults are the Stage 6 base point. `route` is the
    configurations visited after the catch; each motion starts where the last one ended. With
    `walk` every rig has its own route of that many motions and the reset arm is a chain too.
    `checkpoint(i)` is where rig i's state is kept when `budget` (a one-element list of motions
    left to this process) runs out; trial then raises OutOfBudget and the next call resumes."""
    rig = dict(BASE_RIG if rig is None else rig)
    route = tuple(route)
    cfg, p, hw = _conditions(N, grade, **rig)
    model = from_nominal(N, grade, **rig)
    lib = load(N, grade, variant_root(**rig), model=model)
    dt = cfg.control_dt
    frac = uncertainty(grade)
    keys = jax.random.split(jax.random.key(seed), cohort)
    fit_record = identify.make_identify(cfg, p, hw, frac, CAL_S)
    cart, ticks = identify.calibration_policy(cfg, p, hw, CAL_S)
    # Only encoder offsets vary in hw. Keep plant and cart loop state between chunks.
    calibrate = jax.jit(lambda pi, hi, s: rollout(cfg, pi, hi, s, cart, jnp.zeros(()), ticks))
    wait = jax.jit(lambda pi, hi, s, prev: rollout(
        cfg, pi, hi, s, lambda a, y, t: cart(a, y, t + ticks), prev, round(1 / dt)))
    # The last row of the tracker is the stationary hold.
    rest = np.zeros((2, 2 * N + 2))
    rest[:, 1:N + 1] = np.pi
    down = Reference(DOWN, DOWN, (0,) * N, rest, np.zeros(1), dt)
    mode = {} if integral and use_offsets else dict(hold=HOLDS[integral, use_offsets])
    if catch_only:
        mode["catch_only"] = True
    if gate_deg != SWITCH_DEG:
        mode["gate_deg"] = gate_deg
    if walk:
        mode["walk"] = walk
    elif route != (DOWN, UP):
        mode["route"] = [label(c) for c in route]

    def trial(i):
        key = keys[i]
        pi, hi = trial_params("full", key, p, hw, frac)
        visited = walk_route(seed, i, walk) if walk else route
        legs = list(zip(visited, visited[1:]))
        many = len(legs) > 1
        row = dict(trial=i, seed=seed, trials=cohort, grade=grade, **rig, **mode)
        if not catch_only and not many:
            row.update(success=False, success_cart=False, reset_success=False, reset_success_cart=False)
        s0 = reset(cfg, jax.random.fold_in(key, 1), DOWN)
        tr, state, prev = calibrate(pi, hi, s0)
        if state.failed:
            return dict(row, phase="calibration")
        record = identify.Record(np.asarray(tr.y), np.asarray(tr.cmd), False)
        start = perf_counter()
        fit = fit_record(record)
        row["fit_wall_s"] = perf_counter() - start
        # A tracker that is not given the offsets has a gate that does not use them either.
        seen = fit.offsets if use_offsets else np.zeros(N)
        saved = load_checkpoint(checkpoint(i) if checkpoint else None)
        if saved:  # the fit above is the same one; everything after it is taken from the checkpoint
            return motions(saved[0]["row"], saved[0]["seconds"], fit, pi, hi, key, legs, many, saved[1], saved[2],
                           saved[0])
        streak = 0
        for seconds in range(1, MAX_WAIT_S + 1):
            tr, state, prev = wait(pi, hi, state, prev)
            if state.failed:
                break
            streak = streak + 1 if inside_gate(tr.y[1:], seen, gate_deg) else 0
            if streak == WINDOWS:
                break
        row.update(wait_s=seconds, gate=streak == WINDOWS)
        return motions(row, seconds, fit, pi, hi, key, legs, many, state, None, None)

    def motions(row, seconds, fit, pi, hi, key, legs, many, state, chain, saved):
        i = row["trial"]
        offsets = fit.offsets if use_offsets else None
        opts = dict(hw=hw, p=fit.p, integral=integral, offsets=offsets)

        def catch_links(state):
            catch = align(design(N, grade, down, **opts), observe(hi, state.x))
            hold = make_policy(N, grade, catch, hw=hw, p=fit.p)
            run_catch = jax.jit(lambda s: rollout(cfg, pi, hi, s, lambda a, y, t: hold(a, y, t + catch.n_ticks),
                                                  init_state(catch), round(CATCH_S / dt)))
            tr, state, _ = run_catch(state)
            return float(np.max(np.abs(tr.x[:, 0]))), state

        if catch_only:
            if not row["gate"]:
                return dict(row, phase="wait" if state.failed else "timeout")
            row["catch_peak_m"], state = catch_links(state)
            return dict(row, phase="catch" if state.failed else "caught", simulated_s=CAL_S + seconds + CATCH_S)

        total = 0.0
        alive, resting = True, True  # the continuous run, and a reset arm that is a chain of its own
        first = 0                    # `chain` is that arm's plant state once it has started
        if saved:
            total, alive, resting, first = saved["total"], saved["alive"], saved["resting"], saved["next"]
        elif many:
            row["legs"] = []
        for k, (a, b) in enumerate(legs):
            if k < first:
                continue
            leg = row  # one motion: its figures sit in the record itself
            if many:
                leg = dict(start=label(a), target=label(b))
                row["legs"].append(leg)
            through = VIA.get((a, b), []) if walk else []
            if through:
                leg["via"] = [label(c) for c in through]
            start = perf_counter()
            ref, status = replan(model, lib, fit.p, [a, *through, b])
            leg.update(plan_wall_s=perf_counter() - start, plan_status=status)
            if ref is None:
                return dict(row, phase="planning")
            d = design(N, grade, ref, **opts)
            duration = d.n_ticks + round((SETTLE_S + HOLD_S) / dt)
            policy = make_policy(N, grade, d, hw=hw, p=fit.p)

            # Translate readings to the plan's angle convention once at launch.
            @jax.jit
            def swing(s, shift):
                def track(ps, y, t):
                    return policy(ps, y.at[1:].add(-shift), t)
                tr, after, _ = rollout(cfg, pi, hi, s, track, init_state(d), duration)
                return tr, after

            def launch(state):
                aligned = align(d, observe(hi, state.x))
                return jnp.diff((aligned.z_ref[0] - d.z_ref[0])[:N + 1]), aligned.z_ref[-1]

            if resting:
                if chain is None:
                    shift, goal = jnp.zeros(N), d.z_ref[-1]
                    control, after = swing(reset(cfg, key, a), shift)
                else:
                    shift, goal = launch(chain)
                    control, after = swing(chain, shift)
                leg.update({"reset_" + name: v for name, v in score(control, goal, dt).items()})
                if walk:
                    chain, resting = after, leg["reset_success"]
            if k == 0:
                if not row["gate"]:
                    return dict(row, phase="wait" if state.failed else "timeout")
                row["catch_peak_m"], state = catch_links(state)
                if state.failed:
                    return dict(row, phase="catch")
            if alive:
                shift, goal = launch(state)
                tr, after = swing(state, shift)
                leg.update(score(tr, goal, dt))
                if matched_reset:
                    replay, _ = swing(reset_for_replay(cfg, state, a), jnp.zeros(N))
                    leg.update({"matched_" + name: v for name, v in score(replay, d.z_ref[-1], dt).items()})
                state = after
                total += duration * dt
                alive = leg["success"]
            if many:
                jax.clear_caches()  # a route compiles a rollout for every motion
            if not alive and not (walk and resting):
                break
            if walk and checkpoint and k + 1 < len(legs):  # a killed process loses one motion at most
                save_checkpoint(checkpoint(i), dict(row=row, seconds=seconds, total=total, alive=alive,
                                                    resting=resting, next=k + 1), state, chain)
                if budget is not None:
                    budget[0] -= 1
                    if budget[0] <= 0:
                        raise OutOfBudget(i)
        ran = [n for n, each in enumerate(row["legs"]) if "success" in each] if many else [0]
        last = row["legs"][ran[-1]] if many else row
        outcome = "passed" if last["success"] else "swing" if last["failed"] else "hold"
        if many and outcome != "passed":
            outcome = f"leg {ran[-1] + 1}: {outcome}"
        row.update(phase=outcome, simulated_s=CAL_S + seconds + CATCH_S + total)
        return row

    return trial


def same_run(existing, want):
    """Whether a stored record belongs to the run `want` describes. A record only carries "hold",
    "catch_only" and "route" when they are not the Stage 6 hold, the whole sequence and 000 to 111."""
    have = dict(existing, hold=existing.get("hold", "stage6"), catch_only=existing.get("catch_only", False),
                route=existing.get("route", ["000", "111"]), gate_deg=existing.get("gate_deg", SWITCH_DEG),
                walk=existing.get("walk", 0))
    return all(have.get(k) == v for k, v in want.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--matched-reset", action="store_true",
                        help="also reset to rest with the continuous run's launch-time disturbances")
    parser.add_argument("--grade", default=GRADE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cohort", type=int, default=TRIALS, help="number of keys the seed is split into")
    parser.add_argument("--joint-friction", type=float, default=BASE_RIG["joint_friction"])
    parser.add_argument("--link-mass", type=float, default=BASE_RIG["link_mass"])
    parser.add_argument("--cart-mass", type=float, default=BASE_RIG["cart_mass"])
    parser.add_argument("--no-integral", action="store_true", help="the hold without its integral state")
    parser.add_argument("--no-offsets", action="store_true", help="encoder offsets not removed from the readings")
    parser.add_argument("--plain-hold", action="store_true",
                        help="the tracker from before Stage 6: --no-integral and --no-offsets together")
    parser.add_argument("--route", nargs="+", default=["000", "111"], metavar="CONFIG",
                        help="configurations visited after the catch, 000 first (default: 000 111)")
    parser.add_argument("--walk", type=int, default=0, metavar="LENGTH",
                        help="each rig's own random walk of LENGTH motions in place of --route")
    parser.add_argument("--leg-budget", type=int, metavar="N",
                        help="with --walk: stop after N motions, keeping the rig's state for the next run")
    parser.add_argument("--gate-deg", type=float, default=SWITCH_DEG,
                        help="degrees from hanging inside which the hold is switched on (default: 30)")
    parser.add_argument("--catch-only", action="store_true", help="stop after the all-down hold")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, help="default: the whole cohort")
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if args.stop is None:
        args.stop = args.cohort
    if not 0 <= args.start < args.stop <= args.cohort or args.stride < 1:
        parser.error("Invalid trial range")
    try:
        route = parse_route(args.route)
    except ValueError as exc:
        parser.error(str(exc))
    if args.catch_only and (args.matched_reset or args.walk or args.route != ["000", "111"]):
        parser.error("--catch-only runs no motion to match or to follow")
    if args.walk and (args.walk < 1 or args.matched_reset or args.route != ["000", "111"]):
        parser.error("--walk takes a length of 1 or more, and neither --route nor --matched-reset")
    if args.leg_budget is not None and (args.leg_budget < 1 or not args.walk):
        parser.error("--leg-budget is 1 or more and goes with --walk")
    if not 0 < args.gate_deg < 180:
        parser.error("--gate-deg is between 0 and 180")
    integral = not (args.plain_hold or args.no_integral)
    use_offsets = not (args.plain_hold or args.no_offsets)
    rig = dict(joint_friction=args.joint_friction, link_mass=args.link_mass, cart_mass=args.cart_mass)
    want = dict(seed=args.seed, trials=args.cohort, grade=args.grade, **rig, hold=HOLDS[integral, use_offsets],
                catch_only=args.catch_only, route=[label(c) for c in route], gate_deg=args.gate_deg, walk=args.walk)
    if args.out is None:
        if want != dict(seed=SEED, trials=TRIALS, grade=GRADE, **BASE_RIG, hold="stage6", catch_only=False,
                        route=["000", "111"], gate_deg=SWITCH_DEG, walk=0):
            parser.error("--out is required away from the Stage 6 base point")
        args.out = Path("out/recovery") / ("matched" if args.matched_reset else "base")
    args.out.mkdir(parents=True, exist_ok=True)
    trial = experiment(args.matched_reset, grade=args.grade, seed=args.seed, cohort=args.cohort, rig=rig,
                       integral=integral, use_offsets=use_offsets, catch_only=args.catch_only, route=route,
                       gate_deg=args.gate_deg, walk=args.walk,
                       checkpoint=lambda i: args.out / f"{i:02}.partial.npz",
                       budget=None if args.leg_budget is None else [args.leg_budget])
    for i in range(args.start, args.stop, args.stride):
        path = args.out / f"{i:02}.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if not same_run(existing, dict(want, trial=i)):
                parser.error(f"{path} belongs to another cohort. Use a fresh output directory.")
            first = existing["legs"][0] if "legs" in existing else existing
            if args.matched_reset and "simulated_s" in existing and "matched_success" not in first:
                parser.error(f"{path} has no matched replay. Use a fresh output directory.")
            continue
        start = perf_counter()
        try:
            row = trial(i)
        except OutOfBudget:
            print(i, "paused", flush=True)
            break
        row["wall_s"] = perf_counter() - start
        jax.clear_caches()  # every rig compiles its own rollouts; left alone they pile up
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
        (args.out / f"{i:02}.partial.npz").unlink(missing_ok=True)
        print(i, row["phase"], "reset", row.get("reset_success"), "wait", row.get("wait_s"),
              "wall", round(row["wall_s"], 1), flush=True)


if __name__ == "__main__":
    main()
