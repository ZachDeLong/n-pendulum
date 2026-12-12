"""Score a transition with the tracker designed for each trial's true physical parameters (an oracle).

usage (from the repository root):
  ./dev python scripts/score_calibrated.py --n 3 --grade mid --joint-friction 0.02 --start 000 --target 111 \
      --trials 120 --seed 1 --out out/calibrated_mid.jsonl

Each trial is the trial `run_trials` would run on that seed (the same hardware draw, plant key and
scoring) with one change: the classical tracker's gains, filter and internal model are designed
for the trial's drawn physical parameters instead of the grade's nominal ones.  The reference is
the library's, planned for the nominal rig.  Encoder offsets stay unknown to the tracker.  This
measures what a perfect calibration of the rig's constants would be worth to the tracker; it is
not something a rig can run.  One JSON line per trial is appended to --out; trials already there
are skipped.  The rate with the nominal design on the same trials is printed for comparison.

With --replan the motion is planned again for each trial's parameters as well: the library
motion's polish solve (`npend.planner.nlp.polish`) repeated for the rig's model, warm-started from
the library motion, then checked against that model (`npend.planner.verify.check`).  A trial whose
replanning fails or does not verify is recorded as a failure with `replan_status` saying why.  --first N
runs only the first N of the --trials trials (the same trials as a run without it).

With --identify SECONDS nothing is given: the rig first does a calibration run of that length
(`npend.control.identify`: links hanging, the cart on a sum of sines, encoder readings and commands
recorded), its constants are fitted to the record, and the motion is planned and the tracker
designed for the fitted constants.  The trial itself is unchanged.  This is something a rig could
do; a calibration that drives the cart off the track counts as a failed trial.  The fit depends on
the rig only, not on the transition, so --fits-from FILE takes each trial's fitted multipliers
(`theta`) from the lines of an earlier --identify run of the same grade, seed and calibration
length instead of fitting again.

--route A B C, in place of --start and --target, does the transition A to C through B: each leg's
library motion is planned again for the rig (with --replan or --identify) and the legs are joined
into one reference (`npend.planner.route.join`).

--link-mass picks a rig with heavier links (`params.nominal`; with --joint-friction 0.2 --link-mass 10
the base rig of stage 6).  --cart-drive keeps the cart's friction and force limit at those of a cart that many
times the grade's while --cart-mass sets its mass, so the cart's mass changes alone (stage 6, run 13; such a
run skips the comparison with the nominal design).  --integral gives the hold the integral of the cart's position error as a state
(`npend.control.tracker.design`), and --use-offsets, with --identify, has the tracker remove the encoder
offsets the calibration read at rest; both are off unless given, so earlier runs are reproduced by their
own commands.  Every record carries the cart's peak excursion in the hold window (`hold_cart_m`), its
position and speed at the end of the trial (`end_cart_m`, `end_cart_speed_mps`), its mean speed over the last
second (`end_cart_mean_speed_mps`) and `success_cart`: the
success rule plus the cart at rest near the centre (`npend.control.evaluate.cart_ok`).

--set NAME=VALUE ... changes one hardware figure of the grade for the plant and for the controller that is
built for it (a stage 6 sweep point; `OVERRIDES` lists the names).  None of them needs another reference
library.  The comparison with the nominal design at the end is skipped for such a run.
"""

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("OMP_NUM_THREADS", "1")
flag = "--xla_cpu_multi_thread_eigen=false"
if flag not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + flag).strip()
del flag

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

from npend.control.evaluate import (BAND, CART_END_M, CART_END_SPEED, CART_REST_S, HOLD_S, SETTLE_S, cart_ok,  # noqa: E402
                                    controller_settings)
from npend.planner.batch import _worker_env, _Workers  # noqa: E402

MAX_WORKERS = 6
# --set names: what each changes.  The controller is designed for the changed hardware (it knows its own delay,
# motor lag and encoder resolution); the spread, the pushes and the offsets are drawn per trial and unknown to it.
OVERRIDES = {
    "push_scale": "size of the random pushes, as a share of the reference load (grades: 0.05)",
    "push_rate": "pushes per second (grades: 0.5)",
    "spread": "per-trial spread of masses, lengths, centres of mass and inertias (grades: 0.10, 0.05, 0.02)",
    "enc_bits": "joint encoder resolution in bits per turn (grades: 12, 16, 20)",
    "enc_offset_deg": "largest fixed offset of a joint encoder, degrees (default 0.05)",
    "delay_s": "command delay, s; a whole number of control ticks (grades: 4e-3, 2e-3, 5e-4)",
    "motor_lag_s": "motor lag time constant, s (grades: 5e-3, 2e-3, 1e-3)",
    "f_max": "motor force limit, N, for the plant and the tracker; the library and the replanning keep the rig's own "
             "(pushes on the cart are a share of it, so they grow with it)",
}


def apply_overrides(cfg, hw, grade: str, overrides: dict):
    """(hw, frac) of a sweep point: the grade's hardware and parameter spread with `overrides` applied.
    Also sets `params.ENC_OFFSET_MAX` for "enc_offset_deg" (call it in every process that draws trials)."""
    import math

    import jax.numpy as jnp

    from npend import params
    frac = params.uncertainty(grade)
    for name, v in overrides.items():
        if name not in OVERRIDES:
            raise ValueError(f"unknown --set name {name!r}; known: {sorted(OVERRIDES)}")
        if name == "spread":
            frac = float(v)
        elif name == "enc_bits":
            hw = hw._replace(enc_res=jnp.asarray(2 * math.pi / 2 ** float(v), jnp.float64))
        elif name == "enc_offset_deg":
            params.ENC_OFFSET_MAX = math.radians(float(v))
        elif name == "delay_s":
            hw = hw._replace(delay_steps=jnp.asarray(params._phys_steps(float(v), "delay"), jnp.int32))
        elif name == "motor_lag_s":
            hw = hw._replace(tau_motor=jnp.asarray(float(v), jnp.float64))
        else:
            hw = hw._replace(**{name: jnp.asarray(float(v), jnp.float64)})
    return hw, frac


def _config(text: str) -> tuple:
    return tuple(int(c) for c in text)


def _task(job):
    """A share of the trials in a worker: (0, list of per-trial records, ok)."""
    import jax
    import jax.numpy as jnp

    from npend.control import identify as ident
    from npend.control.evaluate import _conditions, trial_params
    from npend.control.tracker import design, init_state, make_policy
    from npend.env import reset, rollout_reduce
    from npend.params import variant_root
    import numpy as np

    from npend.planner.library import load
    from npend.planner.model import from_nominal
    from npend.planner.rig import replan
    from npend.planner.route import join

    _, spec, indices = job
    from npend.control import lqg
    for name in ("HOLD_DOWN_ANGLE", "HOLD_DOWN_RATE"):               # a probe's knobs, set in every worker
        setattr(lqg, name, spec["controller"].get(name, 1.0))
    n, grade, jf, tip = spec["n"], spec["grade"], spec["joint_friction"], spec["last_tip_mass"]
    lm, cm, cd = spec["link_mass"], spec.get("cart_mass", 1.0), spec.get("cart_drive")
    t0 = time.perf_counter()
    try:
        cfg, p, hw = _conditions(n, grade, jf, "full", tip, lm, cm, cd)
        hw, frac = apply_overrides(cfg, hw, grade, spec["overrides"])
        if spec["overrides"]:
            from npend import checks
            checks.validate(cfg, p, hw, frac)
        root = variant_root(jf, tip, lm, cm, cd) if spec["library_root"] is None else spec["library_root"]
        model = from_nominal(n, grade, joint_friction=jf, last_tip_mass=tip, link_mass=lm, cart_mass=cm, cart_drive=cd)
        lib = load(n, grade, root, model=model)
        chain = [tuple(c) for c in spec["route"]]
        ref0 = join([lib.reference(a, b) for a, b in zip(chain, chain[1:])])
        dt = cfg.control_dt
        S, H = round(SETTLE_S / dt), round(HOLD_S / dt)
        R = round(CART_REST_S / dt)                        # ticks of the cart rule's last second

        fit_fn = (ident.make_identify(cfg, p, hw, frac, spec["identify"])
                  if spec["identify"] is not None else None)
        keys = jax.random.split(jax.random.key(spec["seed"]), spec["trials"])
        records = []
        for i in indices:
            p_i, hw_i = trial_params("full", keys[i], p, hw, frac)
            ref, note, extra = ref0, None, {}
            p_d = p_i                                      # the parameters the planner and tracker are given
            offsets = None                                 # the joint encoder offsets the tracker is given
            if fit_fn is not None and i in spec["fits"]:
                theta, offsets = spec["fits"][i]
                theta = np.asarray(theta)
                p_d = ident.with_multipliers(p, jnp.asarray(theta))
                extra = dict(theta=[float(v) for v in theta], fit_reused=True)
                if offsets is not None:
                    extra["offsets"] = [float(v) for v in offsets]
            elif fit_fn is not None:
                rec = ident.calibration_run(cfg, p, p_i, hw_i, jax.random.fold_in(keys[i], 1), spec["identify"])
                if rec.failed:
                    records.append(dict(trial=i, success=False, failed=True, hold_err_deg=None, track_use=None,
                                        replan_status="calibration left the track", **spec["line"]))
                    continue
                fit = fit_fn(rec)
                p_d, offsets = fit.p, fit.offsets
                extra = dict(fit_cost0=fit.cost0, fit_cost=fit.cost, fit_dropped=fit.dropped,
                             offsets=[float(v) for v in fit.offsets],
                             theta=[float(v) for v in fit.theta],
                             theta_error=[float(v) for v in fit.theta - np.concatenate(
                                 [np.log(np.asarray(getattr(p_i, f) / getattr(p, f))).ravel() for f in ident.FIELDS])])
            if spec["replan"]:
                ref, note = replan(model, lib, p_d, chain, keep_unverified=spec.get("keep_unverified", False))
                if ref is None:
                    records.append(dict(trial=i, success=False, failed=True, hold_err_deg=None, track_use=None,
                                        replan_status=note, **extra, **spec["line"]))
                    continue
            K = len(ref.f)
            target = jnp.asarray(ref.x[-1, 1:n + 1], jnp.float64)
            if not spec["use_offsets"]:
                offsets = None
            if spec["use_offsets"] and offsets is None:
                raise ValueError(f"--use-offsets: trial {i} has no offsets (they come from --identify, or from "
                                 "--fits-from lines that carry them)")
            d = design(n, grade, ref, hw=hw, p=p_d, integral=spec["integral"], offsets=offsets)
            policy = make_policy(n, grade, d, hw=hw, p=p_d)
            x_end = float(ref.x[-1, 0])

            def reduce(acc, t, s, ps, cmd):
                failed, hold, peak, hold_cart, rest_v = acc
                err = jnp.abs(s.x[1:n + 1] - target).max()
                in_hold = t >= K + S
                return (failed | s.failed, jnp.where(in_hold, jnp.maximum(hold, err), hold),
                        jnp.maximum(peak, jnp.abs(s.x[0]) / hw_i.track_half),
                        jnp.where(in_hold, jnp.maximum(hold_cart, jnp.abs(s.x[0] - x_end)), hold_cart),
                        rest_v + jnp.where(t >= K + S + H - R, jnp.abs(s.x[n + 1]) / R, 0.0))

            def whole(s0):
                acc, s_end, _ = rollout_reduce(cfg, p_i, hw_i, s0, policy, init_state(d), K + S + H,
                                               (jnp.zeros((), bool), jnp.zeros(()), jnp.zeros(()), jnp.zeros(()), jnp.zeros(())), reduce)
                return acc + (s_end.x[0], s_end.x[n + 1])

            failed, hold, peak, hold_cart, rest_v, end_x, end_v = (float(v) for v in jax.jit(whole)(reset(cfg, keys[i], chain[0])))
            ok = bool(not failed and hold <= BAND)
            records.append(dict(trial=i, success=ok, failed=bool(failed),
                                hold_err_deg=float(jnp.degrees(hold)), track_use=peak, hold_cart_m=hold_cart,
                                end_cart_m=end_x, end_cart_speed_mps=end_v, end_cart_mean_speed_mps=rest_v,
                                success_cart=bool(ok and cart_ok(end_x, rest_v, x_end)),
                                replan_status=note, **extra, **spec["line"]))
            jax.clear_caches()
    except Exception as exc:
        return 0, dict(error=f"{type(exc).__name__}: {exc}", seconds=time.perf_counter() - t0), False
    return 0, dict(records=records, seconds=time.perf_counter() - t0), True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--grade", required=True, choices=["lab", "mid", "hobby"])
    ap.add_argument("--joint-friction", type=float, required=True,
                    help="joint Coulomb friction as a multiple of MU_JOINT (1e-3 N m); required, there is no default rig: 0.02 is the low-friction variant, 1 the starting value at which two and three links fail")
    ap.add_argument("--last-tip-mass", type=float, default=0.0)
    ap.add_argument("--link-mass", type=float, default=1.0, help="weight of every link as a multiple of the default")
    ap.add_argument("--cart-mass", type=float, default=1.0, help="cart mass, and its friction, as a multiple of the grade's own")
    ap.add_argument("--cart-drive", type=float, default=None,
                    help="cart friction and force limit taken at a cart this multiple of the grade's, so --cart-mass changes the mass alone (default: --cart-mass)")
    ap.add_argument("--integral", action="store_true",
                    help="the hold carries the integral of the cart's position error as a state")
    ap.add_argument("--use-offsets", action="store_true",
                    help="with --identify: the tracker removes the encoder offsets the calibration read at rest")
    ap.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE",
                    help="hardware figures of this sweep point: " + "; ".join(f"{k}: {v}" for k, v in OVERRIDES.items()))
    ap.add_argument("--library-root", default=None, help="default: the variant's stored library")
    ap.add_argument("--start", type=_config, default=None)
    ap.add_argument("--target", type=_config, default=None)
    ap.add_argument("--route", type=_config, nargs="+", default=None, help="a chain of configurations, e.g. 001 000 011")
    ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--replan", action="store_true", help="also plan the motion again for each trial's parameters")
    ap.add_argument("--keep-unverified", action="store_true",
                    help="diagnostic: track a replanned motion that fails its check instead of counting the trial as failed")
    ap.add_argument("--first", type=int, default=None, help="run only the first N trials")
    ap.add_argument("--identify", type=float, default=None,
                    help="s of calibration run: fit the rig's constants from it instead of being given them (implies --replan)")
    ap.add_argument("--fits-from", default=None, help="JSON lines of an earlier --identify run to take the fits from")
    ap.add_argument("--hold-down", type=float, nargs=2, default=None, metavar=("ANGLE", "RATE"),
                    help="lqg.HOLD_DOWN_ANGLE and HOLD_DOWN_RATE for this run (a probe's knob)")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"at most {MAX_WORKERS} (default)")
    ap.add_argument("--out", required=True, help="JSON lines file, appended to")
    args = ap.parse_args()
    if args.hold_down is not None:
        from npend.control import lqg
        lqg.HOLD_DOWN_ANGLE, lqg.HOLD_DOWN_RATE = args.hold_down
    if not 1 <= args.workers <= MAX_WORKERS:
        ap.error(f"--workers must be 1 to {MAX_WORKERS}")
    if args.identify is not None:
        args.replan = True
    if args.use_offsets and args.identify is None:
        ap.error("--use-offsets needs --identify")
    if (args.route is None) == (args.start is None or args.target is None):
        ap.error("give --start and --target, or --route")
    route = [args.start, args.target] if args.route is None else args.route
    if len(route) < 2:
        ap.error("--route needs at least two configurations")
    args.start, args.target = route[0], route[-1]
    settings = dict(n=args.n, grade=args.grade, joint_friction=args.joint_friction, last_tip_mass=args.last_tip_mass,
                    library_root=args.library_root, start=list(args.start), target=list(args.target),
                    route=[list(c) for c in route], trials=args.trials,
                    seed=args.seed, realism="full", replan=args.replan, identify=args.identify,
                    design="true physical parameters" if args.identify is None else "parameters fitted to a calibration run",
                    controller=controller_settings("classical"))
    overrides = {}
    for item in args.set:
        name, _, value = item.partition("=")
        if name not in OVERRIDES or not value:
            ap.error(f"--set takes NAME=VALUE with NAME one of {sorted(OVERRIDES)}, got {item!r}")
        overrides[name] = float(value)
    new = dict(link_mass=args.link_mass, integral=args.integral, use_offsets=args.use_offsets, overrides=overrides)
    if args.cart_mass != 1.0:                    # lines of runs on the grade's own cart do not carry it
        new["cart_mass"] = args.cart_mass
    if args.keep_unverified:
        new["keep_unverified"] = True
    if args.cart_drive is not None and args.cart_drive != args.cart_mass:    # nor do lines whose cart friction and force follow its mass
        new["cart_drive"] = args.cart_drive
    if new != dict(link_mass=1.0, integral=False, use_offsets=False, overrides={}):    # lines of earlier runs carry none of these
        settings.update(new, cart_rule=dict(end_m=CART_END_M, end_speed_mps=CART_END_SPEED, rest_s=CART_REST_S))
        if args.integral:
            from npend.control import lqg
            settings["controller"] = dict(settings["controller"], Q_CART_INT=lqg.Q_CART_INT, INT_FORCE_CAP=lqg.INT_FORCE_CAP)
    done = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as fh:
            for rec in map(json.loads, filter(str.strip, fh)):
                other = {k: rec.get(k) for k in settings if rec.get(k) != settings[k]}
                if other:
                    ap.error(f"{args.out} holds a run with other settings ({other}); give this run its own --out")
                done[rec["trial"]] = rec
    count = args.trials if args.first is None else min(args.first, args.trials)
    todo = [i for i in range(count) if i not in done]
    print(f"n={args.n} {args.grade} jf {args.joint_friction:g} "
          f"{'>'.join(''.join(map(str, c)) for c in route)}: {args.trials} trials on seed {args.seed}, {len(done)} in {args.out}, "
          f"{len(todo)} to run", flush=True)
    fits = {}
    if args.fits_from is not None:
        if args.identify is None:
            ap.error("--fits-from needs --identify")
        with open(args.fits_from, encoding="utf-8") as fh:
            for rec in map(json.loads, filter(str.strip, fh)):
                same = all(rec.get(k) == settings[k] for k in ("n", "grade", "joint_friction", "last_tip_mass", "trials",
                                                               "seed", "identify")) and rec.get("link_mass", 1.0) == args.link_mass and rec.get("cart_mass", 1.0) == args.cart_mass \
                    and rec.get("cart_drive") == new.get("cart_drive") \
                    and rec.get("overrides", {}) == overrides
                if not same:
                    ap.error(f"{args.fits_from} is from a run on another rig set (rig, grade, seed, trials or calibration)")
                if "theta" in rec:
                    fits[rec["trial"]] = (rec["theta"], rec.get("offsets"))
    spec = dict(new, **settings, line=settings, fits=fits)
    workers = min(args.workers, max(len(todo), 1))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.perf_counter()
    with contextlib.ExitStack() as stack:
        jobs = [(0, spec, todo[w::workers * 4]) for w in range(workers * 4) if todo[w::workers * 4]]
        if workers > 1 and len(jobs) > 1:
            stack.enter_context(_worker_env())
            outputs = stack.enter_context(_Workers(workers, _task)).run(jobs)
        else:
            outputs = map(_task, jobs)
        for _, out, ok in outputs:
            if not ok:
                print(f"[{time.perf_counter() - t0:.0f} s] ERROR {out['error'] if isinstance(out, dict) else out.message}",
                      flush=True)
                continue
            with open(args.out, "a", encoding="utf-8", newline="\n") as fh:
                for rec in out["records"]:
                    fh.write(json.dumps(rec) + "\n")
                    done[rec["trial"]] = rec
            ok_n = sum(r["success"] for r in done.values())
            print(f"[{time.perf_counter() - t0:.0f} s] {len(done)} trials, {ok_n} succeeded", flush=True)

    rate = sum(r["success"] for r in done.values()) / max(len(done), 1)
    if overrides or "cart_drive" in new:
        print(f"done, {time.perf_counter() - t0:.0f} s; {rate:.3f} of {len(done)} at {overrides} "
              "(no comparison with the nominal design at a sweep point)", flush=True)
        return
    from npend.control.evaluate import run_trials
    import numpy as np
    stats = run_trials(args.n, args.grade, args.start, args.target, trials=args.trials, seed=args.seed,
                       joint_friction=args.joint_friction, last_tip_mass=args.last_tip_mass,
                       library_root=args.library_root, link_mass=args.link_mass, cart_mass=args.cart_mass)
    ran = sorted(done)
    base = float(np.asarray(stats.success)[ran].mean()) if ran else float("nan")
    rate = sum(r["success"] for r in done.values()) / max(len(done), 1)
    unplanned = sum(r.get("replan_status") not in (None, "verified") for r in done.values())
    fails = sum(r["failed"] for r in done.values()) - unplanned
    what = "planned and designed" if args.replan else "designed"
    whose = "true" if args.identify is None else "identified"
    print(f"done, {time.perf_counter() - t0:.0f} s; {what} for the {whose} parameters: {rate:.3f} of {len(done)} "
          f"({fails} plant failures, {len(done) - fails - unplanned - round(rate * len(done))} band failures, "
          f"{unplanned} not replanned); designed for the nominal parameters, the same {len(done)} trials: {base:.3f}",
          flush=True)


if __name__ == "__main__":
    main()
