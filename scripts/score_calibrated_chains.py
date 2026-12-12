"""Chained runs for a rig that has identified itself: each rig does a random sequence of transitions.

usage (from the repository root):
  ./dev python scripts/score_calibrated_chains.py --n 3 --grade mid --joint-friction 0.02 --trials 120 --first 60 \
      --seed 1 --identify 10 --fits-from out/fits_mid_s1.jsonl --length 20 --via 001_011=000 \
      --out out/id_chains_mid.jsonl

Rig i is trial i's hardware draw of `scripts/score_calibrated.py` on that seed, with the constants
fitted to its calibration run taken from --fits-from (an --identify run of the same grade, seed
and calibration length).  It does a random walk of --length transitions from all-down.  Each
transition's library motion is planned again for the fitted rig (`npend.planner.rig.replan`), the
classical tracker is designed for it, and the trial rule is applied: 2 s to settle, then every
link within 5 degrees for 10 s and no plant failure.  The next transition starts from the plant
state the last one ended in (whole turns taken off the link angles), with the planned reference,
which starts at the track centre, and a fresh tracker.  A rig's chain stops at its first failed
transition.  --via A_B=C does the transition A to B through C.  One JSON line per (rig, step) is
appended to --out; rigs already complete there are skipped.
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

import numpy as np  # noqa: E402

from npend.control.evaluate import BAND, HOLD_S, SETTLE_S, controller_settings  # noqa: E402
from npend.planner.batch import _worker_env, _Workers  # noqa: E402
from npend.planner.library import transition_id  # noqa: E402

MAX_WORKERS = 6


def _name(config) -> str:
    return "".join(str(v) for v in config)


def walk(seed: int, rig: int, n: int, length: int) -> list:
    """Rig `rig`'s random walk over the 2^n configurations from all-down."""
    rng = np.random.default_rng([seed, rig])
    configs = [tuple(int(c) for c in format(i, f"0{n}b")) for i in range(2 ** n)]
    out = [configs[0]]
    for _ in range(length):
        out.append(configs[rng.choice([i for i, c in enumerate(configs) if c != out[-1]])])
    return out


def _task(job):
    """A share of the rigs in a worker: (0, list of step records, ok)."""
    import jax
    import jax.numpy as jnp

    from npend.control import identify as ident
    from npend.control.evaluate import _conditions, trial_params
    from npend.control.tracker import design, init_state, make_policy
    from npend.env import reset, rollout_reduce
    from npend.params import uncertainty, variant_root
    from npend.planner.library import load
    from npend.planner.model import from_nominal
    from npend.planner.rig import replan

    _, spec, rigs = job
    n, grade, jf, tip = spec["n"], spec["grade"], spec["joint_friction"], spec["last_tip_mass"]
    lm, cm = spec.get("link_mass", 1.0), spec.get("cart_mass", 1.0)
    t0 = time.perf_counter()
    try:
        cfg, p, hw = _conditions(n, grade, jf, "full", tip, lm, cm)
        model = from_nominal(n, grade, joint_friction=jf, last_tip_mass=tip, link_mass=lm, cart_mass=cm)
        lib = load(n, grade, variant_root(jf, tip, lm, cm), model=model)
        dt = cfg.control_dt
        S, H = round(SETTLE_S / dt), round(HOLD_S / dt)
        keys = jax.random.split(jax.random.key(spec["seed"]), spec["trials"])
        records = []
        for i in rigs:
            p_i, hw_i = trial_params("full", keys[i], p, hw, uncertainty(grade))
            p_d = ident.with_multipliers(p, jnp.asarray(spec["fits"][str(i)]))
            offsets = spec["offsets"].get(str(i)) if spec.get("use_offsets") else None
            configs = walk(spec["seed"], i, n, spec["length"])
            s = reset(cfg, keys[i], configs[0])
            for step, (a, b) in enumerate(zip(configs, configs[1:])):
                chain = [a] + [tuple(c) for c in spec["via"].get(transition_id(a, b), [])] + [b]
                line = dict(rig=i, step=step, transition=transition_id(a, b), route=[_name(c) for c in chain],
                            start_cart_m=float(s.x[0]), start_speed_mps=float(s.x[n + 1]), **spec["line"])
                ref, note = replan(model, lib, p_d, chain)
                if ref is None:
                    records.append(dict(line, success=False, failed=True, hold_err_deg=None, replan_status=note))
                    break
                K = len(ref.f)
                target = jnp.asarray(ref.x[-1, 1:n + 1], jnp.float64)
                turns = 2 * jnp.pi * jnp.round((s.x[1:n + 1] - jnp.asarray(ref.x[0, 1:n + 1])) / (2 * jnp.pi))
                s = s._replace(x=s.x.at[1:n + 1].add(-turns))
                d = design(n, grade, ref, hw=hw, p=p_d, integral=spec.get("integral", False), offsets=offsets)
                policy = make_policy(n, grade, d, hw=hw, p=p_d)

                def reduce(acc, t, st, ps, cmd):
                    failed, hold = acc
                    err = jnp.abs(st.x[1:n + 1] - target).max()
                    return failed | st.failed, jnp.where(t >= K + S, jnp.maximum(hold, err), hold)

                run = jax.jit(lambda s0: rollout_reduce(cfg, p_i, hw_i, s0, policy, init_state(d), K + S + H,
                                                        (jnp.zeros((), bool), jnp.zeros(())), reduce)[:2])
                (failed, hold), s = run(s)
                ok = bool(not failed and float(hold) <= BAND)
                records.append(dict(line, success=ok, failed=bool(failed), hold_err_deg=float(jnp.degrees(hold)),
                                    replan_status=note))
                jax.clear_caches()
                if not ok:
                    break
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
    ap.add_argument("--link-mass", type=float, default=1.0, help="link weight as a multiple of the starting links")
    ap.add_argument("--cart-mass", type=float, default=1.0, help="cart as a multiple of the grade's")
    ap.add_argument("--integral", action="store_true", help="hold with the integral of the cart's position error")
    ap.add_argument("--use-offsets", action="store_true", help="remove the encoder offsets the calibration read at rest")
    ap.add_argument("--trials", type=int, required=True, help="the trial count of the --identify run (it fixes the rigs)")
    ap.add_argument("--first", type=int, default=None, help="use only the first N rigs")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--identify", type=float, required=True, help="s of calibration the fits were made from")
    ap.add_argument("--fits-from", required=True, help="JSON lines of a score_calibrated.py --identify run")
    ap.add_argument("--length", type=int, default=20, help="transitions per rig")
    ap.add_argument("--via", nargs="*", default=[], help="A_B=C[,D]: do the transition A to B through C (and D)")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"at most {MAX_WORKERS} (default)")
    ap.add_argument("--out", required=True, help="JSON lines file, appended to")
    args = ap.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        ap.error(f"--workers must be 1 to {MAX_WORKERS}")
    via = {}
    for item in args.via:
        pair, _, through = item.partition("=")
        via[pair] = [[int(c) for c in name] for name in through.split(",")]
    settings = dict(n=args.n, grade=args.grade, joint_friction=args.joint_friction, last_tip_mass=args.last_tip_mass,
                    trials=args.trials, seed=args.seed, identify=args.identify, length=args.length, via=via,
                    realism="full", controller=controller_settings("classical"))
    for key, value, default in (("link_mass", args.link_mass, 1.0), ("cart_mass", args.cart_mass, 1.0),
                                ("integral", args.integral, False), ("use_offsets", args.use_offsets, False)):
        if value != default:                          # lines of runs on the grade's own rig do not carry these
            settings[key] = value
    fits, offsets = {}, {}
    with open(args.fits_from, encoding="utf-8") as fh:
        for rec in map(json.loads, filter(str.strip, fh)):
            if any(rec.get(k) != settings[k] for k in ("n", "grade", "joint_friction", "last_tip_mass", "trials", "seed",
                                                         "identify")) or any(
                    rec.get(k, 1.0) != settings.get(k, 1.0) for k in ("link_mass", "cart_mass")):
                ap.error(f"{args.fits_from} is from a run on another rig set (grade, seed, trials or calibration)")
            if "theta" in rec:
                fits[str(rec["trial"])] = rec["theta"]
                if "offsets" in rec:
                    offsets[str(rec["trial"])] = rec["offsets"]
    if args.use_offsets and set(fits) - set(offsets):
        ap.error(f"--use-offsets: {args.fits_from} has fits without encoder offsets")
    count = args.trials if args.first is None else min(args.first, args.trials)
    lines = []
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as fh:
            lines = [json.loads(text) for text in fh if text.strip()]
        for rec in lines:
            other = {k: rec.get(k) for k in settings if rec.get(k) != settings[k]}
            if other:
                ap.error(f"{args.out} holds a run with other settings ({other}); give this run its own --out")

    def complete(i):
        mine = [r for r in lines if r["rig"] == i]
        return bool(mine) and (len(mine) == args.length or not mine[-1]["success"])

    done = {i for i in range(count) if complete(i)}
    lines = [r for r in lines if r["rig"] in done]
    todo = [i for i in range(count) if i not in done and str(i) in fits]
    missing = [i for i in range(count) if str(i) not in fits]
    print(f"n={args.n} {args.grade} jf {args.joint_friction:g}: {count} rigs, {len(done)} in {args.out}, {len(todo)} to "
          f"run, {len(missing)} without a fit, chains of {args.length}, seed {args.seed}, via {via or 'nothing'}", flush=True)
    spec = dict(settings, line=settings, fits=fits, offsets=offsets)
    workers = min(args.workers, max(len(todo), 1))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.perf_counter()
    with contextlib.ExitStack() as stack:
        jobs = [(0, spec, todo[w::workers * 2]) for w in range(workers * 2) if todo[w::workers * 2]]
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
            lines += out["records"]
            print(f"[{time.perf_counter() - t0:.0f} s] {len({r['rig'] for r in lines})} rigs, "
                  f"{sum(r['success'] for r in lines)} of {len(lines)} attempted transitions succeeded", flush=True)

    per = {}
    for r in lines:
        a = per.setdefault(r["transition"], [0, 0])
        a[0] += 1
        a[1] += r["success"]
    rigs = {r["rig"] for r in lines}
    finished = sum(1 for i in rigs if sum(r["success"] for r in lines if r["rig"] == i) == args.length)
    won = sum(r["success"] for r in lines)
    print(f"done, {time.perf_counter() - t0:.0f} s; {won} of {len(lines)} attempted transitions succeeded "
          f"({won / max(len(lines), 1):.4f}); {finished} of {len(rigs)} rigs finished all {args.length}; "
          f"{sum(r['failed'] and r['replan_status'] == 'verified' for r in lines)} plant failures, "
          f"{sum(not r['success'] and not r['failed'] for r in lines)} band failures, "
          f"{sum(r['replan_status'] != 'verified' for r in lines)} not replanned", flush=True)
    for t in sorted(per):
        if per[t][1] < per[t][0]:
            print(f"  {t}: {per[t][1]}/{per[t][0]}", flush=True)


if __name__ == "__main__":
    main()
