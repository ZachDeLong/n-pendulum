"""Score transitions inside chained runs: each rig does a random sequence of transitions in a row.

usage (from the repository root):
  ./dev python scripts/score_chains.py --n 3 --grade lab --joint-friction 0.02 \
      --library-root data/references_jf0.02_selected_adaptive --tracker adaptive \
      --sequences 24 --rigs 50 --length 20 --seed 1 --out out/score_chains_s1.jsonl

A sequence is a random walk over the configurations, --length transitions long, starting all-down.
--rigs rigs (hardware draws, `full` realism) each run the whole sequence: every transition is the
route `scripts/score_routes.py` would use (`npend.planner.route.best_routes` on the library's
selection-seed rates), tracked and then held for 2 s plus the 10 s window, and scored by the trial
rule (no plant failure, every link within 5 degrees in the window).  The next transition starts
from the plant state the last one ended in: the cart where it is and moving as it is, the motor
and its delay line as they are; only whole turns are taken off the link angles.  Its reference is
the planned one, which starts at the track centre, and the tracker is started afresh (its
damping estimate too).  A rig's chain stops at its first failed transition; later transitions of
that rig are not attempted and not counted.

One JSON line per (sequence, step) is appended to --out: the transition, its route, how many rigs
attempted it and how many succeeded, plant and band failures, and the cart's distance from the
centre and speed at the start of the transition.  At the end the per-transition rates over all
attempts are printed.  A sequence already complete in --out is skipped.
"""

import os

os.environ["JAX_PLATFORMS"] = "cpu"                      # the simulator is double precision on the CPU
os.environ.setdefault("OMP_NUM_THREADS", "1")
flag = "--xla_cpu_multi_thread_eigen=false"
if flag not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + flag).strip()
del flag

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from npend.control.evaluate import TRACKERS, controller_settings  # noqa: E402
from npend.planner.batch import _worker_env, _Workers  # noqa: E402
from npend.planner.library import transition_id  # noqa: E402
from npend.planner.route import DWELL_S, MAX_LEGS, MIN_GAIN, best_routes  # noqa: E402
from score_routes import direct_rates, library_identity  # noqa: E402  (scripts/ is on the path when this runs)

MAX_WORKERS = 6


def _name(config) -> str:
    return "".join(str(v) for v in config)


def sequence(rng, n: int, length: int) -> list:
    """A random walk over the 2^n configurations from all-down: each step goes to another one, uniformly."""
    configs = [tuple(int(c) for c in format(i, f"0{n}b")) for i in range(2 ** n)]
    walk = [configs[0]]
    for _ in range(length):
        walk.append(configs[rng.choice([i for i, c in enumerate(configs) if c != walk[-1]])])
    return walk


def _task(job):
    """One sequence in a worker: (0, list of step records, ok)."""
    import jax
    import jax.numpy as jnp

    from npend.control.evaluate import _conditions, run_reference_trials_from, tracker_design
    from npend.env import reset
    from npend.planner.library import load
    from npend.planner.model import from_nominal
    from npend.planner.route import join

    _, spec, index, walk, routes = job
    n, grade, jf, tip, tracker = spec["n"], spec["grade"], spec["joint_friction"], spec["last_tip_mass"], spec["tracker"]
    t0 = time.perf_counter()
    try:
        cfg, p, hw = _conditions(n, grade, jf, "full", tip)
        lib = load(n, grade, spec["library_root"], model=from_nominal(n, grade, joint_friction=jf, last_tip_mass=tip))
        keys = jax.random.split(jax.random.fold_in(jax.random.key(spec["seed"]), index), spec["rigs"])
        s = jax.vmap(lambda k: reset(cfg, k, walk[0]))(keys)
        alive = np.ones(spec["rigs"], bool)
        records = []
        for step, (a, b) in enumerate(zip(walk, walk[1:])):
            path = routes[(a, b)]
            ref = join([lib.reference(u, v) for u, v in zip(path, path[1:])], spec["dwell"])
            angles = s.x[:, 1:n + 1]                                   # whole turns off, nearest the reference start
            turns = 2 * jnp.pi * jnp.round((angles - jnp.asarray(ref.x[0, 1:n + 1])) / (2 * jnp.pi))
            s = s._replace(x=s.x.at[:, 1:n + 1].add(-turns))
            cart, speed = np.abs(np.asarray(s.x[:, 0]))[alive], np.abs(np.asarray(s.x[:, n + 1]))[alive]
            stats, s = run_reference_trials_from(n, grade, ref, keys, s, jf, "full", tip, tracker,
                                                 d=tracker_design(tracker, n, grade, ref, hw, p))
            ok = alive & stats.success
            records.append(dict(
                sequence=index, step=step, transition=transition_id(a, b), route=[_name(c) for c in path],
                T=len(ref.f) * ref.control_dt, attempts=int(alive.sum()), successes=int(ok.sum()),
                plant_failures=int((alive & stats.failed).sum()),
                band_failures=int((alive & ~stats.failed & ~stats.success).sum()),
                start_cart_median_m=float(np.median(cart)) if cart.size else None,
                start_cart_max_m=float(cart.max()) if cart.size else None,
                start_speed_max_mps=float(speed.max()) if speed.size else None, **spec["line"]))
            alive = ok
            jax.clear_caches()                                         # each reference length compiles its own program
    except Exception as exc:
        return 0, dict(sequence=index, error=f"{type(exc).__name__}: {exc}", seconds=time.perf_counter() - t0), False
    return 0, dict(sequence=index, records=records, completed=int(alive.sum()), seconds=time.perf_counter() - t0), True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--grade", required=True, choices=["lab", "mid", "hobby"])
    ap.add_argument("--joint-friction", type=float, required=True,
                    help="joint Coulomb friction as a multiple of MU_JOINT (1e-3 N m); required, there is no default rig: 0.02 is the low-friction variant, 1 the starting value at which two and three links fail")
    ap.add_argument("--last-tip-mass", type=float, default=0.0)
    ap.add_argument("--library-root", required=True, help="a library written by scripts/select_by_trials.py")
    ap.add_argument("--tracker", default="classical", choices=TRACKERS)
    ap.add_argument("--sequences", type=int, required=True)
    ap.add_argument("--rigs", type=int, required=True, help="rigs per sequence")
    ap.add_argument("--length", type=int, default=20, help="transitions per sequence")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-legs", type=int, default=MAX_LEGS)
    ap.add_argument("--min-gain", type=float, default=MIN_GAIN)
    ap.add_argument("--dwell", type=float, default=DWELL_S)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"at most {MAX_WORKERS} (default)")
    ap.add_argument("--out", required=True, help="JSON lines file, appended to")
    args = ap.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        ap.error(f"--workers must be 1 to {MAX_WORKERS}")
    n, grade, jf, tip, root = args.n, args.grade, args.joint_friction, args.last_tip_mass, args.library_root
    routes = best_routes(direct_rates(root, n, grade, args.tracker), args.max_legs, args.min_gain)
    settings = dict(seed=args.seed, rigs=args.rigs, length=args.length, library_root=root, joint_friction=jf,
                    last_tip_mass=tip, realism="full", tracker=args.tracker, controller=controller_settings(args.tracker),
                    max_legs=args.max_legs, min_gain=args.min_gain, dwell=args.dwell,
                    **library_identity(root, n, grade, args.seed))
    rng = np.random.default_rng(args.seed)
    walks = [sequence(rng, n, args.length) for _ in range(args.sequences)]

    lines = []
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as fh:
            lines = [json.loads(text) for text in fh if text.strip()]
        for rec in lines:
            other = {k: rec.get(k) for k in settings if rec.get(k) != settings[k]}
            if other:
                ap.error(f"{args.out} holds a run with other settings ({other}); give this run its own --out")
    done = {i for i in range(args.sequences) if sum(r["sequence"] == i for r in lines) == args.length}
    lines = [r for r in lines if r["sequence"] in done]
    todo = [i for i in range(args.sequences) if i not in done]
    print(f"n={n} {grade} jf {jf:g} tip {tip:g} library {root} tracker {args.tracker}: {args.sequences} sequences of "
          f"{args.length} transitions, {args.rigs} rigs each, {len(done)} in {args.out}, {len(todo)} to run, seed "
          f"{args.seed}", flush=True)
    spec = dict(n=n, grade=grade, joint_friction=jf, last_tip_mass=tip, library_root=root, tracker=args.tracker,
                seed=args.seed, rigs=args.rigs, dwell=args.dwell, line=settings)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.perf_counter()
    with contextlib.ExitStack() as stack:
        jobs = [(0, spec, i, walks[i], {pair: routes[pair] for pair in zip(walks[i], walks[i][1:])}) for i in todo]
        if args.workers > 1 and len(jobs) > 1:
            stack.enter_context(_worker_env())
            outputs = stack.enter_context(_Workers(min(args.workers, len(jobs)), _task)).run(jobs)
        else:
            outputs = map(_task, jobs)
        for _, out, ok in outputs:
            if not ok:
                seq = out["sequence"] if isinstance(out, dict) else "?"
                msg = out["error"] if isinstance(out, dict) else out.message
                print(f"[{time.perf_counter() - t0:.0f} s] sequence {seq}: ERROR {msg}", flush=True)
                continue
            with open(args.out, "a", encoding="utf-8", newline="\n") as fh:
                for rec in out["records"]:
                    fh.write(json.dumps(rec) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            lines += out["records"]
            tried = sum(r["attempts"] for r in out["records"])
            won = sum(r["successes"] for r in out["records"])
            print(f"[{time.perf_counter() - t0:.0f} s] sequence {out['sequence']}: {out['completed']} of {args.rigs} rigs "
                  f"finished all {args.length}; {won} of {tried} attempted transitions succeeded ({out['seconds']:.0f} s)",
                  flush=True)

    per = {}
    for r in lines:
        a = per.setdefault(r["transition"], [0, 0])
        a[0] += r["attempts"]
        a[1] += r["successes"]
    rates = {t: s / a for t, (a, s) in per.items() if a}
    tried, won = sum(a for a, _ in per.values()), sum(s for _, s in per.values())
    finished = sum(r["successes"] for r in lines if r["step"] == args.length - 1)
    chains = len({r["sequence"] for r in lines}) * args.rigs
    print(f"done, {time.perf_counter() - t0:.0f} s; {won} of {tried} attempted transitions succeeded "
          f"({won / max(tried, 1):.4f}); {finished} of {chains} chains finished all {args.length}; of {len(rates)} "
          f"transitions attempted, {sum(v >= 0.95 for v in rates.values())} at 0.95 or above, lowest "
          f"{min(rates.values(), default=math.nan):.3f}", flush=True)
    for t in sorted(rates):
        print(f"  {t}: {per[t][1]}/{per[t][0]} = {rates[t]:.3f}", flush=True)


if __name__ == "__main__":
    main()
