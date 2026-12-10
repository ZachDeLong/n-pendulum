"""Score every non-hold transition of a reference library at `full` realism; resumable.

    python scripts/score_library.py --n 3 --grade lab --joint-friction 0.02 --trials 1000 --seed 1 --out out/score.jsonl
    python scripts/score_library.py --n 3 --grade lab --joint-friction 0.02 \\
        --library-root data/references_jf0.02_trackable --trials 1000 --seed 1 --out out/score_trackable.jsonl

Runs `run_trials(n, grade, start, target, trials, seed, joint_friction, last_tip_mass,
library_root, tracker)` for each transition of the library whose start and target differ, one transition
per worker process (CPU, one XLA thread each; at most MAX_WORKERS), and appends one JSON line per
transition to --out as it finishes: the transition, its net and duration, the run's settings, the
`summarize` fields (NaN written as null) and the wall time.  Transitions already in --out are
skipped, so an interrupted run continues where it stopped; a file holding lines of a run with
another seed, trial count, library, variant or tracker is refused (a line without a tracker is a
"classical" one).  --library-root defaults to the
variant's own library (`params.variant_root`); a library elsewhere must have been saved for the
variant's model.
"""

import os

# Before anything imports JAX: this process and the workers it spawns stay off the GPU.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "1"
_XLA_CAP = "--xla_cpu_multi_thread_eigen=false"   # one XLA compute thread per process (batch.XLA_CAP)
if _XLA_CAP not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + _XLA_CAP).strip()

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

from npend.control.evaluate import TRACKERS, controller_settings, run_trials, summarize  # noqa: E402
from npend.params import variant_root  # noqa: E402
from npend.planner.batch import _worker_env, _Workers  # noqa: E402
from npend.planner.library import USABLE, load, transition_id  # noqa: E402
from npend.planner.model import from_nominal  # noqa: E402

MAX_WORKERS = 6


def _clean(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in d.items()}


def _task(job):
    """One transition in a worker: (0, JSON-ready dict, ok)."""
    _, spec, start, target, _ = job
    t0 = time.perf_counter()
    line = dict(transition=transition_id(start, target), start=list(start), target=list(target), **spec["line"])
    try:
        s = summarize(run_trials(spec["n"], spec["grade"], start, target, trials=spec["trials"], seed=spec["seed"],
                                 joint_friction=spec["joint_friction"], last_tip_mass=spec["last_tip_mass"],
                                 library_root=spec["library_root"], tracker=spec["tracker"]))
    except Exception as exc:
        return 0, dict(line, error=f"{type(exc).__name__}: {exc}", seconds=time.perf_counter() - t0), False
    return 0, dict(line, **_clean(s), seconds=time.perf_counter() - t0), True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--grade", required=True, choices=["lab", "mid", "hobby"])
    ap.add_argument("--joint-friction", type=float, required=True,
                    help="joint Coulomb friction as a multiple of MU_JOINT (1e-3 N m); required, there is no default rig: 0.02 is the low-friction variant, 1 the starting value at which two and three links fail")
    ap.add_argument("--last-tip-mass", type=float, default=0.0)
    ap.add_argument("--library-root", default=None, help="default: the variant's own library")
    ap.add_argument("--tracker", default="classical", choices=TRACKERS)
    ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"at most {MAX_WORKERS} (default)")
    ap.add_argument("--only", nargs="+", default=None, help="transition ids, e.g. 010_101")
    ap.add_argument("--out", required=True, help="JSON lines file, appended to")
    args = ap.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        ap.error(f"--workers must be 1 to {MAX_WORKERS}")
    n, grade, jf, tip = args.n, args.grade, args.joint_friction, args.last_tip_mass
    root = variant_root(jf, tip) if args.library_root is None else args.library_root
    lib = load(n, grade, root, model=from_nominal(n, grade, joint_friction=jf, last_tip_mass=tip))
    moves = {k: r for k, r in sorted(lib.results.items()) if k[0] != k[1] and r.status in USABLE}
    if args.only is not None:
        moves = {k: r for k, r in moves.items() if transition_id(*k) in set(args.only)}

    settings = dict(seed=args.seed, trials=args.trials, library_root=root, joint_friction=jf, last_tip_mass=tip,
                    realism="full", tracker=args.tracker, controller=controller_settings(args.tracker))
    done = set()
    if os.path.exists(args.out):         # one file holds one run: lines of another run are never taken as this one's
        with open(args.out, encoding="utf-8") as fh:
            for text in fh:
                if text.strip():
                    rec = json.loads(text)
                    rec.setdefault("tracker", "classical")
                    other = {k: rec.get(k) for k in settings if rec.get(k) != settings[k]}
                    if other:
                        ap.error(f"{args.out} holds a run with other settings ({other}); give this run its own --out")
                    if "error" not in rec:
                        done.add(rec["transition"])
    todo = [k for k in moves if transition_id(*k) not in done]
    print(f"n={n} {grade} jf {jf:g} tip {tip:g} library {root} tracker {args.tracker}: {len(moves)} transitions, {len(done)} in "
          f"{args.out}, {len(todo)} to score, {args.trials} trials, seed {args.seed}", flush=True)
    spec = dict(n=n, grade=grade, joint_friction=jf, last_tip_mass=tip, library_root=args.library_root,
                trials=args.trials, seed=args.seed, tracker=args.tracker)

    def job(k):
        r = moves[k]
        line = dict(net=list(r.net), T=r.T, **settings)
        return 0, dict(spec, line=line), k[0], k[1], None

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.perf_counter()
    with contextlib.ExitStack() as stack:
        jobs = [job(k) for k in todo]
        if args.workers > 1 and len(jobs) > 1:
            stack.enter_context(_worker_env())
            outputs = stack.enter_context(_Workers(min(args.workers, len(jobs)), _task)).run(jobs)
        else:
            outputs = map(_task, jobs)
        for _, out, ok in outputs:
            if not ok:
                tid = out["transition"] if isinstance(out, dict) else transition_id(out.start, out.target)
                msg = out["error"] if isinstance(out, dict) else out.message
                print(f"[{time.perf_counter() - t0:.0f} s] {tid}: ERROR {msg}", flush=True)
                continue
            with open(args.out, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(out) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            print(f"[{time.perf_counter() - t0:.0f} s] {out['transition']} net {tuple(out['net'])} T {out['T']:g}: "
                  f"rate {out['rate']:.3f}  fail ref/settle/hold {out['fail_ref']}/{out['fail_settle']}/"
                  f"{out['fail_hold']}  band {out['failed_band']}  ({out['seconds']:.0f} s)", flush=True)
    print(f"done, {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
