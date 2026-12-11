"""Score every transition of a trial-selected library when it may go through waypoints; resumable.

usage (from the repository root):
  ./dev python scripts/score_routes.py --n 3 --grade lab --joint-friction 0.02 \
      --library-root data/references_jf0.02_selected_adaptive --tracker adaptive \
      --trials 1000 --seed 1 --out out/score_routes_s1.jsonl

The library's `selected_candidates.json` (written by `scripts/select_by_trials.py`) gives the
selection-seed success rate of each direct transition.  For every transition
`npend.planner.route.best_routes` picks the chain of direct transitions with the highest product
of those rates (the direct one unless a chain is better by more than --min-gain), `join` makes
one reference of its legs with --dwell seconds at rest at each waypoint, and that reference is
tracked and held in `--trials` runs at `full` realism like any other (`run_reference_trials`).
One JSON line per transition is appended to --out as it finishes: the route, its number of legs
and duration, the product of the legs' selection-seed rates, the run's settings and the summary.
Transitions already in --out are skipped; a file holding lines of a run with other settings, or of
another library under the same root (the settings carry the library file's hash and the
selection's seed and trial count), is refused.  --seed must differ from the selection's seed:
rates on the trials the motions were chosen on read high.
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
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

from npend.control.evaluate import TRACKERS, controller_settings, run_reference_trials, summarize  # noqa: E402
from npend.params import variant_root  # noqa: E402
from npend.planner.batch import _worker_env, _Workers  # noqa: E402
from npend.planner.library import load, transition_id  # noqa: E402
from npend.planner.model import from_nominal  # noqa: E402
from npend.planner.route import DWELL_S, MAX_LEGS, MIN_GAIN, best_routes, join  # noqa: E402

MAX_WORKERS = 6
CANDIDATES_JSON = "selected_candidates.json"


def _clean(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in d.items()}


def _name(config) -> str:
    return "".join(str(v) for v in config)


def direct_rates(root: str, n: int, grade: str, tracker: str) -> dict:
    """{(start, target): selection-seed rate of the chosen motion} from the library's candidates table;
    SystemExit when the table is missing or was made with another tracker or other controller constants."""
    path = os.path.join(root, CANDIDATES_JSON)
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: the library must come from scripts/select_by_trials.py")
    with open(path, encoding="utf-8") as fh:
        group = json.load(fh).get(f"n{n}_{grade}")
    if group is None:
        raise SystemExit(f"{path} has no n{n}_{grade}")
    want = dict(tracker=tracker, controller=controller_settings(tracker))
    other = {k: group.get(k) for k, v in want.items() if group.get(k, "classical" if k == "tracker" else None) != v}
    if other:
        raise SystemExit(f"{path} was selected with other settings ({other}); select again with this tracker")
    rate = {}
    for tid, t in group["transitions"].items():
        start, target = (tuple(int(c) for c in part) for part in tid.split("_"))
        rate[(start, target)] = float(t["candidates"][t["chosen"]]["rate"])
    return rate


def library_identity(root: str, n: int, grade: str, seed: int) -> dict:
    """What identifies the selected library a run scores: the hash of its file and the selection's
    seed and trial count.  SystemExit when `seed` is the selection's seed."""
    with open(os.path.join(root, CANDIDATES_JSON), encoding="utf-8") as fh:
        group = json.load(fh)[f"n{n}_{grade}"]
    if seed == group["seed"]:
        raise SystemExit(f"--seed {seed} is the seed the motions were selected on; score on another one")
    with open(os.path.join(root, f"n{n}_{grade}.npz"), "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()[:16]
    return dict(library_sha256=digest, selection_seed=group["seed"], selection_trials=group["trials"])


def _task(job):
    """One transition in a worker: (0, JSON-ready dict, ok)."""
    _, spec, start, target, path = job
    t0 = time.perf_counter()
    n, grade, jf, tip = spec["n"], spec["grade"], spec["joint_friction"], spec["last_tip_mass"]
    line = dict(transition=transition_id(start, target), start=list(start), target=list(target), **spec["line"])
    try:
        lib = load(n, grade, spec["library_root"], model=from_nominal(n, grade, joint_friction=jf, last_tip_mass=tip))
        ref = join([lib.reference(a, b) for a, b in zip(path, path[1:])], spec["dwell"])
        s = summarize(run_reference_trials(n, grade, ref, trials=spec["trials"], seed=spec["seed"], joint_friction=jf,
                                           last_tip_mass=tip, tracker=spec["tracker"]))
        line = dict(line, net=list(ref.net), T=len(ref.f) * ref.control_dt)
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
    ap.add_argument("--library-root", required=True, help="a library written by scripts/select_by_trials.py")
    ap.add_argument("--tracker", default="classical", choices=TRACKERS)
    ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-legs", type=int, default=MAX_LEGS)
    ap.add_argument("--min-gain", type=float, default=MIN_GAIN)
    ap.add_argument("--dwell", type=float, default=DWELL_S, help="s at rest at each waypoint")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"at most {MAX_WORKERS} (default)")
    ap.add_argument("--only", nargs="+", default=None, help="transition ids, e.g. 010_101")
    ap.add_argument("--routed-only", action="store_true", help="score only the transitions that go through a waypoint")
    ap.add_argument("--out", required=True, help="JSON lines file, appended to")
    args = ap.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        ap.error(f"--workers must be 1 to {MAX_WORKERS}")
    n, grade, jf, tip, root = args.n, args.grade, args.joint_friction, args.last_tip_mass, args.library_root
    if os.path.normpath(root) == os.path.normpath(variant_root(jf, tip)):
        ap.error("--library-root must be a trial-selected library, not the variant's stored one")
    rate = direct_rates(root, n, grade, args.tracker)
    routes = best_routes(rate, args.max_legs, args.min_gain)
    moves = dict(sorted(routes.items()))
    if args.only is not None:
        unknown = set(args.only) - {transition_id(*k) for k in moves}
        if unknown:
            ap.error(f"no route for: {' '.join(sorted(unknown))}")
        moves = {k: p for k, p in moves.items() if transition_id(*k) in set(args.only)}
    if args.routed_only:
        moves = {k: p for k, p in moves.items() if len(p) > 2}

    settings = dict(seed=args.seed, trials=args.trials, library_root=root, joint_friction=jf, last_tip_mass=tip,
                    realism="full", tracker=args.tracker, controller=controller_settings(args.tracker),
                    max_legs=args.max_legs, min_gain=args.min_gain, dwell=args.dwell,
                    **library_identity(root, n, grade, args.seed))
    done = set()
    if os.path.exists(args.out):         # one file holds one run: lines of another run are never taken as this one's
        with open(args.out, encoding="utf-8") as fh:
            for text in fh:
                if text.strip():
                    rec = json.loads(text)
                    other = {k: rec.get(k) for k in settings if rec.get(k) != settings[k]}
                    if other:
                        ap.error(f"{args.out} holds a run with other settings ({other}); give this run its own --out")
                    if "error" not in rec and rec.get("route") == [_name(c) for c in moves.get(
                            (tuple(rec["start"]), tuple(rec["target"])), ())]:
                        done.add(rec["transition"])
    todo = sorted((k for k in moves if transition_id(*k) not in done), key=lambda k: -len(moves[k]))
    routed = sum(len(p) > 2 for p in routes.values())
    print(f"n={n} {grade} jf {jf:g} tip {tip:g} library {root} tracker {args.tracker}: {len(routes)} transitions, "
          f"{routed} through a waypoint, {len(done)} in {args.out}, {len(todo)} to score, {args.trials} trials, "
          f"seed {args.seed}", flush=True)
    spec = dict(n=n, grade=grade, joint_friction=jf, last_tip_mass=tip, library_root=root, trials=args.trials,
                seed=args.seed, tracker=args.tracker, dwell=args.dwell)

    def job(k):
        path = moves[k]
        expected = math.prod(rate[pair] for pair in zip(path, path[1:]))
        line = dict(route=[_name(c) for c in path], legs=len(path) - 1, direct_rate=rate.get(k),
                    legs_rate_product=expected, **settings)
        return 0, dict(spec, line=line), k[0], k[1], path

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
            direct = "none" if out["direct_rate"] is None else f"{out['direct_rate']:.3f}"
            print(f"[{time.perf_counter() - t0:.0f} s] {'>'.join(out['route'])} T {out['T']:g}: rate {out['rate']:.3f} "
                  f"(direct at selection {direct}, legs' product {out['legs_rate_product']:.3f})  fail ref/settle/hold "
                  f"{out['fail_ref']}/{out['fail_settle']}/{out['fail_hold']}  band {out['failed_band']}  "
                  f"({out['seconds']:.0f} s)", flush=True)
    rates = {}
    if os.path.exists(args.out):                 # the latest line of each transition counts
        with open(args.out, encoding="utf-8") as fh:
            rates = {rec["transition"]: rec["rate"] for rec in map(json.loads, filter(str.strip, fh)) if "error" not in rec}
    rates = list(rates.values())
    print(f"done, {time.perf_counter() - t0:.0f} s; in {args.out}: {len(rates)} transitions, "
          f"{sum(r >= 0.95 for r in rates)} at 0.95 or above, lowest {min(rates, default=math.nan):.3f}", flush=True)


if __name__ == "__main__":
    main()
