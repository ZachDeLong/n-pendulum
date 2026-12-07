"""A reference library whose motions are chosen by measured success in trials; resumable.

    python scripts/select_by_trials.py --n 3 --grade lab --joint-friction 0.02 --trials 200 --seed 3

Takes the candidates `scripts/plan_trackable.py` collected for every transition of the group (its
run files: the variant's stored motion and the distinct verified alternatives), scores each one
with `run_reference_trials` at `full` realism (`--trials` trials, seed `--seed`, tracker
`--tracker`; one transition per worker process, at most MAX_WORKERS), and keeps, per transition, the candidate with the
highest success rate (ties: the smaller closed_loop_window_growth, then feedback_demand).  Holds
are copied from the variant's library.

Writes `<variant root>_selected/n{n}_{grade}.npz` (`_selected_<tracker>` for another tracker than
"classical"; the run file's name ends in the tracker too), saved with the variant's own model, and next
to it `selected_candidates.json`: per transition every candidate's source, net, T, guess, cost,
both indicators and its trial summary, and which was chosen.  One JSON line per transition goes
to `out/select_runs<variant suffix>/n{n}_{grade}_seed{seed}_{trials}.jsonl` as it finishes, so an
interrupted run continues where it stopped.

The rates this script measures are selection scores: the chosen motion's rate is the best of
several noisy estimates and so reads high.  Score the written library on other seeds
(`scripts/score_library.py --library-root <variant root>_selected`) for its success rate.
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
import gc  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import jax  # noqa: E402

from npend.control.evaluate import TRACKERS, controller_settings, run_reference_trials, summarize  # noqa: E402
from npend.params import nominal, variant_root, variant_suffix  # noqa: E402
from npend.planner.batch import _read_runs, _worker_env, _Workers, group_dir  # noqa: E402
from npend.planner.library import Reference, load, save, transition_id  # noqa: E402
from npend.planner.model import from_nominal  # noqa: E402
from npend.planner.verify import resample  # noqa: E402

MAX_WORKERS = 6
CLEAR_EVERY = 4           # candidates between cache clears (each design leaves a compiled program behind)
CANDIDATES_JSON = "selected_candidates.json"
SELECTION = "highest success rate in trials, ties broken by smaller closed_loop_window_growth, then feedback_demand"


def _plan_trackable():
    """scripts/plan_trackable.py as a module (for its run-file fingerprint and directories)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan_trackable.py")
    spec = importlib.util.spec_from_file_location("plan_trackable", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clean(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in d.items()}


def _task(job):
    """One transition in a worker: (0, JSON-ready dict, ok)."""
    _, spec, start, target, cands = job
    t0 = time.perf_counter()
    n, grade = spec["n"], spec["grade"]
    line = dict(transition=transition_id(start, target), start=list(start), target=list(target), **spec["line"])
    try:
        cfg, _, _ = nominal(n, grade, joint_friction=spec["joint_friction"], last_tip_mass=spec["last_tip_mass"])
        out = []
        for i, c in enumerate(cands):
            x, f = resample(c["knots"], cfg.control_dt)
            ref = Reference(tuple(start), tuple(target), tuple(c["meta"]["net"]), x, f, cfg.control_dt)
            s = summarize(run_reference_trials(n, grade, ref, trials=spec["trials"], seed=spec["seed"],
                                               joint_friction=spec["joint_friction"],
                                               last_tip_mass=spec["last_tip_mass"], tracker=spec["tracker"]))
            out.append(dict(c["meta"], **_clean(s)))
            if i % CLEAR_EVERY == CLEAR_EVERY - 1:
                jax.clear_caches()
                gc.collect()
    except Exception as exc:
        return 0, dict(line, error=f"{type(exc).__name__}: {exc}", seconds=time.perf_counter() - t0), False
    return 0, dict(line, candidates=out, seconds=time.perf_counter() - t0), True


def choose(cands: list[dict]) -> int | None:
    """Index of the chosen candidate: highest rate, then smallest closed_loop_window_growth, then
    feedback_demand (an indicator that is not finite loses the tie)."""
    if not cands:
        return None

    def key(i):
        g, fb = cands[i]["closed_loop_window_growth"], cands[i]["feedback_demand"]
        g, fb = (v if v is not None and math.isfinite(v) else math.inf for v in (g, fb))
        return (-cands[i]["rate"], g, fb)
    return min(range(len(cands)), key=key)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--grade", required=True, choices=["lab", "mid", "hobby"])
    ap.add_argument("--joint-friction", type=float, required=True)
    ap.add_argument("--last-tip-mass", type=float, default=0.0)
    ap.add_argument("--tracker", default="classical", choices=TRACKERS)
    ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"at most {MAX_WORKERS} (default)")
    ap.add_argument("--only", nargs="+", default=None, help="transition ids, e.g. 010_101 (no library is written)")
    ap.add_argument("--candidates-dir", default=None, help="plan_trackable's run directory (default: its own default)")
    ap.add_argument("--root", default=None, help="library directory (default: the variant's root + _selected)")
    ap.add_argument("--run-dir", default=None, help="directory of the JSON lines (default: out/select_runs + suffix)")
    args = ap.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        ap.error(f"--workers must be 1 to {MAX_WORKERS}")
    n, grade, jf, tip = args.n, args.grade, args.joint_friction, args.last_tip_mass
    pt = _plan_trackable()
    cand_dir = pt.default_run_dir(jf, tip) if args.candidates_dir is None else args.candidates_dir
    tag = "" if args.tracker == "classical" else "_" + args.tracker
    root = variant_root(jf, tip) + "_selected" + tag if args.root is None else args.root
    run_dir = "out/select_runs" + variant_suffix(jf, tip) if args.run_dir is None else args.run_dir
    out_path = os.path.join(run_dir, f"n{n}_{grade}_seed{args.seed}_{args.trials}{tag}.jsonl")

    model = from_nominal(n, grade, joint_friction=jf, last_tip_mass=tip)
    base = load(n, grade, variant_root(jf, tip), model=model)
    keys = sorted(base.results)
    moves = [k for k in keys if k[0] != k[1]]
    folder = group_dir(cand_dir, n, grade)
    paths = {k: os.path.join(folder, transition_id(*k) + ".pkl") for k in moves}
    state = {k: out for k, (_, out) in _read_runs(paths, pt.run_fingerprint(model), f"n={n} {grade}").items()}
    missing = [transition_id(*k) for k in moves if k not in state]
    if missing:
        raise SystemExit(f"no current candidates for {len(missing)} transitions (run scripts/plan_trackable.py "
                         f"first): {' '.join(missing)}")

    settings = dict(seed=args.seed, trials=args.trials, joint_friction=jf, last_tip_mass=tip, realism="full",
                    tracker=args.tracker, controller=controller_settings(args.tracker))
    done = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            for text in fh:
                if text.strip():
                    rec = json.loads(text)
                    rec.setdefault("tracker", "classical")
                    if "error" not in rec and all(rec.get(k) == v for k, v in settings.items()):
                        done[(tuple(rec["start"]), tuple(rec["target"]))] = rec
    for k in list(done):             # scored for other candidates (the group was planned again): score again
        want = [(c["source"], c["net"], c["T"], c["guess"]) for c in state[k]["candidates"]] if k in state else None
        got = [(c["source"], c["net"], c["T"], c["guess"]) for c in done[k]["candidates"]]
        if want != got:
            del done[k]
    work = moves if args.only is None else [k for k in moves if transition_id(*k) in set(args.only)]
    todo = sorted((k for k in work if k not in done), key=lambda k: -len(state[k]["candidates"]))
    total = sum(len(state[k]["candidates"]) for k in todo)
    print(f"n={n} {grade} jf {jf:g} tip {tip:g}: {len(moves)} transitions, {len(done)} in {out_path}, "
          f"{len(todo)} to score ({total} candidates), {args.trials} trials, seed {args.seed}, tracker {args.tracker}",
          flush=True)

    spec = dict(n=n, grade=grade, joint_friction=jf, last_tip_mass=tip, trials=args.trials, seed=args.seed,
                tracker=args.tracker, line=settings)

    def job(k):
        cands = [dict(knots=c["result"].knots, meta={kk: v for kk, v in c.items() if kk != "result"})
                 for c in state[k]["candidates"]]
        return 0, spec, k[0], k[1], cands

    os.makedirs(run_dir, exist_ok=True)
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
            with open(out_path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(out) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            key = (tuple(out["start"]), tuple(out["target"]))
            done[key] = out
            cs = out["candidates"]
            i = choose(cs)
            stored = next((c["rate"] for c in cs if c["source"] == "stored"), float("nan"))
            by_growth = cs[pt.choose(cs)]["rate"]
            rates = sorted(c["rate"] for c in cs)
            print(f"[{time.perf_counter() - t0:.0f} s] {out['transition']}: {len(cs)} candidates, rates "
                  f"{rates[0]:.3f} to {rates[-1]:.3f} (median {rates[len(rates) // 2]:.3f}); stored {stored:.3f}, "
                  f"smallest growth {by_growth:.3f}, chosen {cs[i]['source']} net {tuple(cs[i]['net'])} "
                  f"T {cs[i]['T']:g} {cs[i]['guess']} ({out['seconds']:.0f} s)", flush=True)

    if args.only is not None:
        return
    unscored = [transition_id(*k) for k in moves if k not in done]
    if unscored:
        print(f"library not written, {len(unscored)} transitions are not scored: {' '.join(unscored)}", flush=True)
        sys.exit(1)
    results, table = {}, {}
    for key in keys:
        if key in done and (i := choose(done[key]["candidates"])) is not None:
            results[key] = state[key]["candidates"][i]["result"]
            table[transition_id(*key)] = dict(chosen=i, stored_chosen=done[key]["candidates"][i]["source"] == "stored",
                                              candidates=done[key]["candidates"])
        else:
            results[key] = base.results[key]           # holds, and moves without any candidate
    lib_path = save(results.values(), n, grade, model.control_dt, root=root, model=model)
    json_path = os.path.join(root, CANDIDATES_JSON)
    full = {}
    if os.path.exists(json_path):
        with open(json_path, encoding="utf-8") as fh:
            full = json.load(fh)
    full[f"n{n}_{grade}"] = dict(settings, selection=SELECTION, transitions=table)
    with open(json_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(full, fh, indent=1)
        fh.write("\n")
    best = [max(c["rate"] for c in t["candidates"]) for t in table.values()]
    print(f"wrote {lib_path} and {json_path}; selection-seed rate of the chosen motion at least 0.95 for "
          f"{sum(b >= 0.95 for b in best)} of {len(best)} transitions (these read high: score the library on "
          f"another seed); the stored motion was chosen for {sum(t['stored_chosen'] for t in table.values())}",
          flush=True)


if __name__ == "__main__":
    main()
