"""A reference library whose motions are chosen for trackability, not for effort; resumable.

    python scripts/plan_trackable.py --n 3 --grades lab --joint-friction 0.02 --workers 6
    python scripts/plan_trackable.py --n 3 --grades lab --joint-friction 0.02 --only 010_101

For every transition of the group (one per worker process, at most MAX_WORKERS), collects the
distinct verified motions of `npend.planner.alternatives.alternatives`, adds the motion the
variant's library stores (alternatives within DUPLICATE_TOL of it are dropped as duplicates of
it), scores every candidate with `npend.control.trackability.trackability` on the variant's
nominal parameters, and keeps the one with the smallest closed_loop_window_growth (ties: the
smaller feedback_demand).  Holds are copied from the variant's library.

Writes `<variant root>_trackable/n{n}_{grade}.npz` (e.g. data/references_jf0.02_trackable),
saved with the variant's own model so `library.load(n, grade, root, model=from_nominal(n, grade,
joint_friction=..., last_tip_mass=...))` reads it, once every transition of the group has a run
file; and, next to it, `trackable_candidates.json`: per transition, every candidate's source,
net, T, guess, effort cost and both indicators, and which was chosen.  Run files go to
`out/plan_runs_trackable<variant suffix>/n{n}_{grade}/` (one per transition, written as it
finishes), so an interrupted run continues where it stopped; every candidate's knots for the
group go to `n{n}_{grade}_candidates.npz` in that run directory.  --root and --run-dir override
both directories (for tests).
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
import dataclasses  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402

from npend.control import lqg  # noqa: E402
from npend.control.trackability import LINK_ERROR, STRIDE_S, WINDOW_S, trackability  # noqa: E402
from npend.params import nominal, variant_root, variant_suffix  # noqa: E402
from npend.planner.alternatives import (ALT_DURATIONS, ALT_GUESSES, DUPLICATE_TOL, alternatives,  # noqa: E402
                                        distance, effort_cost)
from npend.planner.batch import GRADE_ORDER, _read_runs, _worker_env, _Workers, _write, group_dir  # noqa: E402
from npend.planner.library import USABLE, Reference, load, save, transition_id  # noqa: E402
from npend.planner.model import from_nominal  # noqa: E402
from npend.planner.search import fingerprint  # noqa: E402
from npend.planner.verify import resample  # noqa: E402

MAX_WORKERS = 6           # more long three-link solves at once have crashed WSL on this machine
CANDIDATES_JSON = "trackable_candidates.json"
SELECTION = "smallest closed_loop_window_growth, ties broken by smaller feedback_demand"


def trackable_root(joint_friction: float, last_tip_mass: float) -> str:
    return variant_root(joint_friction, last_tip_mass) + "_trackable"


def default_run_dir(joint_friction: float, last_tip_mass: float) -> str:
    return "out/plan_runs_trackable" + variant_suffix(joint_friction, last_tip_mass)


def _lean(r):
    """The result without its verdict's arrays (they are only for videos, and large)."""
    if r.verdict is None:
        return r
    return dataclasses.replace(r, verdict=dataclasses.replace(r.verdict, x_ref=None, f_ref=None, x_open=None))


def _candidates(model, start, target, stored, joint_friction: float, last_tip_mass: float) -> dict:
    """Every candidate of one transition with its indicators (see the module docstring)."""
    t0 = time.perf_counter()
    log: list = []
    alts = alternatives(model, start, target, log=log)
    cfg, p, hw = nominal(model.n, model.grade, joint_friction=joint_friction, last_tip_mass=last_tip_mass)
    cands, near = ([] if stored is None else [("stored", stored)]), []
    for r in alts:
        d = None if stored is None else distance(r.knots, stored.knots)
        if d is not None and d <= DUPLICATE_TOL:
            near.append(dict(net=list(r.net), T=r.T, guess=r.seed, distance=d))
        else:
            cands.append(("alternative", r))
    records = []
    for source, r in cands:
        x, f = resample(r.knots, cfg.control_dt)
        ind = trackability(model.n, model.grade, Reference(start, target, tuple(r.net), x, f, cfg.control_dt),
                           hw=hw, p=p)
        records.append(dict(source=source, net=list(r.net), T=float(r.T), guess=r.seed,
                            cost=effort_cost(r.knots, model.f_max), **ind, result=_lean(r)))
        # every design compiles its own linearization, and JAX keeps each compiled program: without
        # this a worker grew by about 90 MB per candidate (measured), which ran WSL out of memory
        jax.clear_caches()
        gc.collect()
    return dict(start=start, target=target, candidates=records, log=log, distinct=len(alts),
                near_stored=near, seconds=time.perf_counter() - t0)


def _task(job):
    """One transition in a worker: (0, candidates dict, ok); an exception gives (0, error dict, False)."""
    _, model, start, target, payload = job
    t0 = time.perf_counter()
    try:
        out = _candidates(model, start, target, payload["stored"], payload["joint_friction"],
                          payload["last_tip_mass"])
    except Exception as exc:
        return 0, dict(start=start, target=target, error=f"{type(exc).__name__}: {exc}",
                       seconds=time.perf_counter() - t0), False
    return 0, out, True


def choose(records: list[dict]) -> int | None:
    """Index of the chosen candidate: smallest closed_loop_window_growth, then feedback_demand.
    A candidate with an indicator that is not finite is never chosen over one whose are."""
    if not records:
        return None

    def key(i):
        g, fb = records[i]["closed_loop_window_growth"], records[i]["feedback_demand"]
        return (not (math.isfinite(g) and math.isfinite(fb)), g, fb)
    return min(range(len(records)), key=key)


def run_fingerprint(model) -> dict:
    """What a run file was made for: the planner's fingerprint of the model, the alternatives'
    settings, and everything the indicators depend on (their own constants and the tracker's cost
    weights), so a retuned tracker plans the group again instead of reusing stale indicators."""
    fp = dict(fingerprint(model))
    extra = dict(ALT_DURATIONS=ALT_DURATIONS, ALT_GUESSES=ALT_GUESSES, DUPLICATE_TOL=DUPLICATE_TOL,
                 TRACK_WINDOW_S=WINDOW_S, TRACK_STRIDE_S=STRIDE_S, TRACK_LINK_ERROR=LINK_ERROR,
                 **{f"LQG_{k}": getattr(lqg, k) for k in ("Q_CART", "Q_ANGLE", "Q_CART_RATE", "Q_ANGLE_RATE",
                                                          "Q_FORCE", "R_FORCE")})
    clash = set(fp) & set(extra)
    if clash:
        raise RuntimeError(f"run fingerprint keys clash with the planner's: {sorted(clash)}")
    return json.loads(json.dumps(dict(fp, **extra)))


def _summary_line(tid: str, out: dict) -> str:
    recs = out["candidates"]
    i = choose(recs)
    verified = sum(1 for e in out["log"] if e[3] == "verified")
    text = (f"{tid}: {len(out['log'])} attempts, {verified} verified, {out['distinct']} distinct, "
            f"{len(out['near_stored'])} near the stored motion, {len(recs)} candidates, {out['seconds']:.0f} s")
    if i is None:
        return text + "; no candidate"
    c = recs[i]
    text += (f"; chosen {c['source']} net {tuple(c['net'])} T {c['T']:g} {c['guess']}: "
             f"growth {c['closed_loop_window_growth']:.3f} fb {c['feedback_demand']:.3f}")
    s = next((r for r in recs if r["source"] == "stored"), None)
    if s is not None:
        text += f" (stored: growth {s['closed_loop_window_growth']:.3f} fb {s['feedback_demand']:.3f})"
    return text


def _record(out: dict) -> dict:
    """The JSON entry of one transition."""
    recs = out["candidates"]
    i = choose(recs)
    verified = sum(1 for e in out["log"] if e[3] == "verified")
    return dict(
        chosen=i, stored_chosen=i is not None and recs[i]["source"] == "stored",
        attempts=len(out["log"]), verified=verified, distinct=out["distinct"],
        near_stored=out["near_stored"], seconds=out["seconds"],
        candidates=[{k: v for k, v in c.items() if k != "result"} for c in recs])


def _save_knots(path: str, state: dict) -> None:
    arrays, meta = {}, {}
    for key, out in sorted(state.items()):
        tid = transition_id(*key)
        meta[tid] = []
        for i, c in enumerate(out["candidates"]):
            k = c["result"].knots
            for name in ("t", "x", "f", "xd"):
                arrays[f"{tid}/{i}/{name}"] = np.asarray(getattr(k, name), dtype=float)
            meta[tid].append({kk: v for kk, v in c.items() if kk != "result"})
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)


def plan_group(n: int, grade: str, joint_friction: float, last_tip_mass: float, workers: int,
               root: str, run_dir: str, only=None) -> bool:
    """Plan one group (see the module docstring); True when its library was written."""
    model = from_nominal(n, grade, joint_friction=joint_friction, last_tip_mass=last_tip_mass)
    base = load(n, grade, variant_root(joint_friction, last_tip_mass), model=model)
    keys = sorted(base.results)
    moves = [k for k in keys if k[0] != k[1]]
    if only is not None:
        unknown = set(only) - {transition_id(*k) for k in moves}
        if unknown:
            raise SystemExit(f"unknown or hold transition ids for n={n}: {sorted(unknown)}")
    work = moves if only is None else [k for k in moves if transition_id(*k) in set(only)]

    folder = group_dir(run_dir, n, grade)
    os.makedirs(folder, exist_ok=True)

    def path(key) -> str:
        return os.path.join(folder, transition_id(*key) + ".pkl")

    fp = run_fingerprint(model)
    state = {k: out for k, (_, out) in _read_runs({k: path(k) for k in moves}, fp, f"n={n} {grade}").items()}

    def stored_of(key):
        r = base.results[key]
        return r if r.status in USABLE and r.knots is not None else None

    for key in list(state):          # planned against another stored motion: plan again
        s = stored_of(key)
        first = state[key]["candidates"][0] if state[key]["candidates"] else None
        same = (s is None and (first is None or first["source"] != "stored")) or (
            s is not None and first is not None and first["source"] == "stored"
            and np.array_equal(first["result"].knots.x, s.knots.x))
        if not same:
            print(f"warning: {transition_id(*key)}: run file was made with another stored motion; planning it again",
                  flush=True)
            del state[key]

    todo = [k for k in work if k not in state]
    todo.sort(key=lambda k: -sum(a != b for a, b in zip(*k)))      # most links moving (most windings) first
    print(f"n={n} {grade} jf {joint_friction:g} tip {last_tip_mass:g}: {len(moves)} transitions, "
          f"{len(moves) - len([k for k in moves if k not in state])} done, {len(todo)} to plan, "
          f"{min(workers, max(len(todo), 1))} workers", flush=True)
    jobs = [(0, model, k[0], k[1], dict(stored=stored_of(k), joint_friction=joint_friction,
                                         last_tip_mass=last_tip_mass)) for k in todo]
    t0 = time.perf_counter()
    with contextlib.ExitStack() as stack:
        if workers > 1 and len(jobs) > 1:
            stack.enter_context(_worker_env())
            outputs = stack.enter_context(_Workers(min(workers, len(jobs)), _task)).run(jobs)
        else:
            outputs = map(_task, jobs)
        for _, out, ok in outputs:
            if not ok:                # an exception (dict) or a dead worker (a batch "error" Result)
                start, target = (out["start"], out["target"]) if isinstance(out, dict) else (out.start, out.target)
                msg = out["error"] if isinstance(out, dict) else out.message
                print(f"[{time.perf_counter() - t0:.0f} s] {transition_id(start, target)}: ERROR {msg}", flush=True)
                continue
            key = (tuple(out["start"]), tuple(out["target"]))
            _write(path(key), 0, out, fp)
            state[key] = out
            print(f"[{time.perf_counter() - t0:.0f} s] " + _summary_line(transition_id(*key), out), flush=True)

    missing = [transition_id(*k) for k in moves if k not in state]
    if missing:
        print(f"n={n} {grade}: library not written, {len(missing)} transitions have no run file: "
              f"{' '.join(missing)}", flush=True)
        return False

    results = {}
    for key in keys:
        if key in state and (i := choose(state[key]["candidates"])) is not None:
            results[key] = state[key]["candidates"][i]["result"]
        else:
            results[key] = base.results[key]           # holds, and moves without any candidate
    lib_path = save(results.values(), n, grade, model.control_dt, root=root, model=model)
    _save_knots(os.path.join(run_dir, f"n{n}_{grade}_candidates.npz"), state)
    json_path = os.path.join(root, CANDIDATES_JSON)
    table = {}
    if os.path.exists(json_path):
        with open(json_path, encoding="utf-8") as fh:
            table = json.load(fh)
    table[f"n{n}_{grade}"] = dict(
        joint_friction=joint_friction, last_tip_mass=last_tip_mass, selection=SELECTION,
        durations=list(ALT_DURATIONS), guesses=ALT_GUESSES, duplicate_tol=DUPLICATE_TOL,
        window_s=WINDOW_S, stride_s=STRIDE_S,
        transitions={transition_id(*k): _record(state[k]) for k in moves})
    with open(json_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(table, fh, indent=1, default=lambda v: None if isinstance(v, float) and not math.isfinite(v) else v)
        fh.write("\n")
    chosen_stored = sum(1 for k in moves if _record(state[k])["stored_chosen"])
    print(f"n={n} {grade}: wrote {lib_path} and {json_path}; the stored motion was chosen for "
          f"{chosen_stored} of {len(moves)}", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--grades", nargs="+", required=True, choices=GRADE_ORDER)
    ap.add_argument("--joint-friction", type=float, required=True,
                    help="joint Coulomb friction as a multiple of the default")
    ap.add_argument("--last-tip-mass", type=float, default=0.0,
                    help="point mass at the far end of the last link, kg (default 0)")
    ap.add_argument("--only", nargs="+", default=None, help="transition ids, e.g. 010_101")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"at most {MAX_WORKERS} (default)")
    ap.add_argument("--root", default=None, help="library directory (default: the variant's root + _trackable)")
    ap.add_argument("--run-dir", default=None, help="run-file directory (default: out/plan_runs_trackable + suffix)")
    args = ap.parse_args()
    jf, tip = args.joint_friction, args.last_tip_mass
    if not 1 <= args.workers <= MAX_WORKERS:
        ap.error(f"--workers must be 1 to {MAX_WORKERS}")
    root = trackable_root(jf, tip) if args.root is None else args.root
    run_dir = default_run_dir(jf, tip) if args.run_dir is None else args.run_dir
    ok = all([plan_group(args.n, g, jf, tip, args.workers, root, run_dir, args.only)
              for g in (g for g in GRADE_ORDER if g in args.grades)])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
