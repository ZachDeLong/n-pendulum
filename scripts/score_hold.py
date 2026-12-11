"""Score holding each equilibrium: trials that start at rest in a configuration and must stay there.

usage (from the repository root):
  ./dev python scripts/score_hold.py --n 4 --grade lab --joint-friction 0.02 --trials 200 --seed 1 \
      --out out/hold_n4_lab.jsonl

For each configuration (all 2^n, or those given with --configs) the reference is 0.1 s at rest in
it with zero force; the tracker of --tracker is designed for it and the trial is the usual one:
2 s to settle, then every link within 5 degrees for 10 s and no plant failure.  One run on the
nominal plant and --trials runs at `full` realism per configuration.  One JSON line per
configuration is appended to --out; configurations already there are skipped.  --hold-angle
replaces `npend.control.lqg.Q_ANGLE_HOLD` for this run (a probe's knob; the run's settings record it).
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
import math  # noqa: E402
import time  # noqa: E402

from npend.control.evaluate import TRACKERS, controller_settings  # noqa: E402
from npend.planner.batch import _worker_env, _Workers  # noqa: E402

MAX_WORKERS = 6
REST_S = 0.1


def _name(config) -> str:
    return "".join(str(v) for v in config)


def _task(job):
    """One configuration in a worker: (0, JSON-ready dict, ok)."""
    import numpy as np

    from npend.control.evaluate import _conditions, run_reference_trials, summarize
    from npend.dynamics import equilibrium
    from npend.planner.library import Reference

    from npend.control import lqg

    _, spec, config = job
    if spec["hold_angle"] is not None:
        lqg.Q_ANGLE_HOLD = spec["hold_angle"]
    n, grade, jf, tip = spec["n"], spec["grade"], spec["joint_friction"], spec["last_tip_mass"]
    t0 = time.perf_counter()
    line = dict(config=_name(config), **spec["line"])
    try:
        cfg, _, _ = _conditions(n, grade, jf, "full", tip)
        K = round(REST_S / cfg.control_dt)
        x = np.tile(np.concatenate([np.asarray(equilibrium(config)), np.zeros(n + 1)]), (K + 1, 1))
        ref = Reference(tuple(config), tuple(config), (0,) * n, x, np.zeros(K), cfg.control_dt)
        common = dict(joint_friction=jf, last_tip_mass=tip, tracker=spec["tracker"])
        nominal = summarize(run_reference_trials(n, grade, ref, trials=1, seed=spec["seed"], realism="nominal", **common))
        full = summarize(run_reference_trials(n, grade, ref, trials=spec["trials"], seed=spec["seed"], **common))
    except Exception as exc:
        return 0, dict(line, error=f"{type(exc).__name__}: {exc}", seconds=time.perf_counter() - t0), False

    def clean(d):
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in d.items()}

    return 0, dict(line, nominal_ok=bool(nominal["rate"] == 1.0), nominal_hold_deg=clean(nominal)["worst_hold_deg"],
                   **clean(full), seconds=time.perf_counter() - t0), True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--grade", required=True, choices=["lab", "mid", "hobby"])
    ap.add_argument("--joint-friction", type=float, required=True,
                    help="joint Coulomb friction as a multiple of MU_JOINT (1e-3 N m); required, there is no default rig: 0.02 is the low-friction variant, 1 the starting value at which two and three links fail")
    ap.add_argument("--last-tip-mass", type=float, default=0.0)
    ap.add_argument("--tracker", default="classical", choices=TRACKERS)
    ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--configs", nargs="+", default=None, help="e.g. 1111 0101 (default: all)")
    ap.add_argument("--hold-angle", type=float, default=None, help="rad: Q_ANGLE_HOLD for this run")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"at most {MAX_WORKERS} (default)")
    ap.add_argument("--out", required=True, help="JSON lines file, appended to")
    args = ap.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        ap.error(f"--workers must be 1 to {MAX_WORKERS}")
    n = args.n
    if args.hold_angle is not None:
        from npend.control import lqg
        lqg.Q_ANGLE_HOLD = args.hold_angle
    names = [format(i, f"0{n}b") for i in range(2 ** n)] if args.configs is None else args.configs
    if any(len(c) != n or set(c) - {"0", "1"} for c in names):
        ap.error(f"--configs must be {n} digits of 0 and 1 each")
    settings = dict(n=n, grade=args.grade, joint_friction=args.joint_friction, last_tip_mass=args.last_tip_mass,
                    tracker=args.tracker, trials=args.trials, seed=args.seed,
                    controller=controller_settings(args.tracker))
    done = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as fh:
            for rec in map(json.loads, filter(str.strip, fh)):
                other = {k: rec.get(k) for k in settings if rec.get(k) != settings[k]}
                if other:
                    ap.error(f"{args.out} holds a run with other settings ({other}); give this run its own --out")
                if "error" not in rec:
                    done[rec["config"]] = rec
    todo = [c for c in names if c not in done]
    print(f"n={n} {args.grade} jf {args.joint_friction:g} tip {args.last_tip_mass:g} tracker {args.tracker}: "
          f"{len(names)} configurations, {len(done)} in {args.out}, {len(todo)} to run, {args.trials} trials, seed "
          f"{args.seed}", flush=True)
    spec = dict(settings, line=settings, hold_angle=args.hold_angle)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.perf_counter()
    with contextlib.ExitStack() as stack:
        jobs = [(0, spec, tuple(int(c) for c in name)) for name in todo]
        if args.workers > 1 and len(jobs) > 1:
            stack.enter_context(_worker_env())
            outputs = stack.enter_context(_Workers(min(args.workers, len(jobs)), _task)).run(jobs)
        else:
            outputs = map(_task, jobs)
        for _, out, ok in outputs:
            if not ok:
                msg = out["error"] if isinstance(out, dict) else out.message
                print(f"[{time.perf_counter() - t0:.0f} s] {out.get('config', '?') if isinstance(out, dict) else '?'}: "
                      f"ERROR {msg}", flush=True)
                continue
            with open(args.out, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(out) + "\n")
            done[out["config"]] = out
            print(f"[{time.perf_counter() - t0:.0f} s] {out['config']}: nominal {'holds' if out['nominal_ok'] else 'FAILS'} "
                  f"({out['nominal_hold_deg']} deg)  full {out['rate']:.3f}  plant failures {out['failed_track']}  band "
                  f"{out['failed_band']}  hold error median {out['hold_err_median_deg']} deg  cart max "
                  f"{out['hold_cart_max_m']} m  ({out['seconds']:.0f} s)", flush=True)
    rates = [done[c]["rate"] for c in names if c in done]
    print(f"done, {time.perf_counter() - t0:.0f} s; {len(rates)} configurations, "
          f"{sum(done[c]['nominal_ok'] for c in names if c in done)} hold on the nominal plant, "
          f"{sum(r >= 0.95 for r in rates)} at 0.95 or above at full, lowest {min(rates, default=math.nan):.3f}", flush=True)


if __name__ == "__main__":
    main()
