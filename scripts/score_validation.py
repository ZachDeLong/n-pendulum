"""Score identify-then-plan on the validation plant: MuJoCo dynamics plus effects the fit has no terms for.

usage (from the repository root):
  ./dev python scripts/score_validation.py run --level parity
  ./dev python scripts/score_validation.py run --level all --transitions 000_111 000_011
  ./dev python scripts/score_validation.py report [--out docs/reports/validation/results.md]

A level is a set of effects (`npend.validation.plant.LEVELS`).  `run` takes the rigs of the stage 6 base point
(three links on `mid`, `params.BASE_RIG`, seed 21, 60 rigs: the same parameter draws) and does with each what
`scripts/stage6.py` does, except that the rig is the validation plant from start to finish: the 2 s calibration
is run on it, the constants are fitted to that record with `npend.control.identify` unchanged, each motion is
planned again for the fit, and the tracker (integral hold, encoder offsets read at rest removed) follows it on
the validation plant.  The controller sees encoder readings only.  Pushes and timing jitter are drawn from this
plant's own random numbers, so a trial is not the same run as the stage 6 trial of that rig even on `parity`.

One JSON line per rig and transition is appended to out/validation/<level>/<start>_<target>.jsonl; what is
already there is skipped, so an interrupted run is continued by the same command.  --rigs-first N runs only the
first N rigs.  --set NAME=VALUE changes a field of the level's effects (with its own --point).  --fit NAME=VALUE sets an option of the fit (`identify.make_identify`: lowpass_hz).  --oracle skips the calibration and gives the planner and tracker the rig's true rigid-body constants.  `report` writes one table of every level found.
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
import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

from npend.planner.batch import _worker_env, _Workers  # noqa: E402

TRANSITIONS = ("000_111", "101_111", "111_000", "000_011")
SEED, RIGS, GRADE, IDENTIFY, N = 21, 60, "mid", 2.0, 3
ROOT = "out/validation"
FIT_OPTIONS = dict(lowpass_hz=float)   # the options of identify.make_identify


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    ph, d = k / n, 1 + z * z / n
    mid, half = (ph + z * z / (2 * n)) / d, z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def _task(job):
    """One rig in a worker: calibrate, fit, then every transition asked for.  (0, records or error, ok)."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from npend.control import identify as ident
    from npend.control.evaluate import _conditions, trial_params
    from npend.control.tracker import design
    from npend.params import BASE_RIG, uncertainty, variant_root
    from npend.planner.library import load
    from npend.planner.model import from_nominal
    from npend.planner.rig import replan
    from npend.validation.plant import LEVELS, Plant, effects_dict
    from npend.validation.run import calibration_run, follow

    _, spec, (i, tids) = job
    t0 = time.perf_counter()
    try:
        import dataclasses
        eff = dataclasses.replace(LEVELS[spec["level"]], **spec.get("overrides", {}))
        jf, lm, cm = BASE_RIG["joint_friction"], BASE_RIG["link_mass"], BASE_RIG["cart_mass"]
        cfg, p, hw = _conditions(N, GRADE, jf, "full", 0.0, lm, cm)
        frac = uncertainty(GRADE)
        model = from_nominal(N, GRADE, joint_friction=jf, link_mass=lm, cart_mass=cm)
        lib = load(N, GRADE, variant_root(jf, 0.0, lm, cm), model=model)
        keys = jax.random.split(jax.random.key(spec["seed"]), spec["rigs"])
        p_i, hw_i = trial_params("full", keys[i], p, hw, frac)
        line = dict(rig=i, level=spec["level"], effects=effects_dict(eff), seed=spec["seed"], rigs=spec["rigs"],
                    identify=spec["identify"], nominal_plan=spec["nominal"], oracle=bool(spec.get("oracle")), overrides=spec.get("overrides", {}), fit=spec.get("fit", {}))

        def plant(stream):
            return Plant(cfg, p, p_i, hw_i, eff, np.random.default_rng([spec["seed"], i, 0]),
                         np.random.default_rng([spec["seed"], i, 1 + stream]))

        records = []
        if spec["nominal"]:
            p_d, offsets, extra = p, None, {}
        elif spec.get("oracle"):
            p_d, offsets, extra = p_i, np.asarray(hw_i.enc_offset), {}
        else:
            rec = calibration_run(plant(0), cfg, p, hw_i, spec["identify"])
            if rec.failed:
                return 0, dict(records=[dict(transition=t, success=False, failed=True, success_cart=False,
                                             replan_status="calibration left the track", **line) for t in tids],
                               seconds=time.perf_counter() - t0), True
            fit = ident.make_identify(cfg, p, hw, frac, spec["identify"], **spec.get("fit", {}))(rec)
            p_d, offsets = fit.p, fit.offsets
            truth = np.concatenate([np.log(np.asarray(getattr(p_i, f) / getattr(p, f))).ravel() for f in ident.FIELDS])
            extra = dict(fit_cost0=fit.cost0, fit_cost=fit.cost, fit_dropped=fit.dropped,
                         offsets=[float(v) for v in fit.offsets], theta=[float(v) for v in fit.theta],
                         theta_error=[float(v) for v in fit.theta - truth])
        for tid in tids:
            a, b = (tuple(int(c) for c in s) for s in tid.split("_"))
            if spec["nominal"]:
                ref, note = lib.reference(a, b), None
            else:
                ref, note = replan(model, lib, p_d, [a, b])
            if ref is None:
                records.append(dict(transition=tid, success=False, failed=True, success_cart=False,
                                    replan_status=note, **extra, **line))
                continue
            d = design(N, GRADE, ref, hw=hw, p=p_d, integral=True, offsets=offsets)
            out = follow(plant(1 + TRANSITIONS.index(tid) if tid in TRANSITIONS else 100 + int(tid.replace("_", ""), 2)),
                         cfg, N, GRADE, d, hw, p_d, a)
            records.append(dict(transition=tid, **out, replan_status=note, **extra, **line))
            jax.clear_caches()
    except Exception as exc:
        import traceback
        return 0, dict(error=f"rig {job[2][0]}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                       seconds=time.perf_counter() - t0), False
    return 0, dict(records=records, seconds=time.perf_counter() - t0), True


def _read(folder: str) -> dict:
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        with open(path, encoding="utf-8") as fh:
            out[os.path.basename(path)[:-6]] = [json.loads(line) for line in fh if line.strip()]
    return out


def run(args):
    from npend.validation.plant import LEVELS, Effects
    if args.level not in LEVELS:
        raise SystemExit(f"unknown level {args.level!r}; known: {sorted(LEVELS)}")
    folder = os.path.join(ROOT, args.point or args.level)
    os.makedirs(folder, exist_ok=True)
    done = {t: {r["rig"] for r in rs} for t, rs in _read(folder).items()}
    count = args.rigs if args.rigs_first is None else min(args.rigs_first, args.rigs)
    jobs = []
    for i in range(count):
        tids = [t for t in args.transitions if i not in done.get(t, ())]
        if tids:
            jobs.append((0, None, (i, tids)))
    overrides = {}
    for item in args.set:
        name, _, value = item.partition("=")
        if name not in Effects.__dataclass_fields__ or not value:
            raise SystemExit(f"--set takes NAME=VALUE with NAME a field of Effects, got {item!r}")
        overrides[name] = type(getattr(Effects(), name))(float(value))
    fit = {}
    for item in args.fit:
        name, _, value = item.partition("=")
        if name not in FIT_OPTIONS or not value:
            raise SystemExit(f"--fit takes NAME=VALUE with NAME one of {sorted(FIT_OPTIONS)}, got {item!r}")
        fit[name] = FIT_OPTIONS[name](float(value))
    if (overrides or fit) and not args.point:
        raise SystemExit("a run with --set or --fit needs its own --point")
    spec = dict(level=args.level, seed=args.seed, rigs=args.rigs, identify=args.identify, nominal=args.nominal,
                oracle=args.oracle, overrides=overrides, fit=fit)
    jobs = [(0, spec, j[2]) for j in jobs]
    print(f"{args.level}: {len(jobs)} rigs to run into {folder}", flush=True)
    t0 = time.perf_counter()
    counts = {t: [0, 0] for t in args.transitions}
    with contextlib.ExitStack() as stack:
        if args.workers > 1 and len(jobs) > 1:
            stack.enter_context(_worker_env())
            outputs = stack.enter_context(_Workers(min(args.workers, len(jobs)), _task)).run(jobs)
        else:
            outputs = map(_task, jobs)
        for _, out, ok in outputs:
            if not ok:
                print(f"[{time.perf_counter() - t0:.0f} s] ERROR {out['error'] if isinstance(out, dict) else out.message}",
                      flush=True)
                continue
            for rec in out["records"]:
                with open(os.path.join(folder, rec["transition"] + ".jsonl"), "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(rec) + "\n")
                counts[rec["transition"]][0] += rec["success"]
                counts[rec["transition"]][1] += 1
            print(f"[{time.perf_counter() - t0:.0f} s] rig {out['records'][0]['rig']} ({out['seconds']:.0f} s): "
                  + ", ".join(f"{t} {k}/{m}" for t, (k, m) in counts.items()), flush=True)


def report(args):
    lines = ["# Validation plant results", "",
             "Written by `scripts/score_validation.py report` from the trial records under `out/validation`. Each cell "
             "is successes of trials under the links-only rule, then with the cart judged as well (in brackets). "
             "\"Pooled\" is over the transitions that do not end at 011, links-only rule, with its 95% Wilson interval.", ""]
    points = sorted(d for d in glob.glob(os.path.join(ROOT, "*")) if os.path.isdir(d))
    tids = sorted({t for d in points for t in _read(d)}, key=lambda t: (t.endswith("_011"), t))
    head = ["level"] + [t.replace("_", " to ") for t in tids] + ["pooled"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    kinds = []
    for folder in points:
        recs = _read(folder)
        if not recs:
            continue
        row, k, n = [os.path.basename(folder)], 0, 0
        for t in tids:
            rs = recs.get(t)
            if not rs:
                row.append("")
                continue
            ok, okc = sum(r["success"] for r in rs), sum(r.get("success_cart", False) for r in rs)
            row.append(f"{ok} of {len(rs)} ({okc})")
            if not t.endswith("_011"):
                k, n = k + ok, n + len(rs)
        lo, hi = wilson(k, n)
        row.append(f"{k} of {n}, {100 * k / n:.1f}% ({100 * lo:.1f} to {100 * hi:.1f})" if n else "")
        lines.append("| " + " | ".join(row) + " |")
        rs = [r for v in recs.values() for r in v]
        cal = sum(r.get("replan_status") == "calibration left the track" for r in rs)
        unplanned = sum(r.get("replan_status") not in (None, "verified", "calibration left the track") for r in rs)
        plant = sum(r["failed"] for r in rs) - cal - unplanned
        band = sum((not r["failed"]) and (not r["success"]) for r in rs)
        cart = sum(r["success"] and not r["success_cart"] for r in rs)
        errs = sorted(r["hold_err_deg"] for r in rs if r["success"])
        holds = sorted(r["hold_cart_m"] for r in rs if r["success"])
        costs = sorted(r["fit_cost"] for r in rs if "fit_cost" in r)
        med = lambda v, s=1.0, f="{:.2f}": f.format(s * v[len(v) // 2]) if v else ""  # noqa: E731
        kinds.append(f"| {os.path.basename(folder)} | {len(rs)} | {cal} | {unplanned} | {plant} | {band} | {cart} | "
                     f"{med(errs)} | {med(holds, 100, '{:.1f}')} | {med(costs, 1, '{:.3f}')} |")
    lines += ["", "## Failures by kind, and what the successes look like", "",
              "| level | trials | calibration left the track | not replanned | plant failed (track end) | links outside "
              "the band | cart not at rest near the centre only | median hold error, degrees | median cart excursion in "
              "the hold, cm | median leftover mismatch of the fit |", "|" + "---|" * 10] + kinds
    text = "\n".join(lines) + "\n"
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("--level", required=True, help="a key of npend.validation.plant.LEVELS")
    r.add_argument("--point", default=None, help="folder under out/validation (default: the level's name)")
    r.add_argument("--transitions", nargs="+", default=list(TRANSITIONS))
    r.add_argument("--seed", type=int, default=SEED)
    r.add_argument("--rigs", type=int, default=RIGS)
    r.add_argument("--rigs-first", type=int, default=None, help="run only the first N rigs")
    r.add_argument("--identify", type=float, default=IDENTIFY, help="s of calibration run")
    r.add_argument("--nominal", action="store_true",
                   help="no calibration: the library's motion and the tracker for the drawing's constants")
    r.add_argument("--oracle", action="store_true",
                   help="no calibration: the planner and the tracker are given the rig's true rigid-body constants "
                        "and fixed encoder offsets (not something a rig can do; give the run its own --point)")
    r.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE",
                   help="change fields of the level's Effects, e.g. belt_hz=70 (give the run its own --point)")
    r.add_argument("--fit", nargs="+", default=[], metavar="NAME=VALUE",
                   help="options of npend.control.identify.make_identify for this run, e.g. lowpass_hz=25 "
                        "(give the run its own --point)")
    r.add_argument("--workers", type=int, default=4)
    r.set_defaults(fn=run)
    t = sub.add_parser("report")
    t.add_argument("--out", default=None)
    t.set_defaults(fn=report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
