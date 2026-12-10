"""Success of the classical tracker on one transition at each realism level.

    python scripts/tracker_ladder.py --joint-friction 0.02 --n 3 --grade lab --start 000 --target 111 [--trials 200] [--seed 0]
    python scripts/tracker_ladder.py --n 3 --grade lab --start 000 --target 111 --joint-friction 0.1
    python scripts/tracker_ladder.py --joint-friction 0.02 --n 3 --grade lab --start 000 --target 111 --seed 1 --levels full
    python scripts/tracker_ladder.py --n 3 --grade lab --start 000 --target 111 --joint-friction 0.3 --last-tip-mass 0.3
    python scripts/tracker_ladder.py --joint-friction 0.02 --n 3 --grade lab --start 010 --target 101 --library-root data/references_jf0.02_trackable

Prints one `summarize` line per level: ideal, nominal, the five single-effect levels (nominal
plus one part of full: pushes, spread, friction, offsets, jitter) and full.  A level whose trials
are all the same run (ideal, nominal, and nominal+jitter on a grade without jitter) is run once
and marked "deterministic, 1 run".  Each line ends with what the success rule does not judge,
over the successful trials: the link hunt (median and 90th percentile of the hold error), the
cart's peak excursion in the hold window and its position and speed at the end of the trial
(median and maximum).  --joint-friction and --last-tip-mass
pick the hardware variant (--joint-friction is required; no tip mass by default); the reference comes from
the variant with a planned library, the same tip mass and the nearest joint friction, named in
the first line, read from --library-root when given (for instance the trackable library
data/references_jf0.02_trackable of scripts/plan_trackable.py).  Runs on the CPU unless
JAX_PLATFORMS is set.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # before anything imports JAX

import argparse  # noqa: E402
import time  # noqa: E402

from npend.control.evaluate import EFFECTS, deterministic, nearest_planned, run_trials, summarize  # noqa: E402

LEVELS = ("ideal", "nominal") + tuple(f"nominal+{e}" for e in EFFECTS) + ("full",)


def config(text: str, n: int, what: str) -> tuple[int, ...]:
    if len(text) != n or not set(text) <= {"0", "1"}:
        raise SystemExit(f"--{what} {text!r} must be {n} digits of 0 and 1")
    return tuple(int(c) for c in text)


def fmt(s: dict) -> str:
    return (f"rate {s['rate']:.3f} of {s['n']}  median_settle {s['median_settle_s']:.2f} s  "
            f"failed_track {s['failed_track']} (ref {s['fail_ref']}, settle {s['fail_settle']}, "
            f"hold {s['fail_hold']})  failed_band {s['failed_band']}  "
            f"worst_hold {s['worst_hold_deg']:.2f} deg  max_track_use {s['max_track_use']:.2f}  |  successes: "
            f"hold_err median {s['hold_err_median_deg']:.2f} p90 {s['hold_err_p90_deg']:.2f} deg  "
            f"cart in hold median {s['hold_cart_median_m']:.3f} max {s['hold_cart_max_m']:.3f} m  "
            f"cart at end median {s['end_cart_median_m']:.3f} max {s['end_cart_max_m']:.3f} m, "
            f"speed median {s['end_speed_median_mps']:.3f} max {s['end_speed_max_mps']:.3f} m/s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--grade", required=True, choices=["lab", "mid", "hobby"])
    ap.add_argument("--start", required=True, help="e.g. 000")
    ap.add_argument("--target", required=True, help="e.g. 111")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--levels", nargs="+", choices=LEVELS, default=list(LEVELS), metavar="LEVEL",
                    help="levels to run, from: " + ", ".join(LEVELS) + " (default: all)")
    ap.add_argument("--joint-friction", type=float, required=True,
                    help="joint Coulomb friction as a multiple of MU_JOINT (1e-3 N m); required, there is no default rig: 0.02 is the low-friction variant, 1 the starting value at which two and three links fail")
    ap.add_argument("--last-tip-mass", type=float, default=0.0,
                    help="point mass at the far end of the last link, kg (default 0)")
    ap.add_argument("--library-root", default=None,
                    help="read the references from this directory (e.g. data/references_jf0.02_trackable) "
                         "instead of the planned variant's default; it must be saved for that variant's model")
    args = ap.parse_args()
    start, target = config(args.start, args.n, "start"), config(args.target, args.n, "target")
    jf, tip = args.joint_friction, args.last_tip_mass
    try:
        ref_jf = nearest_planned(jf, tip)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    tip_text = f" last_tip_mass={tip:g}" if tip != 0.0 else ""
    root_text = f" library_root={args.library_root}" if args.library_root is not None else ""
    print(f"n={args.n} {args.grade} {args.start}->{args.target} joint_friction={jf:g}{tip_text} "
          f"references={ref_jf:g}{root_text} trials={args.trials} seed={args.seed}")
    for level in args.levels:
        t0 = time.perf_counter()
        once = deterministic(args.grade, level)
        s = summarize(run_trials(args.n, args.grade, start, target, trials=1 if once else args.trials,
                                 seed=args.seed, joint_friction=jf, realism=level, ref_joint_friction=ref_jf,
                                 last_tip_mass=tip, library_root=args.library_root))
        note = "  (deterministic, 1 run)" if once else ""
        print(f"{level:17s} {fmt(s)}{note}  ({time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
