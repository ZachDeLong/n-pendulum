"""Render one full-realism tracker trial to MP4.

    python scripts/demo_tracker.py --joint-friction 0.02 --n 3 --grade lab --start 000 --target 111 [--seed 0] [--out out/tracker]
    python scripts/demo_tracker.py --joint-friction 0.02 --n 3 --grade lab --start 010 --target 101 --library-root data/references_jf0.02_trackable
    python scripts/demo_tracker.py --joint-friction 0.02 --n 3 --grade lab --route 101 000 111 --tracker adaptive         --library-root data/references_jf0.02_selected_adaptive

Runs the trial `run_trials(..., trials=1, seed=seed, realism="full")` would run (the same
parameter draw and plant key), stores its trajectory, prints whether it succeeded, the cart's
peak excursion in the hold window and its position and speed at the end (which the success rule
does not judge), and renders it with the reference, extended by the hold at its end, as the
ghost.  The stored rollout equals run_trials' reduced one up to rounding, and rounding
differences can grow in a hunting hold (to 2 mm of cart position by the end of one checked
one-link trial), so its figures can differ slightly from run_trials'.  The file is named like
n3_lab_000_111_seed0.mp4 (with _jf<value>, e.g. n3_lab_000_111_jf1_seed0.mp4, when
--joint-friction is not LOW_JOINT_FRICTION, then _tip<value> when --last-tip-mass is
not 0: design B gives n3_lab_000_111_jf0.3_tip0.3_seed0.mp4), then, with --library-root, an
underscore and the library directory's name (..._references_jf0.02_trackable_seed0.mp4).  The
reference comes from the variant with a planned library, the same tip mass and the nearest joint
friction, read from --library-root when given.  --tracker picks the controller (TRACKERS; "known"
is started at the trial's true joint damping).  --route, in place of --start and --target, joins
the library transitions along a chain of configurations into one reference
(`npend.planner.route.join`); the file is then named after the chain, with the tracker's name when
it is not the classical one.  Runs on the CPU unless JAX_PLATFORMS is set.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # before anything imports JAX

import argparse  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402

from npend.control import adaptive  # noqa: E402
from npend.control.evaluate import (BAND, HOLD_S, SETTLE_S, TRACKERS, _conditions, nearest_planned,  # noqa: E402
                                    tracker_design, trial_params)
from npend.control.tracker import init_state, make_policy  # noqa: E402
from npend.env import reset, rollout  # noqa: E402
from npend.params import LOW_JOINT_FRICTION, uncertainty, variant_root  # noqa: E402
from npend.planner.library import load  # noqa: E402
from npend.planner.model import from_nominal  # noqa: E402
from npend.planner.route import join  # noqa: E402
from npend.render import render_mp4  # noqa: E402


def config(text: str, n: int, what: str) -> tuple[int, ...]:
    if len(text) != n or not set(text) <= {"0", "1"}:
        raise SystemExit(f"--{what} {text!r} must be {n} digits of 0 and 1")
    return tuple(int(c) for c in text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--grade", required=True, choices=["lab", "mid", "hobby"])
    ap.add_argument("--start", default=None, help="e.g. 000")
    ap.add_argument("--target", default=None, help="e.g. 111")
    ap.add_argument("--route", nargs="+", default=None,
                    help="instead of --start and --target: a chain of configurations, e.g. 101 000 111")
    ap.add_argument("--tracker", default="classical", choices=TRACKERS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/tracker")
    ap.add_argument("--joint-friction", type=float, required=True,
                    help="joint Coulomb friction as a multiple of MU_JOINT (1e-3 N m); required, there is no default rig: 0.02 is the low-friction variant, 1 the starting value at which two and three links fail")
    ap.add_argument("--last-tip-mass", type=float, default=0.0,
                    help="point mass at the far end of the last link, kg (default 0)")
    ap.add_argument("--library-root", default=None,
                    help="read the reference from this directory (e.g. data/references_jf0.02_trackable) "
                         "instead of the planned variant's default; it must be saved for that variant's model")
    args = ap.parse_args()
    n, grade, jf, tip = args.n, args.grade, args.joint_friction, args.last_tip_mass
    if (args.route is None) == (args.start is None or args.target is None):
        ap.error("give --start and --target, or --route")
    names = [args.start, args.target] if args.route is None else args.route
    if len(names) < 2:
        ap.error("--route needs at least two configurations")
    chain = [config(text, n, "route" if args.route else "start/target") for text in names]
    start = chain[0]
    try:
        ref_jf = nearest_planned(jf, tip)
    except ValueError as e:
        raise SystemExit(str(e)) from None

    cfg, p, hw = _conditions(n, grade, jf, "full", tip)
    root = variant_root(ref_jf, tip) if args.library_root is None else args.library_root
    lib = load(n, grade, root, model=from_nominal(n, grade, joint_friction=ref_jf, last_tip_mass=tip))
    ref = join([lib.reference(a, b) for a, b in zip(chain, chain[1:])])
    d = tracker_design(args.tracker, n, grade, ref, hw, p)
    key = jax.random.split(jax.random.key(args.seed), 1)[0]           # trial 0 of run_trials(trials=1, seed)
    p_i, hw_i = trial_params("full", key, p, hw, uncertainty(grade))
    K, dt = d.n_ticks, cfg.control_dt
    S, H = round(SETTLE_S / dt), round(HOLD_S / dt)
    if args.tracker == "classical":
        policy, ps0 = make_policy(n, grade, d, hw=hw, p=p), init_state(d)
    else:
        policy = adaptive.make_policy(n, grade, d, hw=hw, p=p)
        ps0 = adaptive.init_state(d, adaptive.theta_of(p, p_i, d.joints) if args.tracker == "known" else None)
    tr, _, _ = rollout(cfg, p_i, hw_i, reset(cfg, key, start), policy, ps0, K + S + H)

    x, failed = np.asarray(tr.x), np.asarray(tr.failed)
    goal = np.asarray(ref.x[-1, 1:n + 1])
    hold = np.abs(x[K + S + 1:, 1:n + 1] - goal).max()                # states after ticks K+S .. end
    ok = not failed.any() and hold <= BAND
    if failed.any():
        t_fail = (int(np.argmax(failed)) + 1) * dt
        phase = "reference" if t_fail <= K * dt + 1e-9 else "settle" if t_fail <= K * dt + SETTLE_S + 1e-9 else "hold"
        what = f"plant failed at {t_fail:.3f} s ({phase}; reference ends at {K * dt:.2f} s)"
    else:
        what = f"worst hold error {np.degrees(hold):.2f} deg"
    tip_text = f" last_tip_mass={tip:g}" if tip != 0.0 else ""
    print(f"n={n} {grade} {'->'.join(names)} {args.tracker} joint_friction={jf:g}{tip_text} "
          f"references={ref_jf:g} seed={args.seed}: "
          f"{'success' if ok else 'FAILURE'}, {what}, peak track use "
          f"{np.abs(x[:, 0]).max() / float(hw_i.track_half):.2f}, cart in hold window peak "
          f"{np.abs(x[K + S + 1:, 0]).max():.3f} m, at end {x[-1, 0]:+.3f} m and {x[-1, n + 1]:+.3f} m/s")

    ghost = np.concatenate([np.asarray(ref.x), np.repeat(np.asarray(ref.x[-1:]), S + H, axis=0)])
    suffix = ("" if jf == LOW_JOINT_FRICTION else f"_jf{jf:g}") + ("" if tip == 0.0 else f"_tip{tip:g}")
    if args.library_root is not None:
        suffix += "_" + os.path.basename(os.path.normpath(args.library_root))
    if args.tracker != "classical":
        suffix += "_" + args.tracker
    path = os.path.join(args.out, f"n{n}_{grade}_{'_'.join(names)}{suffix}_seed{args.seed}.mp4")
    render_mp4(p_i, x, path, dt, hw_i.track_half, ghost=ghost)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
