"""Render one full-realism tracker trial to MP4.

    python scripts/demo_tracker.py --n 3 --grade lab --start 000 --target 111 [--seed 0] [--out out/tracker]
    python scripts/demo_tracker.py --n 3 --grade lab --start 010 --target 101 --library-root data/references_jf0.02_trackable

Runs the trial `run_trials(..., trials=1, seed=seed, realism="full")` would run (the same
parameter draw and plant key), stores its trajectory, prints whether it succeeded, the cart's
peak excursion in the hold window and its position and speed at the end (which the success rule
does not judge), and renders it with the reference, extended by the hold at its end, as the
ghost.  The stored rollout equals run_trials' reduced one up to rounding, and rounding
differences can grow in a hunting hold (to 2 mm of cart position by the end of one checked
one-link trial), so its figures can differ slightly from run_trials'.  The file is named like
n3_lab_000_111_seed0.mp4 (with _jf<value>, e.g. n3_lab_000_111_jf1_seed0.mp4, when
--joint-friction is not the default LOW_JOINT_FRICTION, then _tip<value> when --last-tip-mass is
not 0: design B gives n3_lab_000_111_jf0.3_tip0.3_seed0.mp4), then, with --library-root, an
underscore and the library directory's name (..._references_jf0.02_trackable_seed0.mp4).  The
reference comes from the variant with a planned library, the same tip mass and the nearest joint
friction, read from --library-root when given.  Runs on the CPU unless JAX_PLATFORMS is set.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # before anything imports JAX

import argparse  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402

from npend.control.evaluate import (BAND, HOLD_S, SETTLE_S, nearest_planned, trial_params,  # noqa: E402
                                    trial_setup)
from npend.control.tracker import init_state, make_policy  # noqa: E402
from npend.env import reset, rollout  # noqa: E402
from npend.params import LOW_JOINT_FRICTION, uncertainty  # noqa: E402
from npend.render import render_mp4  # noqa: E402


def config(text: str, n: int, what: str) -> tuple[int, ...]:
    if len(text) != n or not set(text) <= {"0", "1"}:
        raise SystemExit(f"--{what} {text!r} must be {n} digits of 0 and 1")
    return tuple(int(c) for c in text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--grade", required=True, choices=["lab", "mid", "hobby"])
    ap.add_argument("--start", required=True, help="e.g. 000")
    ap.add_argument("--target", required=True, help="e.g. 111")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/tracker")
    ap.add_argument("--joint-friction", type=float, default=LOW_JOINT_FRICTION,
                    help=f"joint Coulomb friction as a multiple of the default (default {LOW_JOINT_FRICTION})")
    ap.add_argument("--last-tip-mass", type=float, default=0.0,
                    help="point mass at the far end of the last link, kg (default 0)")
    ap.add_argument("--library-root", default=None,
                    help="read the reference from this directory (e.g. data/references_jf0.02_trackable) "
                         "instead of the planned variant's default; it must be saved for that variant's model")
    args = ap.parse_args()
    n, grade, jf, tip = args.n, args.grade, args.joint_friction, args.last_tip_mass
    start, target = config(args.start, n, "start"), config(args.target, n, "target")
    try:
        ref_jf = nearest_planned(jf, tip)
    except ValueError as e:
        raise SystemExit(str(e)) from None

    cfg, p, hw, ref, d = trial_setup(n, grade, start, target, jf, "full", ref_jf, tip, args.library_root)
    key = jax.random.split(jax.random.key(args.seed), 1)[0]           # trial 0 of run_trials(trials=1, seed)
    p_i, hw_i = trial_params("full", key, p, hw, uncertainty(grade))
    K, dt = d.n_ticks, cfg.control_dt
    S, H = round(SETTLE_S / dt), round(HOLD_S / dt)
    policy = make_policy(n, grade, d, hw=hw, p=p)
    tr, _, _ = rollout(cfg, p_i, hw_i, reset(cfg, key, start), policy, init_state(d), K + S + H)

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
    print(f"n={n} {grade} {args.start}->{args.target} joint_friction={jf:g}{tip_text} "
          f"references={ref_jf:g} seed={args.seed}: "
          f"{'success' if ok else 'FAILURE'}, {what}, peak track use "
          f"{np.abs(x[:, 0]).max() / float(hw_i.track_half):.2f}, cart in hold window peak "
          f"{np.abs(x[K + S + 1:, 0]).max():.3f} m, at end {x[-1, 0]:+.3f} m and {x[-1, n + 1]:+.3f} m/s")

    ghost = np.concatenate([np.asarray(ref.x), np.repeat(np.asarray(ref.x[-1:]), S + H, axis=0)])
    suffix = ("" if jf == LOW_JOINT_FRICTION else f"_jf{jf:g}") + ("" if tip == 0.0 else f"_tip{tip:g}")
    if args.library_root is not None:
        suffix += "_" + os.path.basename(os.path.normpath(args.library_root))
    path = os.path.join(args.out, f"n{n}_{grade}_{args.start}_{args.target}{suffix}_seed{args.seed}.mp4")
    render_mp4(p_i, x, path, dt, hw_i.track_half, ghost=ghost)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
