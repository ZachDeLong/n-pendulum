"""Render planned transitions from the reference libraries to MP4.

    python scripts/render_plans.py --joint-friction 1 --n 3 --grade lab            # the default three videos
    python scripts/render_plans.py --joint-friction 1 --n 2 --grade mid --only 00_11 01_10
    python scripts/render_plans.py --joint-friction 1 --n 1 --grade hobby --all
    python scripts/render_plans.py --n 3 --grade lab --joint-friction 0.02
    python scripts/render_plans.py --n 3 --grade lab --joint-friction 0.3 --last-tip-mass 0.3

Without --all or --only it renders, per group, all-down to all-up, all-up to all-down, and the
planned transition with the longest T.  Each video shows the reference (solid) and the full
open-loop replay of its force through the simulator (ghost).  File names look like
n3_lab_000_111.mp4, under --out (default out/plans).  --joint-friction and --last-tip-mass pick
the hardware variant: its libraries (data/references_jf0.02 for 0.02, data/references_jf0.3_tip0.3
for design B) and, by default, out/plans with the same suffix.
"""

import os

# Before anything imports JAX: rendering stays off the GPU.
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402

from npend.params import nominal, variant_root, variant_suffix  # noqa: E402
from npend.planner.library import Library, load, transition_id  # noqa: E402
from npend.planner.model import from_nominal  # noqa: E402
from npend.planner.verify import check  # noqa: E402
from npend.render import render_mp4  # noqa: E402


def render_reference(lib: Library, start, target, path: str, joint_friction: float = 1.0,
                     last_tip_mass: float = 0.0) -> None:
    """Render one stored reference to `path`: the reference, with the open-loop replay as the ghost.

    The replay runs on the hardware variant `lib` was planned for (`joint_friction`, `last_tip_mass`).
    Raises KeyError, naming the status, for a transition that has no stored knots.
    """
    start, target = tuple(int(v) for v in start), tuple(int(v) for v in target)
    result = lib.results.get((start, target))
    tid = transition_id(start, target)
    if result is None:
        raise KeyError(f"no result for {tid} in n={lib.n} {lib.grade}")
    if result.knots is None:
        raise KeyError(f"{tid} has status {result.status}, no stored motion to render")
    variant = dict(joint_friction=joint_friction, last_tip_mass=last_tip_mass)
    verdict = check(from_nominal(lib.n, lib.grade, **variant), result.knots)
    cfg, p, hw = nominal(lib.n, lib.grade, **variant)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    render_mp4(p, verdict.x_ref, path, cfg.control_dt, hw.track_half, ghost=verdict.x_open)


def _parse_id(text: str, n: int):
    try:
        a, b = text.split("_")
        start, target = tuple(int(c) for c in a), tuple(int(c) for c in b)
    except ValueError:
        raise SystemExit(f"bad transition id {text!r}; expected e.g. 00_11") from None
    if len(start) != n or len(target) != n or not set(start + target) <= {0, 1}:
        raise SystemExit(f"transition id {text!r} does not fit n={n}")
    return start, target


def _default_picks(lib: Library):
    """(start, target) pairs to render, and notes about skipped picks."""
    down, up = (0,) * lib.n, (1,) * lib.n
    planned = [(k, r) for k, r in sorted(lib.results.items()) if r.status == "planned"]
    longest = max(planned, key=lambda kr: kr[1].T)[0] if planned else None
    picks, notes = [], []
    for label, key in (("all-down to all-up", (down, up)), ("all-up to all-down", (up, down)),
                       ("longest planned", longest)):
        r = None if key is None else lib.results.get(key)
        if key is None:
            notes.append(f"skipped {label}: no planned transition")
        elif r is None or r.status != "planned":
            notes.append(f"skipped {label} {transition_id(*key)}: status "
                         f"{'missing' if r is None else r.status}")
        elif key in picks:
            notes.append(f"skipped {label} {transition_id(*key)}: already picked")
        else:
            picks.append(key)
    return picks, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--grade", required=True, choices=["lab", "mid", "hobby"])
    ap.add_argument("--only", nargs="+", default=None, help="transition ids, e.g. 00_11")
    ap.add_argument("--all", action="store_true", help="every transition with a stored motion")
    ap.add_argument("--out", default=None, help="default: out/plans plus the variant's suffix")
    ap.add_argument("--joint-friction", type=float, required=True,
                    help="joint Coulomb friction as a multiple of MU_JOINT (1e-3 N m); required, there is no default rig: 0.02 is the low-friction variant, 1 the starting value at which two and three links fail")
    ap.add_argument("--last-tip-mass", type=float, default=0.0,
                    help="point mass at the far end of the last link, kg (default 0)")
    args = ap.parse_args()
    jf, tip = args.joint_friction, args.last_tip_mass
    if not jf >= 0:
        ap.error(f"--joint-friction must be >= 0, got {jf:g}")
    if not tip >= 0:
        ap.error(f"--last-tip-mass must be >= 0, got {tip:g}")
    out = "out/plans" + variant_suffix(jf, tip) if args.out is None else args.out

    lib = load(args.n, args.grade, variant_root(jf, tip),
               model=from_nominal(args.n, args.grade, joint_friction=jf, last_tip_mass=tip))
    notes = []
    if args.only is not None:
        picks = [_parse_id(t, args.n) for t in args.only]
    elif args.all:
        picks = [k for k, r in sorted(lib.results.items()) if r.knots is not None]
    else:
        picks, notes = _default_picks(lib)
    for note in notes:
        print(note)
    for start, target in picks:
        path = os.path.join(out, f"n{lib.n}_{lib.grade}_{transition_id(start, target)}.mp4")
        try:
            render_reference(lib, start, target, path, jf, tip)
        except KeyError as e:
            print(f"skipped {transition_id(start, target)}: {e.args[0]}")
            continue
        r = lib.results[start, target]
        print(f"wrote {path} ({r.T:.1f} s, status {r.status})")


if __name__ == "__main__":
    main()
