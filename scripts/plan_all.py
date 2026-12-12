"""Plan every transition for the chosen link counts and grades; resumable.

    python scripts/plan_all.py --joint-friction 1                       # everything: n = 1, 2, 3 on lab, mid, hobby
    python scripts/plan_all.py --joint-friction 1 --n 3 --grades lab --workers 12
    python scripts/plan_all.py --joint-friction 1 --n 2 --only 00_11 01_10 --redo
    python scripts/plan_all.py --joint-friction 0.02         # the low-joint-friction variant
    python scripts/plan_all.py --joint-friction 0.3 --last-tip-mass 0.3     # design B
    python scripts/plan_all.py --joint-friction 0.2 --link-mass 10 --cart-mass 5   # the base rig of stage 6

Writes data/references/n{n}_{grade}.npz, feasibility.md and feasibility.json; run files go to
out/plan_runs, so an interrupted run continues where it stopped.  With --joint-friction other than
1, both directories carry the variant's suffix (data/references_jf0.02, out/plan_runs_jf0.02); with
--last-tip-mass (kg at the far end of the last link) other than 0, a "_tip" part follows
(data/references_jf0.3_tip0.3), and with --link-mass (the weight of every link as a multiple of the
default) other than 1, a "_lm" part, and with --cart-mass other than 1 a "_cm" part (data/references_jf0.2_lm10_cm5, the base rig of stage 6), and with --cart-drive
(the cart's friction and force limit taken at another cart than --cart-mass) a "_cd" part.
--joint-friction is required: there is no default rig.
--redo deletes the run files of the chosen groups (with --only, of those transitions) first.
"""

import os

# Before anything imports JAX: this process and the workers it spawns stay off the GPU.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OMP_NUM_THREADS"] = "1"
_XLA_CAP = "--xla_cpu_multi_thread_eigen=false"   # one XLA compute thread per process (batch.XLA_CAP)
if _XLA_CAP not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + _XLA_CAP).strip()

import argparse  # noqa: E402
import glob  # noqa: E402

from npend.params import variant_root  # noqa: E402
from npend.planner.batch import (GRADE_ORDER, default_run_dir, group_dir, group_summary,  # noqa: E402
                                 plan_all, stored_libraries)
from npend.planner.library import stop_point  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    ap.add_argument("--grades", nargs="+", default=list(GRADE_ORDER), choices=GRADE_ORDER)
    ap.add_argument("--workers", type=int, default=None, help="default: CPU count - 4")
    ap.add_argument("--only", nargs="+", default=None, help="transition ids, e.g. 00_11")
    ap.add_argument("--redo", action="store_true", help="delete the groups' run files first")
    ap.add_argument("--joint-friction", type=float, required=True,
                    help="joint Coulomb friction as a multiple of MU_JOINT (1e-3 N m); required, there is no default rig: 0.02 is the low-friction variant, 1 the starting value at which two and three links fail")
    ap.add_argument("--last-tip-mass", type=float, default=0.0,
                    help="point mass at the far end of the last link, kg (default 0)")
    ap.add_argument("--cart-mass", type=float, default=1.0,
                    help="cart mass, and its friction, as a multiple of the grade's own")
    ap.add_argument("--cart-drive", type=float, default=None,
                    help="cart friction and force limit taken at a cart this multiple of the grade's, the cart's mass at --cart-mass (default: --cart-mass)")
    ap.add_argument("--link-mass", type=float, default=1.0,
                    help="weight of every link as a multiple of the default (default 1)")
    args = ap.parse_args()
    jf, tip, lm, cm, cd = args.joint_friction, args.last_tip_mass, args.link_mass, args.cart_mass, args.cart_drive
    if not jf >= 0:
        ap.error(f"--joint-friction must be >= 0, got {jf:g}")
    if not tip >= 0:
        ap.error(f"--last-tip-mass must be >= 0, got {tip:g}")
    if not lm > 0:
        ap.error(f"--link-mass must be > 0, got {lm:g}")
    if not cm > 0:
        ap.error(f"--cart-mass must be > 0, got {cm:g}")
    if cd is not None and not cd > 0:
        ap.error(f"--cart-drive must be > 0, got {cd:g}")
    run_dir, root = default_run_dir(jf, tip, lm, cm, cd), variant_root(jf, tip, lm, cm, cd)

    if args.redo:
        for n in args.n:
            for grade in args.grades:
                folder = group_dir(run_dir, n, grade)
                names = ["*"] if args.only is None else args.only
                for name in names:
                    for path in glob.glob(os.path.join(folder, name + ".pkl")):
                        os.remove(path)

    plan_all(args.n, args.grades, workers=args.workers, run_dir=run_dir, root=root, only=args.only,
             on_group=lambda lib, s: print(group_summary(lib, s), flush=True), joint_friction=jf,
             last_tip_mass=tip, link_mass=lm, cart_mass=cm, cart_drive=cd)
    print(stop_point(stored_libraries(root, jf, tip, lm, cm, cd))[1])     # every group planned so far, not only this call's


if __name__ == "__main__":
    main()
