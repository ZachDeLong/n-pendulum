"""Score a policy `scripts/train_ppo.py` saved, with the trackers' trials on any seed.

usage (from the repository root):
  ./dev python scripts/score_policy.py --run out/ppo/n3_000_111 --iteration 1500 --trials 1000 --seed 11

Reads <run>/settings.json for the transition, hardware variant and network, loads
<run>/policy_<iteration>.npz and prints the trial summary (`npend.rl.evaluate`: start at rest, the
reference, 2 s to settle, 10 s hold, 5 degree band, `full` realism unless --realism says otherwise).
With --out the summary is appended to that file as one JSON line.
"""

import argparse
import json
import math
import os

import npend  # noqa: F401  (enables float64)
from npend.control.evaluate import REALISM, summarize
from npend.planner.library import load
from npend.planner.model import from_nominal
from npend.planner.route import join
from npend.rl import ppo, tqc
from npend.rl.evaluate import make_trials
from npend.rl.residual_env import make_residual_env
from npend.rl.track_env import make_env


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a directory scripts/train_ppo.py wrote")
    ap.add_argument("--iteration", type=int, required=True)
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--seed", type=int, nargs="+", required=True)
    ap.add_argument("--realism", default="full", choices=REALISM)
    ap.add_argument("--out", default=None, help="JSON lines file, appended to")
    args = ap.parse_args()
    with open(os.path.join(args.run, "settings.json"), encoding="utf-8") as fh:
        st = json.load(fh)
    n, grade, jf, tip = st["n"], st["grade"], st["joint_friction"], st["last_tip_mass"]
    lib = load(n, grade, st["library_root"], model=from_nominal(n, grade, joint_friction=jf, last_tip_mass=tip))
    route = [tuple(c) for c in st.get("route", [st["start"], st["target"]])]
    ref = join([lib.reference(a, b) for a, b in zip(route, route[1:])])
    make = make_residual_env if st.get("base") == "adaptive" else make_env
    extra = dict(privileged=True) if st.get("privileged") else {}
    env = make(n, grade, ref, joint_friction=jf, last_tip_mass=tip, decim=st["decim"], act_scale=st["act_scale"], **extra)
    algo = tqc if st.get("algo") == "tqc" else ppo
    cfg = algo.Config(**{**st["config"], "hidden": tuple(st["config"]["hidden"])})
    params, norm = algo.load_policy(os.path.join(args.run, f"policy_{args.iteration}.npz"), env.obs_dim, cfg)
    trials = make_trials(env, st["decim"], ref, grade, args.realism, act=algo.act_mean)
    for seed in args.seed:
        s = summarize(trials(params, norm, args.trials, seed))
        print(f"{args.run} iteration {args.iteration} {args.realism} seed {seed}: rate {s['rate']:.3f} of {s['n']}  "
              f"fail ref/settle/hold {s['fail_ref']}/{s['fail_settle']}/{s['fail_hold']}  band {s['failed_band']}  "
              f"hold error median {s['hold_err_median_deg']:.2f} deg  cart in hold max {s['hold_cart_max_m']:.2f} m  "
              f"track use max {s['max_track_use']:.2f}", flush=True)
        if args.out:
            line = dict(run=args.run, iteration=args.iteration, realism=args.realism, seed=seed,
                        **{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in s.items()})
            with open(args.out, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
