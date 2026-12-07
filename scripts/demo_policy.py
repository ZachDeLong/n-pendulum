"""Render one full-realism trial of a policy `scripts/train_ppo.py` saved to MP4.

    python scripts/demo_policy.py --run out/ppo/n3_000_111 --iteration 1500 [--seed 0] [--out out/tracker]

Runs trial 0 of the policy's scoring (`npend.rl.evaluate`, the same parameter draw and plant key as
the trackers' trials on that seed), prints whether it succeeded and renders it with the reference,
extended by the hold, as the ghost.  The file is named like ppo_n3_lab_000_111_seed0.mp4.  Runs on
the CPU unless JAX_PLATFORMS is set.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # before anything imports JAX

import argparse  # noqa: E402
import json  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402

from npend.control.evaluate import BAND, HOLD_S, SETTLE_S, trial_params  # noqa: E402
from npend.env import reset, rollout  # noqa: E402
from npend.params import uncertainty  # noqa: E402
from npend.planner.library import load  # noqa: E402
from npend.planner.model import from_nominal  # noqa: E402
from npend.planner.route import join  # noqa: E402
from npend.render import render_mp4  # noqa: E402
from npend.rl import ppo, tqc  # noqa: E402
from npend.rl.evaluate import make_policy  # noqa: E402
from npend.rl.residual_env import make_residual_env  # noqa: E402
from npend.rl.track_env import make_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a directory scripts/train_ppo.py wrote")
    ap.add_argument("--iteration", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/tracker")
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
    cfg_algo = algo.Config(**{**st["config"], "hidden": tuple(st["config"]["hidden"])})
    params, norm = algo.load_policy(os.path.join(args.run, f"policy_{args.iteration}.npz"), env.obs_dim, cfg_algo)

    cfg, p, hw = env.conditions
    key = jax.random.split(jax.random.key(args.seed), 1)[0]           # trial 0 of the scoring with trials=1
    p_i, hw_i = trial_params("full", key, p, hw, uncertainty(grade))
    K, dt = len(ref.f), cfg.control_dt
    S, H = round(SETTLE_S / dt), round(HOLD_S / dt)
    policy, ps0 = make_policy(env, st["decim"], params, norm, algo.act_mean, (p_i, hw_i))
    tr, _, _ = rollout(cfg, p_i, hw_i, reset(cfg, key, route[0]), policy, ps0, K + S + H)

    x, failed = np.asarray(tr.x), np.asarray(tr.failed)
    hold = np.abs(x[K + S + 1:, 1:n + 1] - np.asarray(ref.x[-1, 1:n + 1])).max()
    ok = not failed.any() and hold <= BAND
    what = (f"plant failed at {(int(np.argmax(failed)) + 1) * dt:.3f} s (reference ends at {K * dt:.2f} s)"
            if failed.any() else f"worst hold error {np.degrees(hold):.2f} deg")
    names = ["".join(map(str, c)) for c in route]
    print(f"n={n} {grade} {'->'.join(names)} policy {args.run} iteration {args.iteration} seed={args.seed}: "
          f"{'success' if ok else 'FAILURE'}, {what}, peak track use {np.abs(x[:, 0]).max() / float(hw_i.track_half):.2f}, "
          f"cart in hold window peak {np.abs(x[K + S + 1:, 0]).max():.3f} m, at end {x[-1, 0]:+.3f} m and {x[-1, n + 1]:+.3f} m/s")
    ghost = np.concatenate([np.asarray(ref.x), np.repeat(np.asarray(ref.x[-1:]), S + H, axis=0)])
    path = os.path.join(args.out, f"ppo_n{n}_{grade}_{'_'.join(names)}_seed{args.seed}.mp4")
    render_mp4(p_i, x, path, dt, hw_i.track_half, ghost=ghost)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
