"""Train a plain PPO tracking policy for one transition and count the plant time it learns from.

usage (from the repository root):
  ./dev python scripts/train_ppo.py --n 3 --grade lab --joint-friction 0.02 \
      --library-root data/references_jf0.02_selected_adaptive --start 000 --target 111 \
      --hours 200 --out out/ppo/n3_000_111

The policy adds a correction to the reference force (`npend.rl.track_env`); training is
`npend.rl.ppo`.  Every --eval-every iterations the policy's mean action is scored with the
trackers' own trials (`npend.rl.evaluate`: start at rest, the reference, 2 s to settle, 10 s hold,
5 degree band, `full` realism), on --eval-seed.  One JSON line per logged iteration goes to
<out>/log.jsonl: the iteration, policy steps and plant hours so far (the sample count), the
training metrics and, at an evaluation, the trial summary; the parameters at each evaluation go to
<out>/policy_<iteration>.npz.  Training stops after --hours of plant time or --iterations.
"""

import argparse
import json
import math
import os
import time

import jax

import npend  # noqa: F401  (enables float64)
from npend.control.evaluate import summarize
from npend.params import variant_root
from npend.planner.library import load
from npend.planner.model import from_nominal
from npend.planner.route import join
from npend.rl import ppo
from npend.rl.evaluate import make_trials
from npend.rl.track_env import make_env


def _config(text: str) -> tuple[int, ...]:
    return tuple(int(c) for c in text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--grade", required=True, choices=["lab", "mid", "hobby"])
    ap.add_argument("--joint-friction", type=float, required=True,
                    help="joint Coulomb friction as a multiple of MU_JOINT (1e-3 N m); required, there is no default rig: 0.02 is the low-friction variant, 1 the starting value at which two and three links fail")
    ap.add_argument("--last-tip-mass", type=float, default=0.0)
    ap.add_argument("--library-root", default=None, help="default: the variant's stored library")
    ap.add_argument("--start", type=_config, default=None)
    ap.add_argument("--target", type=_config, default=None)
    ap.add_argument("--route", type=_config, nargs="+", default=None,
                    help="instead of --start and --target: a chain of configurations, e.g. 101 000 111, whose "
                         "library transitions are joined into one reference (npend.planner.route.join)")
    ap.add_argument("--decim", type=int, default=10, help="control ticks per policy step")
    ap.add_argument("--act-scale", type=float, default=1.0, help="the action's range as a share of f_max")
    ap.add_argument("--hours", type=float, default=math.inf, help="stop after this much plant time")
    ap.add_argument("--iterations", type=int, default=10**9)
    ap.add_argument("--envs", type=int, default=ppo.Config().n_envs)
    ap.add_argument("--steps", type=int, default=ppo.Config().n_steps)
    ap.add_argument("--lr", type=float, default=ppo.Config().lr)
    ap.add_argument("--gamma", type=float, default=ppo.Config().gamma)
    ap.add_argument("--init-std", type=float, default=ppo.Config().init_std)
    ap.add_argument("--ent-coef", type=float, default=ppo.Config().ent_coef)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-trials", type=int, default=200)
    ap.add_argument("--eval-seed", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="directory for log.jsonl and the policies")
    args = ap.parse_args()
    if math.isinf(args.hours) and args.iterations == 10**9:
        ap.error("give --hours or --iterations")
    if (args.route is None) == (args.start is None or args.target is None):
        ap.error("give --start and --target, or --route")
    route = [args.start, args.target] if args.route is None else args.route
    if len(route) < 2:
        ap.error("--route needs at least two configurations")

    n, grade, jf, tip = args.n, args.grade, args.joint_friction, args.last_tip_mass
    root = variant_root(jf, tip) if args.library_root is None else args.library_root
    lib = load(n, grade, root, model=from_nominal(n, grade, joint_friction=jf, last_tip_mass=tip))
    ref = join([lib.reference(a, b) for a, b in zip(route, route[1:])])
    env = make_env(n, grade, ref, joint_friction=jf, last_tip_mass=tip, decim=args.decim, act_scale=args.act_scale)
    cfg = ppo.Config(n_envs=args.envs, n_steps=args.steps, lr=args.lr, gamma=args.gamma, init_std=args.init_std,
                     ent_coef=args.ent_coef)
    init, iterate = ppo.make_trainer(env, cfg)
    trials = make_trials(env, args.decim, ref, grade)
    os.makedirs(args.out, exist_ok=True)
    log = os.path.join(args.out, "log.jsonl")
    settings = dict(vars(args), start=list(route[0]), target=list(route[-1]), route=[list(c) for c in route],
                    library_root=root,
                    hours=None if math.isinf(args.hours) else args.hours, config=cfg._asdict(),
                    reference_s=len(ref.f) * ref.control_dt, step_s=env.step_s)
    with open(os.path.join(args.out, "settings.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(settings, fh, indent=1)
    print(f"n={n} {grade} jf {jf:g} tip {tip:g} {'>'.join(''.join(map(str, c)) for c in route)} "
          f"T {settings['reference_s']:g} s, device {jax.devices()[0]}, {cfg.n_envs} envs x {cfg.n_steps} steps of "
          f"{env.step_s * 1e3:g} ms = {cfg.n_envs * cfg.n_steps * env.step_s / 3600:.3f} plant hours per iteration",
          flush=True)

    state = init(jax.random.key(args.seed))
    t0 = time.perf_counter()
    it = 0
    while it < args.iterations and float(state.steps) * env.step_s / 3600 < args.hours:
        state, m = iterate(state)
        it += 1
        last = it >= args.iterations or float(state.steps) * env.step_s / 3600 >= args.hours
        scored = it % args.eval_every == 0 or last
        if not (scored or it % args.log_every == 0 or it == 1):
            continue
        line = dict(iteration=it, policy_steps=int(state.steps), plant_hours=float(state.steps) * env.step_s / 3600,
                    seconds=time.perf_counter() - t0, **{k: float(v) for k, v in m.items()})
        text = (f"[{line['seconds']:.0f} s] it {it} {line['plant_hours']:.1f} h  reward {line['reward']:.3f}  "
                f"episode {line['episode_steps'] * env.step_s:.2f} s  failed {line['terminated']:.2f}  "
                f"std {line['std']:.3f}  clipped {line['clipped']:.2f}")
        if scored:
            s = summarize(trials(state.params, state.norm, args.eval_trials, args.eval_seed))
            line["eval"] = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in s.items()}
            ppo.save_policy(os.path.join(args.out, f"policy_{it}.npz"), state.params, state.norm)
            text += (f"  | trials: rate {s['rate']:.3f}  fail ref/settle/hold {s['fail_ref']}/{s['fail_settle']}/"
                     f"{s['fail_hold']}  band {s['failed_band']}")
        print(text, flush=True)
        with open(log, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(line) + "\n")
    print(f"done, {time.perf_counter() - t0:.0f} s, {it} iterations, {float(state.steps) * env.step_s / 3600:.1f} "
          f"plant hours", flush=True)


if __name__ == "__main__":
    main()
