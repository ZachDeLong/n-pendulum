"""Train a TQC tracking policy (off-policy) for one transition and count the plant time it learns from.

usage (from the repository root):
  ./dev python scripts/train_tqc.py --n 3 --grade lab --joint-friction 0.02 \
      --library-root data/references_jf0.02_selected_adaptive --start 000 --target 111 \
      --hours 30 --out out/tqc/n3_000_111

The same task, observations, scoring and outputs as `scripts/train_ppo.py` (which see), with
`npend.rl.tqc` in place of PPO: transitions are kept in a replay buffer and reused.  A log line is
written every --log-hours of plant time and the policy is scored every --eval-hours; the settings
file records `algo: tqc`, which `score_policy.py` and `demo_policy.py` read.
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
from npend.rl import tqc
from npend.rl.evaluate import make_trials
from npend.rl.residual_env import make_residual_env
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
    ap.add_argument("--base", default="reference", choices=["reference", "adaptive"],
                    help="what the action is added to: the reference force, or the command of the damping-estimating "
                         "tracker (npend.rl.residual_env; episodes then start at rest only)")
    ap.add_argument("--privileged", action="store_true",
                    help="with --base adaptive: the policy also sees the episode's drawn hardware (a diagnostic)")
    ap.add_argument("--act-scale", type=float, default=None,
                    help="the action's range as a share of f_max (default 1 on the reference, 0.3 on the tracker)")
    ap.add_argument("--hours", type=float, default=math.inf, help="stop after this much plant time")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--updates", type=int, default=16, help="gradient steps per step of all environments")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--buffer", type=int, default=tqc.Config().buffer)
    ap.add_argument("--lr", type=float, default=tqc.Config().lr)
    ap.add_argument("--gamma", type=float, default=tqc.Config().gamma)
    ap.add_argument("--init-log-std", type=float, default=tqc.Config().init_log_std)
    ap.add_argument("--chunk", type=int, default=64, help="iterations per compiled call")
    ap.add_argument("--log-hours", type=float, default=0.5)
    ap.add_argument("--eval-hours", type=float, default=2.0)
    ap.add_argument("--eval-trials", type=int, default=200)
    ap.add_argument("--eval-seed", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="directory for log.jsonl and the policies")
    args = ap.parse_args()
    if math.isinf(args.hours):
        ap.error("give --hours")
    if (args.route is None) == (args.start is None or args.target is None):
        ap.error("give --start and --target, or --route")
    route = [args.start, args.target] if args.route is None else args.route
    if len(route) < 2:
        ap.error("--route needs at least two configurations")

    n, grade, jf, tip = args.n, args.grade, args.joint_friction, args.last_tip_mass
    root = variant_root(jf, tip) if args.library_root is None else args.library_root
    lib = load(n, grade, root, model=from_nominal(n, grade, joint_friction=jf, last_tip_mass=tip))
    ref = join([lib.reference(a, b) for a, b in zip(route, route[1:])])
    if args.act_scale is None:
        args.act_scale = 1.0 if args.base == "reference" else 0.3
    if args.privileged and args.base != "adaptive":
        ap.error("--privileged needs --base adaptive")
    extra = dict(privileged=True) if args.privileged else {}
    make = make_env if args.base == "reference" else make_residual_env
    env = make(n, grade, ref, joint_friction=jf, last_tip_mass=tip, decim=args.decim, act_scale=args.act_scale, **extra)
    cfg = tqc.Config(n_envs=args.envs, updates=args.updates, batch=args.batch, buffer=args.buffer, lr=args.lr,
                     gamma=args.gamma, init_log_std=args.init_log_std)
    init, iterate = tqc.make_trainer(env, cfg, chunk=args.chunk)
    trials = make_trials(env, args.decim, ref, grade, act=tqc.act_mean)
    os.makedirs(args.out, exist_ok=True)
    log = os.path.join(args.out, "log.jsonl")
    settings = dict(vars(args), algo="tqc", start=list(route[0]), target=list(route[-1]), route=[list(c) for c in route],
                    library_root=root,
                    hours=None if math.isinf(args.hours) else args.hours, config=cfg._asdict(),
                    reference_s=len(ref.f) * ref.control_dt, step_s=env.step_s)
    with open(os.path.join(args.out, "settings.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(settings, fh, indent=1)
    per_call = args.chunk * cfg.n_envs * env.step_s / 3600
    print(f"n={n} {grade} jf {jf:g} tip {tip:g} {'>'.join(''.join(map(str, c)) for c in route)} "
          f"T {settings['reference_s']:g} s, device {jax.devices()[0]}, TQC on the {args.base}, {cfg.n_envs} envs, {cfg.updates} updates of "
          f"batch {cfg.batch} per step, {per_call:.4f} plant hours per call", flush=True)

    state = init(jax.random.key(args.seed))
    t0 = time.perf_counter()
    calls, hours, next_log, next_eval = 0, 0.0, 0.0, args.eval_hours
    while hours < args.hours:
        state, m = iterate(state)
        calls += 1
        hours = float(state.steps) * env.step_s / 3600
        last = hours >= args.hours
        scored = hours >= next_eval or last
        if not (scored or hours >= next_log):
            continue
        next_log = hours + args.log_hours
        line = dict(call=calls, policy_steps=int(state.steps), plant_hours=hours, seconds=time.perf_counter() - t0,
                    **{k: float(v) for k, v in m.items()})
        text = (f"[{line['seconds']:.0f} s] {hours:.2f} h  reward {line['reward']:.3f}  "
                f"episode {line['episode_steps'] * env.step_s:.2f} s  failed {line['terminated']:.2f}  "
                f"alpha {line['alpha']:.4f}  entropy {line['entropy']:.2f}  q {line['q']:.2f}")
        if scored:
            next_eval = hours + args.eval_hours
            policy = (state.params.actor, cfg.init_log_std)
            s = summarize(trials(policy, state.norm, args.eval_trials, args.eval_seed))
            line["eval"] = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in s.items()}
            tqc.save_policy(os.path.join(args.out, f"policy_{calls}.npz"), state.params, state.norm, cfg)
            text += (f"  | trials: rate {s['rate']:.3f}  fail ref/settle/hold {s['fail_ref']}/{s['fail_settle']}/"
                     f"{s['fail_hold']}  band {s['failed_band']}  (policy_{calls})")
        print(text, flush=True)
        with open(log, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(line) + "\n")
    print(f"done, {time.perf_counter() - t0:.0f} s, {calls} calls, {hours:.1f} plant hours", flush=True)


if __name__ == "__main__":
    main()
