# What two seconds of calibration bought

A cart can move left and right. The three joints above it have no motors. Can the cart swing all three links upright and keep them there when the parts differ slightly from the design?

![The two simulated carts at three instants during the swing-up. The nominal cart reaches the right end of the track while the fitted controller balances the links.](swingup.svg)

The top row uses the drawing's values for both planning and feedback. The bottom row uses two seconds of encoder readings to estimate the rig's parameters, then replans the motion and redesigns the feedback controller. Both start the scored move from rest on the same simulated rig with the same disturbance key. The example is trial 6 (zero-based), chosen as the first track failure rescued by calibration. The last frame is just before the failure at 2.6765 s. The fitted controller's largest error over the subsequent hold was 3.06°.

## How often did that happen?

[Probe 17](probes.md#probe-17-the-2-s-calibration-on-lab) used 60 randomized lab-grade rigs. Each of the three links can point down (0) or up (1), ordered from cart to tip. Each of the eight starting positions has seven destinations.

| Test | Nominal model | Fitted model |
| --- | ---: | ---: |
| Swing-up (000 → 111) | 52/60 | 60/60 |
| All direct attempts | 2,212/3,360 | 3,335/3,360 |
| Direct moves with at least 57 successes in 60 trials | 19/56 | 55/56 |
| Hardest calibrated move (001 → 011) | 2/60 | 40/60 |

Going through 000 raised the last score to **58/60**. That separate two-step route is excluded from every direct count. See the [56-row CSV](probe17.csv). The two model columns are success counts. Read the first two columns as three-character strings to preserve leading zeros. Counts come from the original trial records and the scorer's matching nominal rates, rounded back to integer counts out of 60.

The cart must stay on track. After the motion and two seconds to settle, every link must stay within 5° of its target for ten seconds. The test does not require a centered cart. The 95% cutoff is an observed pass rule on one seed, with the same 60 rigs reused across moves. It gives no guarantee of future performance. This comparison changes planning and feedback together, so it cannot separate their effects.

## Reproduce the comparison

Run from the repository root in Ubuntu under WSL2 with uv and Python 3.13. The replay gave the same verdicts, failure time and hold error with the simulator at [613416e](https://github.com/ZachDeLong/n-pendulum/tree/613416e) and [d7d5d43](https://github.com/ZachDeLong/n-pendulum/tree/d7d5d43).

```bash
bash dev python scripts/replay_swingup.py
```

This refits trial 6 from scratch, prints both verdicts and writes `out/swingup.json`. Each frame contains cart position in metres and three absolute angles in radians from upright, sampled at 60 Hz. The score uses all 2,000 control ticks per second. The nominal trace ends at its last sampled frame before failure.

For the 60 paired swing-ups run the following in Bash. The scorer uses the first 60 keys from a split of 120. Keep that split fixed. It appends to its output and skips existing trials, so use a fresh directory for an independent run.

```bash
set -e
export JAX_PLATFORMS=cpu
mkdir -p out
d=$(mktemp -d out/probe17.XXXXXX)
score() {
  bash dev python scripts/score_calibrated.py --n 3 --grade lab --joint-friction 0.02 \
    --trials 120 --first 60 --seed 1 --identify 2 --workers 1 "$@"
}
score --start 000 --target 111 --out "$d/000_111.jsonl"
```

Expect 1.000 fitted and 0.867 nominal, each over 60 trials. The following optional sweep is much slower. In the same shell, reuse the 60 fits and check that each summary reports all 60 trials. The scorer's nominal comparison for a route uses the direct start and destination.

```bash
states=(000 001 010 011 100 101 110 111)
for a in "${states[@]}"; do
  for b in "${states[@]}"; do
    if [[ $a == "$b" || $a$b == 000111 ]]; then continue; fi
    score --start "$a" --target "$b" --fits-from "$d/000_111.jsonl" --out "$d/${a}_$b.jsonl"
  done
done
score --route 001 000 011 --fits-from "$d/000_111.jsonl" --out "$d/route.jsonl"
```

## Where the simulation stops

Two seconds measures data collection alone. The scored trials reset the links to rest. In a [separate test without that reset](probes.md#probe-21-the-whole-sequence-as-one-unbroken-run) on mid-grade rigs, the median wait before engaging the hold was 104 seconds. Five of 60 rigs hit a track end during the catch. With the hold used from stage 6 on, [none of the same 60 did and all 60 swung up](probes.md#probe-26-is-it-the-rig-or-the-hold-that-catches-the-links). On the lab-grade rigs of this page the median wait was 88 seconds, none hit a track end, and [58 of 60 swung up with no reset](probes.md#probe-27-what-the-unbroken-run-still-rested-on). Switching the hold on sooner, with the links within 45 degrees of hanging and not 30, cut the median wait to 35 seconds, and [all 60 swung up](probes.md#probe-29-the-45-degree-gate-on-the-other-rig-the-other-grade-and-the-other-seed).

The model assumes joint friction at 2% of the initial value. No physical measurements validate that assumption. A useful first hardware test would be to record a single real link swinging freely, fit friction on one release and compare predicted and measured angles on a second release. That would test the assumption before committing to a three-link build.
