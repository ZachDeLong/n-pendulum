# n-pendulum

Can a cart swing three freely hinged links upright and keep them there? What if the parts are slightly different from the drawing?

![The same simulated rig with and without calibration. The left cart reaches the track limit at 5.7 seconds. The calibrated cart on the right balances the links through a push.](docs/media/calibration.gif)

*Same rig, same starting position, same random pushes. Only the controller on the right measures the rig first. The animation skips the wait for the links to settle.*

## What changed

The cart moves back and forth while the links hang freely. The controller estimates the rig’s physical parameters from that motion, replans the swing and adjusts its feedback gains. Only the cart has a motor.

| Separate test on 60 simulated rigs | Original | Calibrated |
| --- | ---: | ---: |
| Successful swing-ups | 52/60 | 60/60 |
| Direct moves that passed | 19/56 | 55/56 |

Three links give eight ways to balance, each with seven destinations. A move passes if at least 57 of 60 rigs stay on track and keep every link within 5° of its target for ten seconds.

The one remaining move worked **40/60** times directly and **58/60** times with a detour through the all-down position.

**Simulation only.** These results use one seed and lab-grade parts with very low joint friction. The clock starts from rest after calibration. Run straight through instead, the links need about half a minute to settle enough to be caught (101 seconds at most), and the swing-up then worked on [60 of 60 rigs](docs/reports/method-search/probes.md#probe-29-the-45-degree-gate-on-the-other-rig-the-other-grade-and-the-other-seed).

<details>
<summary>Watch all five moves on one calibrated rig</summary>

![The calibrated cart swings three links upright, recovers from a push and completes four more moves.](docs/media/hero.gif)

Read the digits from the cart to the tip. A 0 means the link points down and a 1 means it points up.

</details>

<details>
<summary>Compare the same moves in MuJoCo</summary>

![The project simulator and MuJoCo perform the same sequence side by side.](docs/media/side_by_side.gif)

Each simulator gets its own calibration and motion plan. This run uses MuJoCo without added effects. [See what happens when the drive belt stretches.](https://github.com/ZachDeLong/n-pendulum/blob/d7d5d43/docs/reports/validation/results.md)

</details>

## Reproduce the swing-up test

```bash
bash dev python scripts/replay_swingup.py
```

This reruns trial 6 of the 60-rig experiment, prints both scores and writes the motion traces to `out/swingup.json`. The animations above show a separate five-move sequence.

[Experiment and rerun commands](docs/reports/method-search/swingup.md) · [All 56 results](docs/reports/method-search/probe17.csv) · [Full study and setup](STUDY.md) · [Predictions and outcomes](docs/reports/method-search/probes.md)
