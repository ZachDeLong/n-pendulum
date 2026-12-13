# n-pendulum

A simulation study of one question: can a controller move a pendulum of one to three links on a cart between any two of its equilibria (each link up or down), using only the cart's motion, on hardware you could actually build? And what does that hardware need to be?

Everything here is simulation. Nothing has been built or measured on hardware yet; building a rig is the next step. Last updated 2026-12-13.

![One simulated rig calibrates, swings all three links up, takes a push, moves through three more poses and swings down](docs/media/demo.gif)

*Simulation, not hardware, in real time. One rig of the stage 6 base point (rig 0 of seed 21) shakes for 2 seconds, fits its own constants, then does five transitions in a row, each planned again for the fit and tracked from encoder readings. The clip shortens the holds between transitions to 1.5 s, skips the wait for the links to settle after the calibration, and adds one push of 140 N on the cart for 0.1 s. `scripts/demo_clips.py` makes it.*

## What this is, and what it is not

This is not a new control algorithm. Every piece is a standard technique: trajectories are planned by direct collocation (CasADi and IPOPT), followed by a time-varying LQR controller with a Kalman filter (LQG), and the rig's physical constants are found by fitting the simulator to a short recorded run (grey-box system identification). A real triple pendulum on a cart has already been swung between its equilibria by others (Koo et al., Electronics, 2026).

What the project adds is the test bench and the evidence: a simulator with the faults real hardware has (friction, force limits, motor lag, delay, quantized encoders, pushes, parts that differ from the drawing), every one of the 56 three-link transitions planned and scored on thousands of simulated rigs, and sweeps that find where the method stops working. Each experiment's prediction was written and committed before it ran, and the wrong ones are kept.

## The short version

No two real machines are identical. Parts come out a few percent heavier or longer than the drawing, and with three links that is enough to make a planned motion fail.

The method that works here is **identify, then plan**:

1. The rig hangs at rest and shakes its cart for 2 seconds while recording its encoders.
2. The simulator's physical constants are fitted to that record.
3. Each motion is planned again for the fitted rig, and a classical tracker follows it.

![The same simulated rig without calibration, where the cart runs into the end of the track during the swing-up, and after the 2 second calibration, where it completes the chain](docs/media/calibration.gif)

*Simulation. One rig (rig 1 of seed 21 of the stage 6 base point), the same start and the same random pushes on both sides. Left: the controller built for the drawing's constants loses the swing-up and the cart reaches the end of the track. Right: after the 2 second calibration it completes the chain. The rig was picked to show a failure: rig 0, in the clip at the top, completes this chain without calibration too. The counts over 60 rigs are under "Where it stands".*

There is no training. Reinforcement learning (PPO, TQC) was tried as the alternative and matched it on nothing: TQC needs 6 to 12 simulated hours to learn one swing-up on the best hardware grade and learns nothing in 30 hours on the middle grade.

The main open question was whether this survives a plant the fit cannot describe exactly. It has now been tested on a second, independent simulator, and as built it does not: a belt drive that stretches defeats it unless the drive is stiff. See [the validation plant](#the-validation-plant-what-happens-when-the-rig-is-not-the-model).

## Where it stands

| Stage | What | State |
|---|---|---|
| 1 | Simulator (JAX) with friction, force limits, motor lag, delay, quantized encoders, pushes, three hardware grades (`hobby`, `mid`, `lab`) | Done |
| 2 | Trajectory planner (direct collocation, CasADi and IPOPT): a reference motion for every transition | Done |
| 3 | Model-based tracker that follows a reference from encoder readings and holds the target | Done |
| 4 to 5 | Learned controller | Closed 2026-12-09 with identify-then-plan as the result |
| 6 | Sensitivity sweeps and the final report | Done 2026-12-13: [final report](docs/reports/stage-6/report.md) |

**Results on the first rig** (links of 20 to 80 g, joint friction 2e-5 N m, one or two seeds of 60 rigs):

- All 56 three-link transitions pass 95% on `lab` after a 2 second calibration, 55 directly and one as a two-step route.
- On `mid`, the 49 transitions that do not end at 011 (bottom link down, top two up) pass on both seeds. The seven into 011 succeed about 9 times in 10: the hold there sits close to the 5 degree band.
- Without calibration the same controller passes 8 of 56 on `mid`.
- In chains of 20 transitions in a row, 98.4% (`mid`) and 99.8% (`lab`) of transitions succeed.

That rig is a best case. No listed bearing gives 2e-5 N m for a whole joint, and built rigs use links ten times heavier.

**Stage 6** starts again from a rig people could build and asks where the method breaks. The base rig (chosen 2026-12-10): links of 0.8, 0.75 and 0.2 kg, joint friction 2e-4 N m, a 5 kg cart with about 200 N of force, `mid` electronics, 2 second calibration, and a hold that returns the cart to the centre.

Results (60 rigs per transition; one seed unless said). The [final report](docs/reports/stage-6/report.md) has them with their limits and the predictions that were wrong.

- **The 49 transitions that do not end at 011 pass on two seeds without exception:** 5,869 of 5,880 trials on 120 rigs (99.8%, interval 99.7 to 99.9), none under 57 of 60 on either seed.
- **The seven that end at 011 succeed 95.0% of the time as a group, and single transitions fall either side of the bar.** The direct motion from 001 to 011 fails (31 and 36 of 60: the cart reaches the end of the track during the planner's stored motion), so it is done as a route through 000. With that, the seven give 798 of 840 on two seeds (interval 90.7 to 97.4). All seven reached 95% on the first seed and one of seven on the second: the losses are a few rigs that hold 011 just outside the 5 degree band from almost any start, two of them in the first seed's 60 rigs and four or five in the second's.
- **Without the calibration none of eight scored transitions passes** (3 to 54 of 60 with the nominal plan).
- **Transitions chain.** In random walks of 20 transitions, each from where the last ended, 1,107 of 1,115 succeed (99.3%); 52 of 60 rigs finish all 20, and seven of the eight failures are at 011.
- **Better hardware is at least as good:** on `lab`, 420 of 420 on seven transitions and 59 of 60 on 000 to 011.
- **One and two links pass everything on `mid` and `lab`** (835 of 840 and 840 of 840 over all 14 transitions). **On `hobby` the method fails before the motion starts:** one link scores 46 and 43 of 60 and one of twelve two-link transitions passes, because the planner refuses the motion for a fifth of the fitted rigs. Of the 691 `hobby` trials that ran, 690 passed. Which of `hobby`'s figures spoils the fit is not separated.
- **Encoder resolution is the tightest figure.** Counts of 60 for the swing-up, 101 to 111, the swing-down and 000 to 011: 60, 59, 60 and 56 at 15 bits; 60, 48, 60 and 45 at 14 bits; 58, 19, 54 and 13 at 12 bits. The base has 16.
- **Delay and motor lag the controller is told about do not limit it:** 15 ms of delay and 30 ms of lag (the base has 2 ms of each) cost nothing on the swing-up or the swing-down; only the hold at 011 wears down (53 and 49).
- **It does not care how far the parts are from the drawing.** With parts up to 20% off, four times the grade's figure, three transitions score 179 of 180. A fixed encoder offset of 0.5 degrees changes nothing once the calibration reads it at rest.
- **A heavy cart holds 011; a light, low-friction cart does not, and a bigger motor does not help.** A 5 kg cart under the 1.75 kg of links holds 011 in 59 of 60 with 202.5 N and in 56 with 82.5 N. A 1 kg cart with light bearings holds it in 19 of 60 with 82.5 N and in 13 with 202.5 N: the cart runs to the track end. The same 1 kg cart with five times the bearing friction holds it in 58 once its motions are tracked, but a 2 kg cart with that friction holds only 30. So this is not a simple mass ratio, and why the cart runs away is not established (runs 1c and 13).
- **It is sensitive to how hard the rig is pushed.** The simulator's random pushes are an invented figure. The swing-up scores 60, 60, 53 and 32 of 60 at half the base size, the base, one and a half times and twice it; 000 to 011 scores 60, 59, 36 and 18. The failures are the links leaving the 5 degree band during the hold, and a heavier cart does not help.
- **Joint friction has a limit between 3e-4 and 5e-4 N m for these links.** At 3e-4 N m three transitions still score 180 of 180 and 000 to 011 scores 55; at 5e-4 N m the swing-up scores 51 and 000 to 011 scores 38.

The plan, each prediction as written before its run, and every result are in [docs/reports/stage-6/plan.md](docs/reports/stage-6/plan.md). The table of all points is [docs/reports/stage-6/results.md](docs/reports/stage-6/results.md).

## Read the numbers with their limits

- A trial succeeds when the links end within 5 degrees of the target and stay there for 10 s without the cart reaching a track end. Stage 6 also records a stricter rule, with the cart at rest near the centre at the end. Figures from before stage 6 use the first rule only.
- The simulated rigs in every figure above have exactly the form the fitting assumes. On a second, independent simulator with effects the fit has no terms for, the method as built does not hold up: see the next section.
- The 2 second calibration throws the links right around. On the first rig a real machine would then wait about two minutes for them to settle before it could move; scored trials start from rest.
- Most results rest on 60 rigs per transition and one seed; only the stage 6 base rig has two seeds on all 56, and the second seed changed how many transitions into 011 pass from seven to one. The transitions of a seed are scored on the same 60 rigs, so pooled figures are not independent trials: their 95% intervals treat each rig as a cluster (Wilson at the trials divided by the design effect; `scripts/stage6.py`). With as few failures as the base has, the design effect cannot be estimated well, and the rig counts are the honest sample size: 120 rigs, not 840 trials.
- Another group has run a learned controller on a real triple pendulum (Koo et al., Electronics, 2026) by measuring the machine first and training on the measured model. That recipe has not been tried here; it is written up as a probe.

## The validation plant: what happens when the rig is not the model

An outside review (2026-12-12) pointed out that the fit, the planner, the tracker and the plant they were scored on all share one set of equations. `src/npend/validation/` is a second plant on MuJoCo that shares no dynamics code with them. The controller is unchanged and sees encoder readings only. Probes 22 to 25 in [docs/reports/method-search/probes.md](docs/reports/method-search/probes.md) have the predictions and results; the table is [docs/reports/validation/results.md](docs/reports/validation/results.md).

![The same chain of transitions on this repository's simulator and on the MuJoCo plant, side by side](docs/media/side_by_side.gif)

*The clip above on both simulators, with no extra effects on the MuJoCo side: the case of the first point below. One rig, so it shows what agreement looks like and measures nothing; the counts below are the evidence, and with a stretching belt the right-hand side fails.*

- **With no extra effects the two simulators agree.** Open-loop motion matches to 1e-7 rad, and the base rig scores 179 of 180 on three transitions and 57 of 60 on 000 to 011 (180 and 59 on the repository's own plant).
- **With six kinds of unmodelled effect at sizes guessed for an ordinary belt-driven rig, it scores 43 of 180 and 9 of 60.** No swing-up succeeds.
- **Belt stretch is the cause.** A drive that resonates at 35 Hz, with the cart's position read at the motor, gives 36 of 180 by itself. At 80 Hz the swing-up mostly works and two other transitions lose a third to a half; at 120 Hz and above everything is back. So this controller needs a drive whose first resonance is above roughly 100 Hz, or it needs to know about the resonance.
- **Stiction and link flex cost nothing visible** (177 and 179 of 180).
- **Part of the loss is the calibration, not the controller.** Given each rig's true constants, the controller handles the 80 Hz drive (58 of 60) and still fails completely at 35 Hz. The 2 second fit is thrown off by effects it cannot represent, and 101 to 111 is the transition that does not forgive it.
- **A filtered fit repairs the calibration on a ringing drive** (probe 25). Low-pass filtering the calibration record at 25 Hz before the fit brings the 80 Hz belt back to 29, 27 and 25 of 30 on three transitions (27, 15 and 20 with the plain fit) and costs nothing on a rigid rig. So with that fit the drive has to resonate at 80 Hz or above. At 50 Hz the hold with all links up still fails.
- **A stiff drive is necessary, not sufficient.** With every typical effect and a 120 Hz drive the swing-up scores 29 of 30, but 101 to 111 scores 20 and 000 to 011 scores 12, with either fit. What is left is the encoders' angle-dependent error and the motor's cogging and ripple, and the 2 second calibration cannot measure either.
- **Encoder error that varies with angle costs trials, and so do the motor's cogging and force ripple together,** on 101 to 111 and 000 to 011 (163 to 168 of 180 pooled, 37 to 41 of 60 on 000 to 011) and leave the swing-up whole.

Every effect size is an estimate, not a measurement, and this is still simulation: it shows that the method as built depends on a stiff drive, not what a built rig will do.

## Setup

Linux, or WSL2 on Windows, with [uv](https://docs.astral.sh/uv/) and Python 3.13. The `dev` script in the repository root runs `uv run <args>` with the project's environment kept at `~/.venvs/n-pendulum`; the first run creates it.

    git clone https://github.com/ZachDeLong/n-pendulum
    cd n-pendulum
    ./dev pytest -q              # fast tests
    ./dev pytest -q -m slow      # the slow ones

The dependencies ask for JAX with CUDA. Without an NVIDIA GPU JAX falls back to the CPU, which is enough for the tests, planning and scoring; only the reinforcement learning baselines need the GPU. On Windows, run the commands inside WSL, for example `wsl -d Ubuntu -e bash -lc "cd ~/n-pendulum && ./dev pytest -q"`.

## Running things

Every script takes `--joint-friction` explicitly; there is no default rig on the command line. Outputs go to `out/`, which is git-ignored.

    # plan the reference library of the stage 6 base rig (resumable)
    ./dev python scripts/plan_all.py --n 1 2 3 --grades mid --joint-friction 0.2 --link-mass 10 --cart-mass 5

    # score one stage 6 point: 60 rigs, each identified, replanned and tracked
    ./dev python scripts/stage6.py run --point base
    ./dev python scripts/stage6.py run --point push_0.10 --set push_scale=0.10
    ./dev python scripts/stage6.py report --out docs/reports/stage-6/results.md

    # one transition, with the calibration, on any rig
    ./dev python scripts/score_calibrated.py --n 3 --grade mid --joint-friction 0.02 --start 000 --target 111 --trials 60 --seed 1 --identify 2 --out out/identified_mid.jsonl

    # score a level of the validation plant (MuJoCo), then write its table
    ./dev python scripts/score_validation.py run --level belt
    ./dev python scripts/score_validation.py run --level belt --point lp_belt_80 --set belt_hz=80 --fit lowpass_hz=25
    ./dev python scripts/score_validation.py report --out docs/reports/validation/results.md

    # the clips at the top of this file: simulate one rig's chain on either plant, then draw it
    ./dev python scripts/demo_clips.py simulate --plant npend --push 0 140 0.1 --push-extra 3 --out out/demo/npend.npz
    ./dev python scripts/demo_clips.py simulate --plant mujoco --push 0 140 0.1 --push-extra 3 --out out/demo/mujoco.npz
    ./dev python scripts/demo_clips.py render out/demo/npend.npz --out out/demo/hero.mp4
    ./dev python scripts/demo_clips.py render out/demo/npend.npz out/demo/mujoco.npz --out out/demo/side_by_side.mp4
    # the same rig with and without the calibration
    ./dev python scripts/demo_clips.py simulate --plant npend --rig 1 --no-calibration --push 0 140 0.1 --push-extra 3 --out out/demo/rig1_uncalibrated.npz
    ./dev python scripts/demo_clips.py simulate --plant npend --rig 1 --push 0 140 0.1 --push-extra 3 --out out/demo/rig1_calibrated.npz
    ./dev python scripts/demo_clips.py render out/demo/rig1_uncalibrated.npz out/demo/rig1_calibrated.npz --out out/demo/calibration.mp4

    # watch a tracked motion
    ./dev python scripts/demo_tracker.py --joint-friction 0.02 --n 3 --grade lab --start 000 --target 111

## Where things are

| Path | Contents |
|---|---|
| `src/npend/` | `params`, `dynamics`, `realism`, `env`, `render` (simulator); `planner/`; `control/` (tracker, hold, `identify`); `rl/` (PPO, TQC) |
| `scripts/` | Planning, scoring, training and demo commands; each file's docstring gives its usage |
| `docs/media/` | The clips shown in this file (`scripts/demo_clips.py` makes them) |
| `data/references*/` | Planned reference libraries and feasibility tables, one folder per rig variant |
| `docs/reports/stage-6/` | Stage 6: the [final report](docs/reports/stage-6/report.md), the plan with each prediction and result, and the table of all points |
| `docs/reports/method-search/` | The probes, each with its prediction written before the run: 1 to 21 from stages 4 to 5, 22 to 25 on the validation plant |
| `src/npend/validation/`, `docs/reports/validation/` | The independent MuJoCo plant, and the table of its results |
| `docs/reference/` | Detail that used to be in this file: [planner](docs/reference/planner.md), [tracker](docs/reference/tracker.md), [learned baselines](docs/reference/learned.md), and [simulator checks, limits and conventions](docs/reference/simulator.md) |

## Open work

- **Making the method survive the validation plant.** The calibration fit now has a filter that ignores a ringing drive (probe 25). Still open, none started: a measurement of each encoder's angle-dependent error and of the motor's position-dependent force (the 2 second calibration cannot give either), a hold with all links up that tolerates a drive below 80 Hz, and why the effects compound at 011. Also owed there: all eight transitions and a second seed.
- **The hold at 011.** It is the weak case on every rig and every axis of stage 6, and about one rig in twenty holds it just outside the band. Nothing has been tried on the hold itself.
- **Causes stage 6 found and did not separate:** why a coarse encoder sends the cart to the track end, which of `hobby`'s figures spoils its fits, why a light cart runs away holding 011, and why the planner's direct motion from 001 to 011 diverges.
- **A learned controller trained on the identified model**, the recipe Koo et al. used on hardware. Written up as a probe, not yet run (it needs a GPU and hours of training).
- **A physical rig**, to check the simulator and the method against real hardware.
- **Four links.** The hold fails with the last link up for the fourth link tried so far (probe 5).

## How work is done here

Each experiment gets a prediction and a drop criterion written and committed before it runs, then its result, right or wrong. Measured figures are not pinned in tests; they are recorded in `docs/reports/recorded-measurements.md`.

The project is Zach DeLong's. Much of the code and the reports were written with Claude Code (Anthropic's AI coding assistant), working from the owner's decisions; the documents mark which calls were Claude's and which were the owner's.

## License

MIT, see [LICENSE](LICENSE).
