# n-pendulum

A simulation study of one question: can a controller move a pendulum of one to three links on a cart between any two of its equilibria (each link up or down), using only the cart's motion, on hardware you could actually build? And what hardware does that take?

Everything here is simulation. Nothing has been built or measured on hardware. Last updated 2026-12-12.

## The short version

No two real machines are identical. Parts come out a few percent heavier or longer than the drawing, and with three links that is enough to make a planned motion fail.

The method that works here is **identify, then plan**:

1. The rig hangs at rest and shakes its cart for 2 seconds while recording its encoders.
2. The simulator's physical constants are fitted to that record.
3. Each motion is planned again for the fitted rig, and a classical tracker follows it.

There is no training. Reinforcement learning (PPO, TQC) was tried as the alternative and matched it on nothing: TQC needs 6 to 12 simulated hours to learn one swing-up on the best hardware grade and learns nothing in 30 hours on the middle grade.

## Where it stands

| Stage | What | State |
|---|---|---|
| 1 | Simulator (JAX) with friction, force limits, motor lag, delay, quantized encoders, pushes, three hardware grades (`hobby`, `mid`, `lab`) | Done |
| 2 | Trajectory planner (direct collocation, CasADi and IPOPT): a reference motion for every transition | Done |
| 3 | Model-based tracker that follows a reference from encoder readings and holds the target | Done |
| 4 to 5 | Learned controller | Closed 2026-12-09 with identify-then-plan as the result |
| 6 | Sensitivity sweeps and the final report | In progress, see below |

**Results on the first rig** (links of 20 to 80 g, joint friction 2e-5 N m, one or two seeds of 60 rigs):

- All 56 three-link transitions pass 95% on `lab` after a 2 second calibration, 55 directly and one as a two-step route.
- On `mid`, the 49 transitions that do not end at 011 (bottom link down, top two up) pass on both seeds. The seven into 011 succeed about 9 times in 10: the hold there sits close to the 5 degree band.
- Without calibration the same controller passes 8 of 56 on `mid`.
- In chains of 20 transitions in a row, 98.4% (`mid`) and 99.8% (`lab`) of transitions succeed.

That rig is a best case. No listed bearing gives 2e-5 N m for a whole joint, and built rigs use links ten times heavier.

**Stage 6** starts again from a rig people could build and asks where the method breaks. The base rig (rulings of 2026-12-10): links of 0.8, 0.75 and 0.2 kg, joint friction 2e-4 N m, a 5 kg cart with about 200 N of force, `mid` electronics, 2 second calibration, and a hold that returns the cart to the centre.

Results so far (60 rigs per transition; one seed unless said):

- **The base rig passes all eight scored transitions on two seeds**: 837 of 840 trials on the seven pooled ones (99.6%), and 113 of 120 on 000 to 011, the hold that is marginal on the first rig too (59 and 54 of 60). With the nominal plan the same rigs score between 3 and 54 of 60. Under the stricter rule (cart within 0.10 m of the centre and averaging under 0.10 m/s over the last second) 826 of 840 pass.
- **It does not care how far the parts are from the drawing.** With parts up to 20% off, four times the grade's figure, three transitions score 179 of 180. A fixed encoder offset of 0.5 degrees changes nothing once the calibration reads it at rest.
- **The cart has to outweigh the links about three times.** On a 1 kg cart the same rig holds 011 in 19 of 60 trials, on 2 kg in 50, on 5 kg in 59.
- **It is sensitive to how hard the rig is pushed.** The simulator's random pushes are an invented figure. The swing-up scores 60, 60, 53 and 32 of 60 at half the base size, the base, one and a half times and twice it; 000 to 011 scores 60, 59, 36 and 18. The failures are the links leaving the 5 degree band during the hold, and a heavier cart does not help.
- **Joint friction has a limit between 3e-4 and 5e-4 N m for these links.** At 3e-4 N m three transitions still score 180 of 180 and 000 to 011 scores 55; at 5e-4 N m the swing-up scores 51 and 000 to 011 scores 38.

The plan, each prediction as written before its run, and every result are in [docs/reports/stage-6/plan.md](docs/reports/stage-6/plan.md). The table of all points is [docs/reports/stage-6/results.md](docs/reports/stage-6/results.md).

## Read the numbers with their limits

- A trial succeeds when the links end within 5 degrees of the target and stay there for 10 s without the cart reaching a track end. Stage 6 also records a stricter rule, with the cart at rest near the centre at the end. Figures from before stage 6 use the first rule only.
- The simulated rigs in every figure above have exactly the form the fitting assumes. On a second, independent simulator with effects the fit has no terms for, the method as built does not hold up: see the next section.
- The 2 second calibration throws the links right around. On the first rig a real machine would then wait about two minutes for them to settle before it could move; scored trials start from rest.
- Most results rest on 60 rigs per transition and one or two seeds.
- Another group has run a learned controller on a real triple pendulum (Koo et al., Electronics, 2026) by measuring the machine first and training on the measured model. That recipe has not been tried here; it is written up as a probe.

## The validation plant: what happens when the rig is not the model

An outside review (2026-12-12) pointed out that the fit, the planner, the tracker and the plant they were scored on all share one set of equations. `src/npend/validation/` is a second plant on MuJoCo that shares no dynamics code with them. The controller is unchanged and sees encoder readings only. Probes 22 to 24 in [docs/reports/method-search/probes.md](docs/reports/method-search/probes.md) have the predictions and results; the table is [docs/reports/validation/results.md](docs/reports/validation/results.md).

- **With no extra effects the two simulators agree.** Open-loop motion matches to 1e-7 rad, and the base rig scores 179 of 180 on three transitions and 57 of 60 on 000 to 011 (180 and 59 on the repository's own plant).
- **With six kinds of unmodelled effect at sizes guessed for an ordinary belt-driven rig, it scores 43 of 180 and 9 of 60.** No swing-up succeeds.
- **Belt stretch is the cause.** A drive that resonates at 35 Hz, with the cart's position read at the motor, gives 36 of 180 by itself. At 80 Hz the swing-up mostly works and two other transitions lose a third to a half; at 120 Hz and above everything is back. So this controller needs a drive whose first resonance is above roughly 100 Hz, or it needs to know about the resonance.
- **Stiction and link flex cost nothing visible** (177 and 179 of 180).
- **Part of the loss is the calibration, not the controller.** Given each rig's true constants, the controller handles the 80 Hz drive (58 of 60) and still fails completely at 35 Hz. The 2 second fit is thrown off by effects it cannot represent, and 101 to 111 is the transition that does not forgive it.
- **Encoder error that varies with angle costs trials, and so do the motor's cogging and force ripple together,** on 101 to 111 and 000 to 011 (163 to 168 of 180 pooled, 37 to 41 of 60 on 000 to 011) and leave the swing-up whole.

Every effect size is an estimate, not a measurement, and this is still simulation: it shows that the method as built depends on a stiff drive, not what a built rig will do.

## Setup

The project runs inside WSL2 Ubuntu with uv and Python 3.13. Install uv inside WSL, not on Windows. `./dev <args>` means:

    wsl -d Ubuntu -e bash -lc "cd /mnt/c/Users/zachd/n-pendulum && bash dev <args>"

`dev` runs `uv run <args>` in the project environment, which lives at `~/.venvs/n-pendulum` inside WSL. The first `./dev pytest -q` creates it.

    ./dev pytest -q              # tests
    ./dev pytest -q -m slow      # the slow ones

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

    # watch a tracked motion
    ./dev python scripts/demo_tracker.py --joint-friction 0.02 --n 3 --grade lab --start 000 --target 111

## Where things are

| Path | Contents |
|---|---|
| `src/npend/` | `params`, `dynamics`, `realism`, `env`, `render` (simulator); `planner/`; `control/` (tracker, hold, `identify`); `rl/` (PPO, TQC) |
| `scripts/` | Planning, scoring, training and demo commands; each file's docstring gives its usage |
| `data/references*/` | Planned reference libraries and feasibility tables, one folder per rig variant |
| `docs/reports/rulings.md` | Every decision, who made it, and what it costs if wrong |
| `docs/reports/stage-6/` | Stage 6 plan, predictions and results |
| `docs/reports/method-search/` | The 21 probes of stages 4 to 5, each with its prediction written before the run |
| `docs/reference/` | Detail that used to be in this file: [planner](docs/reference/planner.md), [tracker](docs/reference/tracker.md), [learned baselines](docs/reference/learned.md), [simulator checks, limits and conventions](docs/reference/simulator.md), and the [long-form status of 2026-12-10](docs/reference/status-2026-12-10.md) |
| `docs/superpowers/` | The original design spec and the stage 1 to 3 build plans, kept as history |

## How work is done here

Each experiment gets a prediction and a drop criterion written and committed before it runs, then its result, right or wrong. Owner decisions go in `docs/reports/rulings.md` with the cost of being wrong. Measured figures are not pinned in tests; they are recorded in `docs/reports/recorded-measurements.md`.
