# n-pendulum

A simulation study of one question: can a controller move an n-link pendulum on a cart (n = 1 to 3) between any two of its equilibria, using only the cart's motion, on hardware you could actually build, and what hardware does that take? A physical rig follows only if the simulation says it is worthwhile. The full design is in [docs/superpowers/specs/2026-12-04-pendulum-controller-design.md](docs/superpowers/specs/2026-12-04-pendulum-controller-design.md).

## The idea in plain words

No two real machines are identical. Parts come out slightly heavier or longer than the drawing says, and with three links those small differences are enough to make a planned motion fail.

The usual machine-learning answer is trial and error: let a controller practice until it learns. Here that took 6 to 12 hours of simulated practice to learn one move on a near-perfect machine, and 30 hours got nothing on a cheaper one. Those are hours inside the simulator, not hours on a machine, and the practice was on a machine whose parts were not known. Another group has since measured their real triple pendulum first, trained a controller in simulation on the measured model and run it on the machine (Koo et al., 2026). This project has not tried that recipe; it is written up as a probe to run.

This project's answer is different. Before anything else, the cart shakes back and forth for 2 seconds, starting with the links hanging. The shake is hard enough to throw the links right around. From how they move, the software works out what this particular machine is really like, then plans its moves for that exact machine. No trial and error is involved. On a well-built simulated machine all 56 moves between the eight arrangements work, 55 directly and one in two steps. On a cheaper one, the 49 moves that do not end at one arrangement (bottom link hanging, top two up) work, and the seven that do succeed about 9 times in 10.

Measuring a machine and then planning for it is established practice in control engineering. What this project adds is the measurement: 2 seconds of recorded motion is enough for every three-link move, with no training, and where it stops working. All of it is simulation so far, on simulated machines that have exactly the form the software assumes; 2 seconds is the data the method needs, not the time until a machine is ready to move (see the end of this section). One thing a real machine would add: after the shake the links are still swinging, and with joints this smooth they take minutes to come to rest. The simulated moves start from rest and do not count that wait. A gentler shake that leaves the links nearly still was tried, and it does not tell the software enough about the machine. Letting the machine wait and then steady itself was tried too: it is ready about two minutes after the shake on 55 of 60 simulated machines.

## Where the project stands

Everything here is simulation. Nothing has been built or measured on hardware. Last updated 2026-12-10.

**In one paragraph.** A three-link pendulum on a cart can be moved between all eight of its equilibria and held there, in simulation, on `lab`-grade hardware with low-friction joints: every one of the 56 transitions succeeds in at least 95% of randomized trials, from rest and inside chains of 20 transitions in a row. The controller that does it is model-based and needs no training. Standard reinforcement learning reaches the same bar on the swing-up after 6 to 12 hours of simulated plant time (TQC) or about 200 (PPO), and nothing learned has yet beaten the model-based controller on any case. The result depends on how small each joint's friction is against the weight of the link it carries: the friction must not be able to hold a link more than about a tenth of a degree off its balance point. With the project's first links (20 to 80 g) that needs joints 50 times smoother than the starting value, which no listed bearing gives for a whole joint. With links of the weight people build (0.2 to 0.8 kg) ordinary bearings give it; that rig is the base of stage 6 (rulings of 2026-12-10). It also depended on precisely made hardware, until the last experiment so far: a rig that first shakes its cart for 10 seconds, fits its own constants from the encoder record and plans for them passes 54 of the 56 transitions on mid-grade hardware (98.9% of 3,360 trials) with the planner's plainest motions, where the uncalibrated controller passes 8 and a standard learner gets nothing on the swing-up after 30 hours of training. A second set of 60 rigs gives 51 of 56 (98.4%): the 49 transitions that do not end at one configuration, 011, pass on both, and holding 011 on that hardware sits about a degree inside the 5 degree band. Two seconds of calibration does as well as ten on both sets of rigs (55 and 52 of 56, every failure at 011). Inside chains of 20 transitions in a row the calibrated rig succeeds on 98.7% of them. On `lab` hardware the same calibrated rig passes 55 of 56 on each of two seeds, and the remaining one as a two-step route; two seconds of calibration gives the same result there.

| Stage | What it is | State |
|---|---|---|
| 1 | Simulator in JAX with a hardware realism layer: friction, motor force limits and lag, command delay, quantized encoders with no velocity signal, random pushes, three hardware grades (`hobby`, `mid`, `lab`) | Done |
| 2 | Trajectory planner (direct collocation, CasADi and IPOPT): a reference motion for every transition, verified by replay in the simulator | Done |
| 3 | Model-based tracker following those references from encoder readings, scored over randomized trials, from rest and in chains | Done for three links on `lab` with low-friction joints: 56 of 56 transitions at 95% or above. Not done: other grades, the default joint friction, the cart-at-centre criterion |
| 4 to 5 | Learned controller | **Closed (Zach, 2026-12-09), with identify-then-plan as the result.** Nothing learned matched the model-based controller, which is the design's stop point for these stages; the one- and two-link neural controllers were not run. What was done: baselines (PPO, TQC) for one three-link transition, and eighteen probes: three for a learned method (one partial, two negative), calibration (positive: a rig that identifies itself in 10 s passes 54 and 51 of 56 transitions on `mid` hardware on two seeds and 55 of 56 on `lab` on two seeds, and 98.7% and 99.9% of transitions inside chains of 20; holding 011 on `mid` is marginal), four links (the hold fails) |
| 6 | Sensitivity sweeps, final report | Started 2026-12-10 on the base rig (links of 0.8, 0.75 and 0.2 kg, joints of 2e-4 N m). Plan, predictions and results: [docs/reports/stage-6/plan.md](docs/reports/stage-6/plan.md). First results (one seed, 60 rigs): seven of eight scored transitions pass 420 of 420 trials on the base rig and the cart ends within a centimetre of the centre; holding 011 needs a cart about three times the links' weight (19 of 60 on the 1 kg cart, 58 on 5 kg); the 95% bar is lost between 2e-4 and 5e-4 N m of joint friction |

**What works**

- **All 56 three-link transitions pass the design's bar**, on `lab` with low-friction joints: each succeeds in at least 95.1% of 1,000 randomized trials on two seeds (mean 99.3 to 99.4%). Inside chains of 20 random transitions in a row, each starting where the last ended, 99.4 to 99.5% of about 23,000 attempted transitions succeed on each of two seeds, every transition is at 95.3% or above, and the rate does not fall along the chain. See [All 56 three-link transitions](#all-56-three-link-transitions).
- **What it took**, starting from 17 of 56 with the first tracker and the planner's cheapest motions: choosing each motion by trials among planned alternatives; a tracker that estimates each joint's damping as it goes; a stiffer gain for holding the target; and doing 23 of the transitions as a route through one or two other configurations, mostly all-down. Each is an established technique.
- **Which planned motion is followed matters more than anything else tried.** For one transition, 113 different valid motions score from 1.5% to 100% with the same tracker, and the planner's cheapest one scores 37%. See [docs/reports/method-search/motion-variety.md](docs/reports/method-search/motion-variety.md).
- **Finding a motion is not the obstacle; following it is.** Every transition for one, two and three links has a planned motion within the force, speed and track limits on all three grades. See [Trajectory planner](#trajectory-planner).

**Identify, then plan** (the one positive result of the method search)

- The rig hangs at rest, moves its cart along a sum of sines for 10 seconds and records its encoder readings and commands. The simulator's physical parameters are fitted to that record, the motion is planned again for the fitted rig, and the tracker is designed for it. No training.
- On `mid` hardware, over five transitions and two seeds: 357 of 360 trials (the swing-up 60 of 60 and 59 of 60; 010 to 101, 000 to 011, 111 to 000 and 101 to 111 at 60, 59, 60 and 59 of 60), against 0 to 57 of 60 without calibration. These use the planner's cheapest motions and the first tracker, with no trial selection and no routes. A standard learner (TQC) trained on `mid` scores 0 of 200 at every evaluation up to 30 plant hours, in two runs.
- **All 56 transitions on `mid`:** 54 pass at 95% (57 of 60 or more) and 3,323 of 3,360 trials succeed, with the planner's cheapest motions, the first tracker, no trial selection and no routes. With the nominal plan 8 of 56 pass. The two that fail both end at 011 (42 and 54 of 60).
- **All 56 transitions on `lab`:** 55 pass and 3,334 of 3,360 trials succeed (99.2%), again with the cheapest motions, the first tracker and no routes; the nominal plan passes 19. So identification alone does nearly what the four-part pipeline above did. The one failure, 001 to 011 (39 of 60), is the same transition that fails on `mid`: that stored motion is the problem, not the grade.
- **A second seed on `lab`** (60 new rigs, probe 13): again 55 pass, 3,339 of 3,360 trials (99.4%); the nominal plan passes 17. The one failure is again 001 to 011 (41 of 60, every failure a fall during the motion), and as a route through all-down it scores 60 of 60. No trial on this seed failed the band. Over both seeds on `lab`: 6,673 of 6,720 trials (99.3%), and all 56 transitions pass with that one route.
- **A second seed on `mid`** (60 new rigs): 51 of 56 pass and 3,307 of 3,360 trials succeed (98.4%); the nominal plan passes 7. All five failures end at 011, and so do seed 1's two. Over both seeds the 49 transitions that do not end at 011 all pass (5,862 of 5,880 trials, 99.7%); the seven into 011 succeed in 768 of 840 (91.4%).
- **Holding 011 on `mid` is the weak point, not reaching it.** There the largest link error during the hold has a median of 3.0 degrees and a 95th percentile of 5.0 against the 5 degree band; every other target is well inside (medians 0.3 to 2.4 degrees). Routes through all-down lifted the two seed-1 failures to 58 of 60 but score 55 to 56 of 60 on the second seed, every failure in the hold. Planning for the rig's true constants does no better (57 of 60 on 000 to 011), so identification is not what limits it. Held on its own, 011 loses 1.5% of trials to pushes on a perfectly known `mid` rig (hold error 3.1 degrees, 95th percentile 4.7), and no value of the hold gain widens that margin (probe 11). The error is on the first link, the one that hangs and swings when pushed; a hold that weights the hanging link more removes the band failures and makes five of 60 rigs fall instead (probe 12). The band is not widened for this: the seven transitions into 011 on `mid` are reported as scored. On `lab`, 001 to 011 passes as a route (58 and 60 of 60 on two seeds).
- **Chains of 20 random transitions in a row** (60 rigs per grade, each identified once, every transition planned again for the fitted rig and started where the last one ended): 1,048 of 1,062 attempted transitions succeed on `mid` (98.7%) and 1,182 of 1,183 on `lab` (99.9%), with no decline along the chain. 46 and 59 of the 60 rigs finish all 20.
- 101 to 111 is the motion no tracker could follow directly on `lab` hardware (19% at best). Identified and replanned, it is followed directly in 59 of 60. The hard motions were hard for the same reason as the easy ones.
- Why it works: the tracker hardly cares whether it knows the rig (designing only the tracker for the true constants changes nothing), but a motion planned for nominal parts is not a motion of a rig whose parts are 5% off.
- **The calibration can be much shorter than 10 s on the two transitions tested** (probe 14, `mid`): after 5, 3 and 2 s the swing-up scores 60 of 60 each time and 101 to 111 scores 60, 60 and 59 (10 s: 60 and 59; no calibration: 20 and 0). Two seconds is the shortest the cart's excitation allows. **With the 2 s fits, all 56 on the same rigs: 55 pass and 3,320 of 3,360 trials succeed (98.8%), against 54 and 3,323 after 10 s** (probe 15, one seed). The one failure is 001 to 011, the stored motion that fails on every grade and seed. **On the second seed** (probe 16): 52 pass and 3,291 of 3,360 succeed (97.9%), against 51 and 3,307 after 10 s; the 49 transitions not ending at 011 score 2,928 of 2,940 at both lengths, and all four failures end at 011. So on `mid` the method needs 2 s of plant data per rig: over both seeds the 49 pass on both (99.6% of 5,880 trials) and the seven into 011 succeed in 90.0% (91.4% after 10 s). **On `lab` after 2 s** (probe 17, one seed): 55 of 56 pass and 3,335 of 3,360 succeed (99.3%), against 55 and 3,334 after 10 s; 001 to 011 fails directly (40 of 60) and passes as a route (58 of 60), as before. So all 56 three-link transitions pass on `lab` after 2 s of plant data per rig. **In chains of 20 after 2 s** (probe 18): 99.8% of attempted transitions on `lab` (58 of 60 rigs finish all 20) and 98.4% on `mid` (43 of 60), against 99.9% and 98.7% after 10 s.
- **The calibration is violent, and the wait after it is not simulated.** Seen while rendering a trial (2026-12-09, three `lab` rigs): the cart's sum of sines reaches 0.3 m and throws the links over the top, one full turn of a link in the 2 s run and 4 to 9 turns in the 10 s run. Each scored trial then starts from rest. With the cart held at the centre after the run and these low-friction joints, the largest link swing is still 14 to 44 degrees after 30 s, 10 to 28 after 2 minutes and 6 to 17 after 4 minutes. So "2 s" is the plant data the method needs, not the time until a rig is ready: a real rig would wait some minutes, damp the swing actively, or calibrate more gently. Calibrating more gently was tried (probe 20, `mid`, 60 rigs, two transitions) and does not work at 2 s: with the cart's shake cut to a sixth, the links stay within 30 degrees of hanging and the swing-up still passes 60 of 60, but the direct 101->111 falls from 59 to 48, and to 29 and 7 at smaller shakes. The gentle data fits well and still leaves the masses, lengths and joint damping further from the rig's. So the method as built needs the violent run and the settling is part of its cost, once per rig, since every move reuses the one fit. The whole sequence with no reset was then tried (probe 21, `mid`, 60 rigs): after the calibration the cart is held until the encoders show the links within 30 degrees of hanging (21 to 237 s, median 104 s), the tracker's hold at all-down damps the rest in 10 s, and the moves start from that state. 54 of 60 rigs do all of it. The moves score what they score from rest (55 of 55, 55 of 55 and 54 of 55 for 000->111, 000->101 and 101->111 after it); the six failures are five rigs where the hold drives the cart into a track end while catching the swing, and one rig that also fails from rest. So a `mid` rig is ready about two minutes after it starts calibrating on 55 of 60 rigs, and the hand-over hold is the step to fix. `out/demo_calibrated.py` and `out/settle_after_calibration.py` (scratch) made the video and the figures.
- Limits: 60 trials per transition, two seeds on each grade (about 20 attempts per transition inside chains); not yet the default joint friction or four links; nothing on a real rig. The pipeline is standard practice on hardware. What one pass through the literature did not find reported is this comparison (calibrated plan, nominal plan, randomized RL, one parameter spread, a multi-link cart pendulum) and the finding that the motion, not the tracker, has to fit the rig. Probes 4 and 6 in [docs/reports/method-search/probes.md](docs/reports/method-search/probes.md).

    ./dev python scripts/score_calibrated.py --n 3 --grade mid --joint-friction 0.02 --start 000 --target 111 --trials 120 --first 60 --seed 1 --identify 10 --out out/identified_mid.jsonl

**What learning does here**

- **Baselines on the three-link swing-up.** PPO first reaches 95% after 182, 218 and 273 simulated plant hours in three of four runs. TQC, which reuses its data, needs 12, 8 and 6 hours in three of three runs. Final policies score 98 to 99% of 1,000 trials on fresh seeds. Both are unstable: a policy at 95% can be at 40% one evaluation later. The model-based tracker scores 99.5% on the same motion with no training. See [Learned controller](#learned-controller-ppo-and-tqc-baselines).
- **A learned correction on top of the tracker helps a hard motion quickly and then stalls.** On a direct motion the tracker follows in 59% of trials, the corrected tracker reaches 70 to 92% within 4 plant hours (three seeds) where learning from scratch is at 1 to 34%, and never reaches 95%. Showing the policy the rig's true parameters, or giving the correction the whole force range, does not lift it. The route through all-down does that transition at 99.1% with no training.
- **Learning does not rescue the default joint friction.** There the model-based tracker scores 0%, and so does TQC, from scratch and as a correction, at every evaluation up to 20 plant hours.

**What the result depends on**

- **Joint friction that is small against the links' weight.** Every reliable figure above is for joint Coulomb friction of 2e-5 N m on links of 20 to 80 g. One best-grade instrument bearing at a light load has that much starting torque and a joint has two, so no listed part gives it for a whole joint. What decides the hold is the friction against the link's weight, and links ten times heavier on joints of 2e-4 N m (two ordinary bearings and a contactless encoder, with margin) are the same case: that is the base rig of stage 6. At the starting value of 1e-3 N m with the light links no controller tried, model-based or learned, holds three links, and identify-then-plan does not either (0 of 10 on `lab` in a scratch run). A heavier last link ("design B") is not a free fix: it helps one transition and ruins another. See [Classical tracker](#classical-tracker) and [Design B](#design-b-a-heavier-last-link).
- **`lab`-grade hardware, unless the rig calibrates itself.** On `mid` and `hobby` (parts within 5% and 10% of nominal, slower and coarser electronics) the three-link swing-up succeeds in about a third of trials and in none. Designing the tracker for each rig's true constants barely changes that; planning the motion for them does. And the constants do not have to be given: identified from a 10-second calibration run (`npend.control.identify`), they give 60 of 60 on `mid` and 26 of 60 on `hobby`, the same as with the true constants (60 and 28). See "Identify, then plan" below.
- **The success rule.** In every figure above the cart is not required to end at the centre, and with the stiffer hold it travels up to 92 cm of a 100 cm half-track. The cause is that the hold had no integral term: it balances the links around whatever cart position cancels a constant error, and a fixed encoder error of 0.1 degrees on the last joint moves the cart half a metre. Zach ruled on 2026-12-10 that the cart must end at rest near the centre and that routes count. The hold can now carry the integral term and use the encoder offsets the calibration reads, and every new trial records both rules; the figures above have not been re-scored.
- **Encoders more accurate than they are fine.** The simulator models an encoder's resolution and a fixed offset of up to 0.05 degrees. It does not model error that varies with angle or noise, and a contactless magnetic encoder has 0.07 degrees of noise and up to 0.8 degrees of such error. Stage 6 sweeps this.

**Open**

- The probes are in [docs/reports/method-search/probes.md](docs/reports/method-search/probes.md), each with the prediction and drop criterion written before its run; of the twenty-seven predictions resolved so far, nine were wrong and four were only partly right. Probe 19 (1,000 trials per transition on `lab`) is part way through: 46 of 56 transitions have 250 trials, 45 of them at 95% or above.
- **Identify, then plan** passes every transition that does not end at 011 on `mid` on two seeds, 55 of 56 on `lab` on two (the one failure, 001 to 011, passes as a route on both), and holds up inside chains. Its stated limit: the hold at 011 on `mid` (a 3 degree error against the 5 degree band, which three changes to the hold gain have not widened). The band stays as it is and those trials count as failures; the rule is not adjusted to fit the result. Open: 1,000 trials, the default joint friction, four links, the 2 s calibration on a second `lab` seed, and how good the encoders must be.
- **Four links, first step: the hold fails.** With a fourth link added by continuing the pattern (0.15 m, 15 g), the tracker holds all 16 equilibria on the nominal plant, and under full realism it holds the 8 with the last link down (98.5 to 100%) and none of the 8 with it up (1.5 to 37.5%; all-up 4.5%). Random pushes alone break it; retuning the hold gain and adding an end weight do not fix it. `scripts/score_hold.py`, probe 5 in the same file. What would reopen it is a rig decision: another fourth link, smaller pushes, or a different kind of hold controller.
- Possibly new, as far as one pass through the literature can tell: the measured spread of tracking success across many valid motions of one transition; and nothing was found on moving a four-link pendulum between all of its equilibria, which this pipeline has not been tried on (the simulator and tracker now accept four links; there is no four-link planner run yet).
- A physical triple pendulum doing all its transitions has been published by others (Koo et al., Electronics 2026); this project has no hardware.

**Read these numbers with their limits.** Success means the links end within 5° of the target and stay there for 10 s without the cart leaving the track; it does not yet require the cart to end at rest near the centre, which the design calls for, and in successful trials the cart typically wanders 10 to 25 cm from centre, depending on the case, and up to about 50 cm (up to 92 cm of a 100 cm half-track in the 56-transition result, whose stiffer hold moves the cart more). "Full realism" randomizes link parameters, friction and encoder offsets and applies pushes (and timing jitter on `mid` and `hobby`); it does not randomize motor lag, delay or force scale. The tracker was tuned on the cases it is scored on. The simulator has no true stiction, link flex, belt stretch or backlash. A pass here is necessary evidence for a rig, not sufficient. Details and raw measurement lines are in the sections below and in [docs/reports/stage-3a/](docs/reports/stage-3a/); decisions made along the way without the owner are in [docs/reports/rulings.md](docs/reports/rulings.md).

**Where things are**

| Path | Contents |
|---|---|
| `src/npend/` | `params`, `dynamics`, `realism`, `env`, `render` (simulator); `planner/` (stage 2, and `rig`: planning again for an identified rig); `control/` (stage 3, and `identify`: calibration); `rl/` (PPO, TQC, the tracking and correction environments) |
| `scripts/` | `plan_all.py`, `render_plans.py` (planner); `tracker_ladder.py`, `demo_tracker.py` (tracker); `plan_trackable.py`, `select_by_trials.py`, `score_library.py`, `score_routes.py`, `score_chains.py`, `score_calibrated.py`, `score_calibrated_chains.py`, `score_hold.py` (motion selection, routes, chained runs, calibration from rest and in chains, hold-only trials); `train_ppo.py`, `train_tqc.py`, `score_policy.py`, `demo_policy.py` (learned baselines); `bench.py`, `demo_freeswing.py` |
| `data/references*/` | Planned reference libraries and feasibility tables, one folder per hardware variant |
| `docs/superpowers/` | The design spec and the plan each stage was built from |
| `docs/reports/` | Measurement reports and the record of decisions |

## Setup and the `./dev` convention

The project runs inside WSL2 Ubuntu only, with uv and Python 3.13. `./dev <args>` means:

    wsl -d Ubuntu -e bash -lc "cd /mnt/c/Users/zachd/n-pendulum && bash dev <args>"

`dev` runs `uv run <args>` in the project environment.

First-time setup: install uv inside WSL (not on Windows). The environment lives at `~/.venvs/n-pendulum` inside WSL, outside the Windows checkout; the first `./dev pytest -q` creates it and installs the dependencies.

## Tests

    ./dev pytest -q

## Benchmark

    ./dev python scripts/bench.py

Measured on an RTX 5060 Ti (three-link, `mid` grade, 4096 environments, 1,000 control ticks, float64):

    device=cuda:0 envs=4096 control_steps_per_s=1470545

The first call, including compilation, took 3.8 s. Under WSL2, JAX's GPU allocator gets about 3.7 GiB rather than the card's full memory, and JAX lists NVIDIA on WSL2 as experimental.

## Free-swing demo

    ./dev python scripts/demo_freeswing.py [--n 3] [--grade hobby] [--seconds 10] [--out out/freeswing_n3.mp4]

Starts every link upright with 0.01 rad added to each angle, applies no force and renders the fall to an MP4. Videos go in `out/`, which is git-ignored.

## Parameter checks and sweeps

`nominal` validates every parameter set it builds (`npend.checks.validate`) and raises `ValueError` rather than simulate something other than what was asked for. Code that builds or edits parameters itself, for example a sweep over link length or delay, must either go through `nominal` or call `validate(cfg, p, hw, frac)` on the result. Inside jitted code nothing can raise, so the simulator clips a delay longer than its buffer and integrates stiff friction inaccurately without any sign of it.

### Supported `length_scale`

The joint friction's Coulomb term is smoothed with `tanh(speed / 0.01 rad/s)`, so at rest it acts like a viscous damper of slope `mu_joint / 0.01`. That slope is fixed while link inertia shrinks roughly as length cubed, so short links make the velocity dynamics stiff, and RK4 at the fixed 0.25 ms step goes wrong: the state stays finite, but at scale 0.25 the angle error after 3 s reaches about 0.08 rad, comparable to the 5 degree success band. `validate` requires `PHYS_DT * stiffness <= 2.5` (RK4's real-axis stability limit is 2.785) at a near-worst sample: friction doubled, masses and inertias at 1 minus the grade's uncertainty. This is not the absolute worst case, because `sample` also varies link length and centre of mass. With those at their minimum too, a `hobby` three-link sample at scale 0.5 reaches 2.67, over the 2.5 check but still under 2.785.

Measured `PHYS_DT * stiffness` at that near-worst sample, three links:

| grade | 1.0 | 0.75 | 0.6 | 0.5 | 0.35 | 0.25 |
|---|---|---|---|---|---|---|
| hobby | 0.55 | 0.77 | 1.41 | 2.31 | 6.19 | 15.96 |
| mid | 0.34 | 0.73 | 1.33 | 2.19 | 5.86 | 15.12 |
| lab | 0.33 | 0.71 | 1.29 | 2.12 | 5.68 | 14.66 |

Supported: `length_scale >= 0.5` for two and three links, in every grade; `>= 0.35` for one link. Smaller scales raise `ValueError`. Scale 0.5 on `hobby` has little margin, so treat results there with care.

## Trajectory planner

The planner finds, for each pair of configurations of the links (every link up or down, `2^n x 2^n` pairs), a force trajectory that swings the pendulum from one to the other within the grade's limits. It produces one reference library per link count and grade, `data/references/n{n}_{grade}.npz`, and a feasibility table, `data/references/feasibility.md` (with `feasibility.json`). Both are committed.

Commands (run with `./dev`):

    ./dev python scripts/plan_all.py --joint-friction 1 --n 1 2                 # plan; resumable, run files in out/plan_runs
    ./dev python scripts/plan_all.py --joint-friction 1 --n 3 --workers 12      # three links take about half an hour
    ./dev python scripts/plan_all.py --joint-friction 1 --n 2 --grades mid --only 00_11 01_10 --redo
    ./dev python scripts/render_plans.py --joint-friction 1 --n 2 --grade mid   # all-down to all-up, back, and the longest plan
    ./dev python scripts/render_plans.py --joint-friction 1 --n 3 --grade lab --all
    ./dev python scripts/render_plans.py --joint-friction 1 --n 1 --grade hobby --only 0_1 --out out/plans

Videos go in `out/plans/` (git-ignored), named like `n3_lab_000_111.mp4`. The solid drawing is the reference; the ghost is the full open-loop replay of its force through the simulator.

Plans keep the force within 0.8, the top speed within 0.8 and the track half-length within 0.7 of each grade's limits. Every reference is found with a wider friction smoothing than the simulator, then polished at the simulator's own friction widths on a 0.01 s grid, and verified by replaying short 0.1 s windows from the reference through the simulator. References with status `planned` have been polished and verified; other statuses may keep a motion that failed verification or was never polished (a `hold` is a linear guess), and only `planned` and `hold` are usable by default. `planned` means consistent with the idealized simulator at nominal parameters over 0.1 s open-loop windows, with no motor lag, delay, noise or parameter spread; it is not evidence that a controller can track the reference.

Each library and each run file carries a fingerprint of what it was planned for: the planner model (masses, lengths, friction, limits, control period) and the tunables that shape a plan or its check (margins, friction widths, grids, window tolerances, the duration ladder). `load` raises `ValueError`, naming the fields that differ, for a library planned for anything else or without a fingerprint, and a planning run ignores stale run files and plans those transitions again.

A transition is `(start, target, net)`: `start` and `target` are tuples with one entry per link (0 down, 1 up), and `net[i]` is the number of half-turns link `i` makes on the way. Statuses:

- `planned`: a polished, verified reference within the margins.
- `hold`: start equals target; the reference holds the equilibrium for 1 s.
- `full_limits_only`: found and verified only with the full limits, not the margins. Not used unless asked for.
- `unverified`: the optimizer found a motion that the simulator's replay does not confirm.
- `not_found`: no motion found. The table lists the smallest relaxation of each limit found to work (`need`), or "not probed" for a limit the time budget never reached. The `need` factors come from search-grade solves (wide friction smoothing, 0.02 s grid) that were neither polished nor verified, so they are estimates of an upper bound, not measured requirements.
- `error`: the worker crashed or died; planned again on the next run.

Durations: `T` is the duration of the stored reference and `T_fastest` the shortest duration on the ladder (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0 s) that solved and verified. The ladder starts at 1.0, 1.5 and 2.0 s for one, two and three links, so `T_fastest` is not a lower bound on how fast the motion can be done. The stored reference is one ladder step slower than `T_fastest` when that also verifies; one planned from a limit probe keeps the probe's duration (4 or 6 s) for both.

Loading a reference and chaining two:

    from npend.planner.library import load, shift_to
    lib = load(2, "mid")                          # data/references/n2_mid.npz
    a = lib.reference((0, 0), (1, 1))             # Reference: x (K+1, 2n+2), f (K,), control_dt
    b = lib.reference((1, 1), (0, 1))
    b = shift_to(b, a.x[-1][:3])                  # add whole turns to the angles so b starts where a ends

`Library.reference` raises `KeyError` for a transition without a usable reference (`allow_full_limits=True` also accepts `full_limits_only`). `mirror_reference` gives the same motion swung the other way.

Run time, measured on 12 worker processes of a Ryzen 7 9700X: one and two links took about 2 minutes in total, three links 7, 8 and 12 minutes for lab, mid and hobby; the whole run (`plan_all.py --n 1 2 3`) took 29 minutes.

### Result

The planner used these grade limits (cart acceleration and top speed): hobby 20 m/s^2 and 2 m/s, mid 30 m/s^2 and 3 m/s, lab 50 m/s^2 and 5 m/s. Every transition for one, two and three links is planned on all three grades: 2, 12 and 56 transitions per grade, plus 2, 4 and 8 holds. Durations of the planned references (from `data/references/feasibility.md`):

| links | lab | mid | hobby |
|---|---|---|---|
| 1 | 1.5 s | 1.5 s | 1.5 to 2.0 s |
| 2 | 2.0 s | 2.0 to 2.5 s | 1.5 to 3.0 s |
| 3 | 2.0 to 2.5 s | 2.0 to 4.0 s | 2.0 to 6.0 s |

This passes the first stop point of the design spec: every three-link transition on the lab grade is planned or a hold.

## Classical tracker

The tracker (`npend.control`) follows a stored reference from the library and then holds its target. It sees only what a real rig would give it: the quantized encoder readings (cart position and relative joint angles), its own past commands, the reference and the grade's nominal parameters, never the true state or a trial's drawn parameters. Each tick a Kalman filter corrects its estimate of the state and of the applied motor force with the reading, and a predictor rolls that estimate forward across the command delay with the commands still in flight. The command is the reference's feedforward force minus a time-varying LQR gain times the predicted deviation from the reference; gains and filter gains are computed once on the host along the reference, linearized at nominal parameters, and the last row is the steady gain for the hold. Weights and noise levels are the Tunables in `src/npend/control/lqg.py`.

Commands (run with `./dev`; both default to `--joint-friction 0.02` and run on the CPU unless `JAX_PLATFORMS` is set):

    ./dev python scripts/tracker_ladder.py --joint-friction 0.02 --n 3 --grade lab --start 000 --target 111 [--trials 200] [--seed 0] [--levels full]
    ./dev python scripts/demo_tracker.py --joint-friction 0.02 --n 3 --grade lab --start 000 --target 111 [--seed 0] [--out out/tracker]
    ./dev python scripts/demo_tracker.py --joint-friction 0.02 --n 3 --grade lab --route 101 000 111 --tracker adaptive --library-root data/references_jf0.02_selected_adaptive

`tracker_ladder.py` prints one line per realism level: `ideal` (no delay, motor lag or quantization, no pushes or jitter), `nominal` (the grade's hardware at nominal parameters, no pushes or jitter), five single-effect levels that add one part of `full` to `nominal` (`pushes`, `spread` of masses, lengths, centres of mass and inertias, `friction` coefficients times 0.5 to 2, encoder `offsets`, timing `jitter`), and `full` (all of them, drawn per trial). Each line gives the rate, when the plant failures happened (during the reference, within 2 s after it, or later) and, over the successful trials, what the success rule does not judge: the median and 90th percentile of the hold error, the cart's peak excursion in the hold window and its position and speed at the end of the trial. At `ideal` and `nominal`, and at `nominal+jitter` on a grade without jitter (`lab`), every trial is the same run (nothing is drawn, no pushes, no jitter), so the ladder runs those levels once and marks them "deterministic, 1 run". `demo_tracker.py` runs the trial that `run_trials(..., trials=1, seed=seed)` would run, prints whether it succeeded and where the cart was, and renders it to `out/tracker/n3_lab_000_111_seed0.mp4` with the reference, extended by the hold, as the ghost.

A trial is one transition from rest: track the reference, then hold its target for 2 s plus a 10 s window. It succeeds when the plant never fails (the cart stays on the track, the state stays finite) and every link angle stays within 5 degrees of the target throughout the 10 s window. The rule does not look at the cart beyond the track ends. The design spec requires each transition to end with the cart at rest near the centre; that is not part of the rule yet, and it has to be before chained runs (whether to add it is the project owner's decision).

Raw measurement lines behind the figures in this section are in the task reports under `docs/reports/stage-3a/` (`task-3-report.md`, `task-5-report.md`, `final-fix-report.md`; where the text says "the stage's ledger folder" or names a task report, that is this folder). `mass-study.md` there is a later hold-only study of link weight against joint friction; `design-b.md` measures the full transitions for the design it proposed (subsection "Design B" below).

**The hardware these figures are for.** Every reliable figure below, apart from the "Design B" subsection, is for the low-friction joint variant, `--joint-friction 0.02`: joint Coulomb friction 0.02 x 1e-3 = 2e-5 N m per joint, against the default 1e-3 N m (`MU_JOINT` in `src/npend/params.py`). Neither value is measured. The default is a starting value from stage 1; 2e-5 N m is an unverified estimate (Claude's, from the standard bearing-friction formula) for a joint on small open ball bearings with a contactless encoder. Seals, slip rings or encoder cabling on joints 2 and 3 would raise it. 0.02 is the most favourable nonzero value tested, and the three-link result is steep in it (three links 000 to 111, `lab`, `full`, seed 0, 200 trials, references from the 0.02 library; Task 5 report):

| joint friction | 0.02 | 0.05 | 0.1 | 1.0 (default) |
|---|---|---|---|---|
| Coulomb friction per joint | 2e-5 N m | 5e-5 N m | 1e-4 N m | 1e-3 N m |
| `full` success rate | 0.875 | 0.455 | 0.135 | 0.000 |

Results, 200 trials per figure, `full` realism, joint friction 0.02 (`data/references_jf0.02`), seed 1. The Tunables were tuned on seed 0 of these same cases, so these figures are not independent of the tuning. Rates from the Task 5 report ("Fix round 1"), re-run with identical rates in the final fix wave, which added the last three columns (raw lines in `final-fix-report.md` in the stage's ledger folder). Those three columns are over the successful trials only: the hold error is each trial's worst link-angle error in the 10 s window; "cart in hold" is each trial's peak distance of the cart from the track centre in that window; "cart at end" is its distance from the centre and its speed when the trial ends.

| case | grade | rate (trials) | median settle | hold error, median / 90th pct | cart in hold, median / max | cart at end, max distance / max speed |
|---|---|---|---|---|---|---|
| 2 links 00 to 11 | mid | 0.970 (200) | 0.00 s | 1.75 / 2.40 deg | 0.065 / 0.193 m | 0.054 m / 0.151 m/s |
| 2 links 11 to 00 | mid | 1.000 (200) | 0.00 s | 0.43 / 0.88 deg | 0.044 / 0.104 m | 0.090 m / 0.002 m/s |
| 3 links 000 to 111 | lab | 0.845 (200) | 0.00 s | 2.94 / 4.18 deg | 0.102 / 0.227 m | 0.142 m / 0.310 m/s |
| 3 links 111 to 000 | lab | 1.000 (200) | 0.00 s | 0.29 / 0.44 deg | 0.013 / 0.045 m | 0.032 m / 0.002 m/s |
| 3 links 010 to 101 | lab | 0.370 (200) | 0.01 s | 2.07 / 2.85 deg | 0.073 / 0.160 m | 0.114 m / 0.054 m/s |

**Later change to the hold.** The gain that holds the target now has its own, tighter angle scale (`Q_ANGLE_HOLD = 0.01` rad against 0.05 for tracking; see [All 56 three-link transitions](#all-56-three-link-transitions)). Every other figure in this section and in "Design B" was measured before that change. The same five cases with the committed controller, same seed and trials, for the classical tracker and for the damping-estimating one (`--tracker adaptive`):

| case | grade | classical | damping-estimating | hold error, median / 90th pct (classical) | cart in hold, median / max (classical) | cart at end, max distance / max speed (classical) |
|---|---|---|---|---|---|---|
| 2 links 00 to 11 | mid | 0.970 | 0.935 | 0.79 / 1.20 deg | 0.108 / 0.363 m | 0.119 m / 0.077 m/s |
| 2 links 11 to 00 | mid | 1.000 | 1.000 | 0.25 / 0.38 deg | 0.039 / 0.106 m | 0.089 m / 0.006 m/s |
| 3 links 000 to 111 | lab | 0.865 | 0.880 | 2.48 / 3.22 deg | 0.184 / 0.369 m | 0.338 m / 0.212 m/s |
| 3 links 111 to 000 | lab | 1.000 | 1.000 | 0.27 / 0.40 deg | 0.020 / 0.062 m | 0.048 m / 0.014 m/s |
| 3 links 010 to 101 | lab | 0.370 | 0.550 | 1.44 / 2.22 deg | 0.156 / 0.337 m | 0.303 m / 0.037 m/s |

The rates barely move, the links hold closer to the target and the cart travels about twice as far. These are still the planner's stored motions; the damping-estimating tracker is a little worse on the two-link swing-up (13 plant failures against 6).

Three links 000 to 111 on the other seeds, same conditions: 0.875 on seed 0 (the tuning seed) and 0.880 on seed 7, which the tuning never saw (final fix wave; the final review measured the same 0.880).

What "held" means here. A successful three-link trial does not sit still at the target: in the successful trials of 000 to 111 (seed 1) the worst link error in the hold window has a median of 2.94 degrees and a 90th percentile of 4.18 degrees against the 5 degree band, and the cart wanders up to 0.227 m from the centre in the window (median peak 0.102 m) and ends the trial up to 0.142 m off centre and moving at up to 0.310 m/s. The tuning that raised the rate weakened the cart weights (Q_CART 0.05 to 0.2 m, Q_CART_RATE 0.5 to 2.0 m/s), and the cart now wanders about three times further: with the original Tunables the cart's peak in the hold window of successful trials was median 0.036 m, max 0.063 m, against median 0.104 m, max 0.204 m with the committed ones (000 to 111, `full`, 64 trials, seed 7, final fix wave; the final review measured the same). None of this counts against success today.

The median settle time is the time after the reference ends until the links stay within the band; it is 0.00 s in four cases (and 0.01 s in the last) because the successful trials end the reference already inside the band. At `ideal` and `nominal` the trials are deterministic, so each of those levels is one run, not 200; that run succeeds in all five cases (seed-0 ladders, Task 5 report: before the tuning for all five cases, after it for the three-link ones).

Wider look, three links 000 to 111, seed 0 (reported, not asserted; Task 5 report). `ideal` and `nominal` are one deterministic run each, `full` is 200 trials. The references for joint friction 0.05 and 0.1 come from the 0.02 library, the nearest one planned; 1.0 uses the default library:

| grade | joint friction (references) | ideal | nominal | full | median settle (full) |
|---|---|---|---|---|---|
| lab | 0.02 (0.02) | success (1 run) | success (1 run) | 0.875 (200) | 0.00 s |
| mid | 0.02 (0.02) | success (1 run) | success (1 run) | 0.200 (200) | 0.00 s |
| hobby | 0.02 (0.02) | success (1 run) | success (1 run) | 0.000 (200) | none succeeded |
| lab | 0.05 (0.02) | success (1 run) | success (1 run) | 0.455 (200) | 0.00 s |
| lab | 0.1 (0.02) | failure (1 run) | failure (1 run) | 0.135 (200) | 0.00 s |
| lab | 1.0 (1.0, default) | failure (1 run) | failure (1 run) | 0.000 (200) | none succeeded |

At joint friction 0.1 the links stay up but the nominal run holds 6.0 degrees off the target, outside the 5 degree band; `nominal+friction` and `full` reach 0.25 and 0.135, presumably the trials that draw lower friction. That 6.0 degrees depends on the friction smoothing (below): 6.14, 6.02 and 1.78 degrees at smoothing widths 1e-3, 1e-2 (the simulator's) and 1e-1 rad/s. At 1.0 no level succeeds and every trial fails as a plant failure, but when depends on the level. At `ideal`, `nominal` and `nominal+jitter` (one deterministic run each on `lab`) the run fails within 2 s after the reference ends. Of 200 trials, at `nominal+pushes` 181 fail in that window and 19 later; at `nominal+offsets` 176 and 24. At `nominal+spread` 64 fail during the reference, 135 in the window and 1 later; at `nominal+friction` 121 during the reference and 79 in the window; at `full` 129 during the reference and 71 in the window. On `mid` and `hobby` the parameter spread alone (5% and 10%) breaks the swing-up: 0.235 and 0.000 at `nominal+spread`.

Limits of these figures:

- The default joint friction (1.0) fails with this LQG tracker. Measured: on the nominal plant three links fall within 2 s after the reference ends (one deterministic run; `test_three_links_fall_at_default_joint_friction` pins it). Two links stay up but miss the band: the worst link error in the nominal hold window is 11.98 degrees with the committed Tunables and 7.01 degrees with the original ones (one deterministic run each, final fix wave); Task 3, with the original Tunables, measured a 0.11 to 0.14 rad (6 to 8 degree) cycle in a hold-only run. `test_default_joint_friction_defeats_two_links` pins only that the one `nominal` run does not succeed. Every reliable figure above uses joint friction 0.02, a different piece of hardware from the default model.
- What is established about friction, and what is not. The simulator smooths Coulomb friction as `tanh(speed / width)` with width 1e-2 rad/s. Changing the width for plant and controller model alike (final fix wave, one fresh process per width) does not change the picture: three links 000 to 111 at joint friction 0.02, `full`, the same 200 trials (seed 7) succeed at 0.860, 0.880 and 0.880 with widths 1e-3, 1e-2 and 1e-1 rad/s, with the same 23 plant failures at all three and 5, 1 and 1 band failures; two links at default friction hold 11.94, 11.98 and 12.05 degrees off on the nominal plant; three links at default friction fall at 1e-2 and 1e-1 (at 1e-3 the simulator refuses the default friction as too stiff for its integrator). The low-friction hold is mildly optimistic at the simulator's width: the nominal three-link hold error is 0.96 degrees at 1e-2 against 1.22 degrees at 1e-3. A likely mechanism, for this controller: its hold gains are designed without Coulomb friction, and the linearized closed loop with the committed hold gains (all links up, full state feedback) becomes unstable once the joints' viscous damping exceeds 1.18e-3 N m s/rad (three links `lab`; 1.17e-3 on `mid`, 1.43e-3 for two links on `mid`, 1.59e-2 for one link; the model's own viscous damping is 1e-4). Near rest the smoothed Coulomb term acts as such a damper, of slope `mu_joint / width`: 1e-1 N m s/rad at the default friction and 2e-3 at 0.02, both above that limit, so the hold cannot settle and cycles, more widely the larger the friction. At 0.02 the three-link nominal hold error (0.96 degrees) is about 16 times link 3's friction dead zone, the angle at which its gravity torque equals its joint friction (`mu_joint / (m g c)` = 0.058 degrees): the size of the cycle is a property of this controller, not of the hardware alone. Not established: that no classical controller can hold at the default friction (only LQG designs were tried, in Task 3), how a joint with true stiction behaves (the simulator has none), and what friction a real joint has.
- `full` does not randomize the actuator or timing constants. Each trial draws the link masses, lengths, centres of mass and inertias, the four friction coefficients and the encoder offsets, and adds pushes and timing jitter; the motor lag, the command delay, the force scale (`f_max`) and the encoder resolution are the grade's nominal values in plant and controller alike in every trial. The feedforward inverts the nominal motor lag and the predictor relies on the exact delay, so these figures say nothing about a mismatch in either.
- They are single transitions from rest, 200 trials each at the randomized levels. Chained transitions and starts away from rest are not measured.
- The tracker was tuned on these cases; there is no held-out set of transitions. The tuning cost the one-link case at default friction a little: one link `mid` 0 to 1, `full`, seed 0, 200 trials went from 1.000 (worst hold 4.04 degrees) to 0.975 (5 band failures, worst hold 5.68 degrees) (Task 5 report; re-measured in the final fix wave with the same figures). Its cart also wanders much further in the hold: peak distance from the centre in the hold window of successful trials median 0.220 m, max 0.372 m (of a 0.75 m half-track), against median 0.034 m, max 0.064 m with the original Tunables.
- Two three-link `lab` cases stay below 95% at `full`, and the cause differs by case. With the committed Tunables, at `nominal+spread` 000 to 111 reaches 0.895 and `nominal+friction` 1.000, so there only the parameter spread still breaks it (all 21 failures are plant failures within 2 s after the reference); 010 to 101 reaches 0.725 at `nominal+spread` and 0.380 at `nominal+friction`, so both do (nearly all failures during the reference). Slow tests keep both below the 0.95 target as strict expected failures and pin floors under their seed-0 rates (0.80 and 0.30 against 0.875 and 0.325).
- What the failures look like was found by the implementer with the original Tunables (Q_CART 0.05, Q_CART_RATE 0.5, R_FORCE 0.3), as an analysis that no test pins. In stored trajectories of 32 `nominal+spread` trials at 000 to 111, one link leaves the reference by more than 0.1 rad at about 1.5 s, where the time-varying gains peak, and goes round the other way. In the time series of one failing `nominal+friction` trial the command went to the force limit in alternating directions as that happened; that trace is one trial, not the 32. The feedback force a 0.01 rad error in one link angle asks for, as a fraction of `f_max`, peaks along the reference at 3.66 (000 to 111, link 2, 1.44 s) and 4.15 (010 to 101, link 3, 1.65 s) with the original Tunables. With the committed ones it peaks at 0.79 (link 2, 1.46 s) and 0.95 (link 3, 1.62 s): below the force limit. So for the committed controller the saturation explanation is not established, and the cause of the remaining failures is not known; the stored-trajectory analysis was not repeated after the tuning.
- The tuning tried 13 candidates (seed 0, 200 trials, the two cases above) that varied R_FORCE (0.03 to 3.0), Q_CART and Q_CART_RATE, Q_ANGLE and Q_ANGLE_RATE, and the observer noise (W_CART_RATE, W_ANGLE_RATE, W_FORCE), alone and in combination, each within a factor of 10 of its original value. The best (the committed one, Q_CART 0.2, Q_CART_RATE 2.0, R_FORCE 0.05) took the two cases from 0.600 and 0.190 to 0.875 and 0.325 (re-measured in the final fix wave: 0.600 and 0.190 with the original Tunables); none reached 0.95. Only R_FORCE was swept over a range alone, and the peak-to-hold ratio of the gains stayed about 2.5 over it. That is what was tried; whether other Tunable settings, per-grade noise values or other methods would reach 0.95 was not tested.
- `planned` references and success on the nominal plant are not evidence about a real rig.

### All 56 three-link transitions

Full account, every per-transition figure and the limits: [docs/reports/method-search/trackable-library.md](docs/reports/method-search/trackable-library.md). Three links, `lab`, joint friction 0.02, `full` realism, the 56 transitions between different configurations:

| what | transitions at 95% or above |
|---|---|
| stored motions, classical tracker (200 trials, seed 3) | 17 |
| motions chosen by an indicator from the tracker's gains (1,000 trials, seed 1) | 19 |
| motions chosen by trials (200 trials each, on the selection seed 3) | 27 |
| the same with a tracker that estimates joint damping | 33 |
| the same with a tighter hold gain | 37 |
| the same, 23 transitions done as routes through other configurations (1,000 trials, seed 1 / seed 11) | 56 / 56 |

On the two scoring seeds, which the selection never saw, the lowest transition is at 0.966 and 0.951 and the mean is 0.994 and 0.993. What each step is:

- **Motions chosen by trials.** `scripts/plan_trackable.py` plans alternatives for each transition (other windings, 2.5 and 4 s, perturbed initial guesses: 526 verified candidates). `scripts/select_by_trials.py` scores every candidate in 200 trials and keeps the best. An indicator computed from the tracker's gains, which picked a 99% motion in the earlier one-transition study, was not enough across all transitions.
- **A tracker that estimates joint damping** (`npend.control.adaptive`, `--tracker adaptive`). The motions throw the light last link fast, and a plant whose joint damping is half or twice nominal (the range `full` draws from) leaves the reference early. The Kalman filter gets one more state per joint, the log of its damping relative to nominal, and the feedback gets a term in that estimate. Same encoder readings, nothing else.
- **A tighter hold.** Targets with the last link up used most of the 5 degree band while holding. The gain that holds the target now uses an angle scale of 0.01 rad (hold-only at 011: 0.760 to 0.980 of 200 trials). The cart travels further for it.
- **Routes** (`npend.planner.route`, `scripts/score_routes.py`). A transition whose best direct motion is unreliable is done as a chain of reliable ones, joined into one reference with 0.5 s at rest at each waypoint: 101 to 111 (best direct motion 0.19) becomes 101 to 000 to 111 (0.995). 20 routes have two legs and 3 have three; the longest takes 10 s.

    ./dev python scripts/score_routes.py --n 3 --grade lab --joint-friction 0.02 --library-root data/references_jf0.02_selected_adaptive --tracker adaptive --trials 1000 --seed 1 --out out/score_routes_s1.jsonl

**Chained runs** (`scripts/score_chains.py`): 24 random sequences of 20 transitions, 50 rigs each, every transition starting from the plant state the last one ended in. On seed 1, 22,968 of 23,073 attempted transitions succeed (0.9954), all 56 transitions are at 0.953 or above inside chains and 1,095 of 1,200 rigs finish all 20; on seed 11, 22,600 of 22,729 (0.9943), 0.961 or above, and 1,071 of 1,200. The rate does not fall along the chain.

Limits, beyond those of the section above: a route passes through other configurations and takes up to 10 s, and whether that counts as the transition is the project owner's decision (without routes, 37 of 56 direct motions reach 95% on the selection seed). The cart is not judged and travels up to 0.92 m from the centre of a 1 m half-track during the hold; a cart criterion would lower the rates by an unmeasured amount. Seed 1 was also used to choose the hold scale; seed 11 was used for nothing else. Only this variant and grade were done. None of the four steps is a new method.

### Design B: a heavier last link

Design B is a second hardware variant: ordinary joints at 0.3 times the default joint friction (3e-4 N m per joint) with a 0.3 kg point mass at the far end of the last link (`DESIGN_B` in `src/npend/params.py`, `--joint-friction 0.3 --last-tip-mass 0.3` on the scripts, references in `data/references_jf0.3_tip0.3`). The tip mass and the friction value are design choices from a simulation study (the hold-only `mass-study.md`), not measured hardware. Its planning is partial: one and two links are planned on every grade, three links on `lab` for 51 of 56 transitions (and the 8 holds), three links on `mid` for 000 to 111 only, three links on `hobby` for nothing (one attempt at 000 to 111 was stopped unfinished).

Measured with the committed controller, no Tunable changed, three links `lab`, `full`, 200 trials per figure:

| case | design B, seed 1 / seed 7 | low-friction variant, seed 1 / seed 7 |
|---|---|---|
| 000 to 111 | 0.185 / 0.170 | 0.845 / 0.880 |
| 111 to 000 | 0.965 / 0.985 | 1.000 / not measured |
| 010 to 101 | 0.995 / 0.995 | 0.370 / not measured |

On `mid`, 000 to 111 reaches 0.095 (`full`, 200 trials, seed 1), against 0.200 for the low-friction variant (seed 0). All three `lab` transitions succeed on the nominal plant (one deterministic run each). Neither variant is simply better: design B is far worse on 000 to 111, where the parameter spread (0.375) and the pushes (0.540) each break it on their own (single-effect levels, seed 1), and far better on 010 to 101. Why is not established, and the references for the two variants are different planned motions, so the comparison mixes the rig with the motion. Design, planning, single-effect levels, cart statistics, raw lines and what is not established: `docs/reports/stage-3a/design-b.md`.

## Learned controller: PPO and TQC baselines

Full account: [docs/reports/method-search/ppo-baseline.md](docs/reports/method-search/ppo-baseline.md). This is the comparison number for the search for a method that needs fewer samples, not a tuned result.

    ./dev python scripts/train_ppo.py --n 3 --grade lab --joint-friction 0.02 --library-root data/references_jf0.02_selected_adaptive --start 000 --target 111 --iterations 1500 --out out/ppo/n3_000_111
    ./dev python scripts/score_policy.py --run out/ppo/n3_000_111 --iteration 1500 --trials 1000 --seed 11
    ./dev python scripts/demo_policy.py --run out/ppo/n3_000_111 --iteration 1500

`npend.rl` trains one network per transition with PPO on 4,096 simulated rigs at once, each with its own `full`-realism hardware draw. The network sees encoder-reading errors against the reference over the last three steps, its last two actions and the reference; every 5 ms it outputs a correction that is added to the reference force. It is scored with the trackers' own trials. Training on the GPU takes about 25 minutes for 273 hours of simulated plant time.

- Three links, 000 to 111, `lab`, joint friction 0.02: the first evaluation (200 trials) at 0.95 or above comes after 182, 218 and 273 plant hours with three training seeds and not within 273 with a fourth; in three of the four runs the rate swings between evaluations late in training (from above 0.8 to 0 and back). The first seed's final policy scores 0.991 and 0.986 of 1,000 trials on two fresh seeds. The damping-estimating tracker scores 0.995 on the same reference with no training.
- One link, `mid`, 0 to 1: 1.000 of 200 trials after 9 plant hours.
- Three links, 101 to 111: the direct motion (which the classical trackers follow in 0.19 of trials) is not learned at all in 273 plant hours, even on the nominal plant. The route 101 to 000 to 111 (classical: 0.995) starts to be learned late, 0.235 of 200 trials at 255 hours, and is not at the bar by 273. Routes make the model-based tracker reliable; they do not make learning cheap.
- **TQC, the off-policy baseline** (`scripts/train_tqc.py`, same task and scoring): first at 0.95 or above after 12, 8 and 6 plant hours in three runs, 15 to 30 times less than PPO; one final policy scores 0.980 of 1,000 trials on a fresh seed. Every run drops below 0.9 again at some later evaluation.
- **Probe: a learned correction on top of the damping-estimating tracker** ([probes.md](docs/reports/method-search/probes.md), criteria written before the run). On the direct motion 100 to 111, which the tracker alone follows in 0.587 of 1,000 trials, the corrected tracker scores 0.89 after 10 and 20 plant hours and is at 0.88 after 4, where TQC from scratch is at 0.17. It does not reach the bar. Two more seeds agree (0.70 to 0.92 from 4 hours on); one seed of three dips below the tracker at 2 hours.
- **Probe: learned control at the default joint friction**, where the model-based tracker scores 0. TQC from scratch and as a correction on the tracker both score 0.000 at every evaluation up to 20 plant hours (one seed each). The low-friction joints stay a requirement as far as this project knows.
- **Probe: why the correction stalls.** Showing the policy every drawn parameter of the rig gives 0.60 to 0.81, no better than without; letting the correction use the whole force range gives 0.000 for 10 to 12 plant hours and 0.72 at 20. The limit is the learner or the motion, not information or authority.
- **Probe: calibration as an oracle** (`scripts/score_calibrated.py`). The classical tracker designed for each trial's true physical parameters, reference unchanged, three-link swing-up: `mid` 0.333 against 0.267 with the nominal design, `hobby` 0.000 against 0.000 (120 trials). With the motion also planned again for each rig (`--replan`, 60 trials): `mid` 1.000 against 0.333, `hobby` 0.467 against 0.000. The motion, not the tracker, is what has to fit the rig.
- Not established: more seeds, other transitions, one network for all transitions, any tuning of either recipe.

## Known limits of the model

- Coulomb friction is smoothed with `tanh`, so there is no true stiction: a cart pushed with a force below `mu_cart` creeps instead of staying put.
- A push on a link is a pure torque on that link's absolute angle, with no reaction on the cart.
- The speed-dependent force limit is applied to the command before the motor lag, so the applied force can briefly exceed the limit (by a few percent of `f_max`). Above `v_max` the motor stops pushing but does not brake, so swinging links can carry the cart past `v_max`.
- Link flex, belt stretch, backlash and cable drag are not modelled.
- Planner: "not found" is not proof that a transition is impossible. IPOPT is a local solver; failed transitions report the smallest relaxation of each limit that was found to work. Those factors come from unpolished, unverified search-grade solves, so they are estimates of an upper bound.
- Planner: references are searched with a wider friction smoothing than the simulator and then polished at the simulator's widths.
- Planner: the full open-loop replay of a reference drifts off for almost every multi-link reference, whatever the target, including those that end with every link down, because the motion passes through unstable configurations. That is expected, and it is why verification uses 0.1 s windows restarted from the reference.
- Planner: `planned` is checked against the idealized simulator at nominal parameters only (no motor lag, delay, noise or parameter spread). It is not evidence that a controller can track the reference.

## Conventions

- Coordinates: `q = [x, theta_1 ... theta_n]`. `x` is the cart position in metres, zero at the track centre. `theta_i` is the absolute angle of link i from upright in radians, positive toward +x. A link's far joint is at `(l sin(theta), l cos(theta))` from its near joint, y up.
- State: `x = concat(q, qdot)`, shape `(2n+2,)`.
- Equation of motion: `M(q) qddot + bias(q, qdot) = [f_cart, 0, ..., 0] + friction(qdot) + tau_ext`.
- Physics step 2.5e-4 s, RK4, inputs held constant across a step. Gravity 9.81. All arithmetic is float64.
- A controller sees only encoder readings (cart position and relative joint angles, quantized), never velocities, true state or true parameters.
