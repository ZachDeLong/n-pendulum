# Probes for the method search

Short experiments, each aimed at one doubt, run to inform the choice of method, not to be the method. Each entry is written in two parts: the doubt, prediction and drop criterion before the run, and the result after it. Baselines they are compared with: [ppo-baseline.md](ppo-baseline.md).

## Probe 1: a learned correction on top of the damping-estimating tracker

Written 2026-12-07, before any run.

**Where it comes from.** Measured: plain PPO spends its first 90 to 160 plant hours at zero trial success, finding stabilizing feedback that the model-based tracker computes from the model. Literature: learning a correction to a model-based controller cuts samples about tenfold in other domains, and no use on a multi-link cart pendulum was found (vault note "Sample-efficient learning for multi-link pendulums").

**Setup.** `npend.rl.residual_env`: the tracker of `npend.control.adaptive` runs every control tick; the policy adds `0.3 f_max * action` to its command every 10 ticks and sees the reading error, the tracker's state-error and damping estimates and the reference. Episodes start at rest like a trial. Learner: TQC as in the baseline (`scripts/train_tqc.py --base adaptive`), nothing tuned. With a zero action the environment is the tracker alone (a test pins that its trials are identical).

**Case.** Three links, `lab`, joint friction 0.02, the direct motion 100->111 from the trial-selected library: the tracker alone follows it in 0.600 of 200 trials on the selection seed, and the 56-transition result avoids it by routing through 000. A learner that makes this motion reliable would make a route unnecessary. The tracker alone is first measured on the evaluation seed (200 trials, seed 1) for the comparison.

**The doubt.** Does starting from the tracker remove the learner's dead time, and can the learner then fix what the tracker cannot?

**Predictions.**
1. No dead time: at every evaluation the policy's rate is at least the tracker's own minus 0.05 (the correction starts near zero and should not break the tracker).
2. Within 20 plant hours the rate is at least 0.10 above the tracker alone.

**Drop criterion.** If prediction 1 fails at two or more evaluations (learning breaks the tracker), or prediction 2 fails (no gain of 0.10 within 20 plant hours), this form of the idea (a small additive correction learned with a standard off-policy learner, untuned) is dropped as the route to fewer samples. A failure would not rule out other ways of using the model (seeding the policy with the tracker's gains, or learning the tracker's parameters).

**Result** (2026-12-07, one training seed each; 200 trials on seed 1 at each evaluation).

The tracker alone: 0.620 of 200 trials on seed 1, 0.587 of 1,000 on seed 11.

| plant hours | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| correction on the tracker (`--base adaptive`) | 0.255 | 0.880 | 0.860 | 0.795 | 0.915 | 0.800 | 0.835 | 0.835 | 0.825 | 0.890 |
| control: TQC on the bare reference, same motion | 0.000 | 0.165 | 0.545 | 0.300 | 0.465 | 0.295 | 0.670 | 0.575 | 0.690 | 0.745 |

On a fresh seed (11) at 1,000 trials the corrected tracker scores 0.895 with the 10-hour policy and 0.887 with the 20-hour one, against 0.587 for the tracker alone.

- Prediction 1 fails once: at 2 hours the policy is at 0.255, far below the tracker's 0.62, so early learning does break the tracker (the untrained policy's exploration noise is added to its command, and the first updates make it worse before better). It holds at the other nine evaluations. The criterion needed two failures, so the idea is not dropped on this count, but "no dead time" is wrong as stated: there is a short dip, about 2 plant hours here.
- Prediction 2 holds: from 4 hours on the rate is 0.18 to 0.30 above the tracker alone.
- The idea survives its drop criterion. What the probe shows beyond it: at 4 plant hours the corrected tracker is at 0.880 where learning from scratch is at 0.165, and the from-scratch learner has not caught up by 20 hours (0.745). What it does not show: reaching the 0.95 bar. The corrected tracker levels off between 0.80 and 0.92 and its failures are still mostly during the motion, so on this motion the route through all-down (0.991 with no training) is still better than the learned correction.
- Not established: more than one seed; any other motion; whether the plateau comes from the correction's limit (0.3 of the force limit), from what the policy sees, or from the learner's instability, which the baseline shows too; whether seeding the policy with the tracker's gains would avoid the early dip.

**Two more training seeds of each** (added the same day):

| plant hours | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| correction on the tracker, seed 1 | 0.725 | 0.815 | 0.700 | 0.765 | 0.795 | 0.770 | 0.735 | 0.785 | 0.715 | 0.910 |
| correction on the tracker, seed 2 | 0.605 | 0.880 | 0.785 | 0.820 | 0.855 | 0.900 | 0.900 | 0.875 | 0.805 | 0.835 |
| from scratch, seed 1 | 0.000 | 0.340 | 0.425 | 0.335 | 0.600 | 0.665 | 0.595 | 0.790 | 0.855 | 0.655 |
| from scratch, seed 2 | 0.000 | 0.010 | 0.070 | 0.250 | 0.550 | 0.485 | 0.470 | 0.670 | 0.605 | 0.480 |

Over the three seeds: the corrected tracker is above the tracker alone (0.62) at every evaluation from 4 hours on, between 0.70 and 0.92, and above the from-scratch learner at 28 of the 30 evaluations (both exceptions are seed 1, at 16 and 18 hours). The dip below the tracker at 2 hours happens in one seed of three. No run of either kind reaches 0.95 in 20 hours. So the first result holds: starting from the tracker gives most of its gain within 4 plant hours, and then stops improving well short of the bar.

## Probe 2: can a learned controller work at the default joint friction, where the model-based tracker fails?

Written 2026-12-07, before any run.

**Where it comes from.** Every reliable three-link result in this project is for the low-friction joint variant (2e-5 N m, an unverified estimate, 0.02 times the default). At the default joint friction (1e-3 N m) no linear hold that was tried keeps three links up: the nominal plant falls within 2 s after the reference, and `full` succeeds in 0.000 of trials. That assumption about the bearings is the largest hardware assumption behind the feasibility result. Friction of this size is a nonlinear effect, which is where a learned controller could do something a linear design cannot. In simulation the model-based pipeline already needs no training samples on the low-friction variant, so this is also the place where learning would add capability and not only match it.

**Setup.** Three links, `lab`, joint friction 1.0 (default), the stored reference 000->111 of `data/references`, `full` realism, TQC as in the baseline, 20 plant hours each, 200 trials on seed 1 every 2 hours:
- (a) from scratch on the bare reference (`scripts/train_tqc.py --joint-friction 1`);
- (b) a correction on the damping-estimating tracker (`--base adaptive`), which alone scores 0 here.

**The doubt.** Is the low-friction requirement a property of the rig, or of the linear controller?

**Predictions.** Uncertain, which is why it is worth an hour and a half. (a) reaches at least 0.5 within 20 hours: the hold needs to stay inside 5 degrees against stick-slip, which a policy that dithers the cart could do. (b) stays near 0: a correction of 0.3 of the force limit on a tracker that falls is unlikely to be enough.

**Drop criterion.** If neither run reaches 0.2 at any evaluation, the idea that a standard learned controller removes the low-friction requirement at this budget is dropped, and the requirement stays a property of the rig as far as this project knows. If (a) passes 0.5, the next step is more seeds and the other transitions at default friction, since that would change what hardware the project needs.

**Result** (2026-12-07, one training seed each). Both runs score 0.000 of 200 trials at all ten evaluations, 2 to 20 plant hours.

- (a) From scratch: every trial ends in a plant failure, 110 to 177 of 200 during the reference and nearly all the rest within 2 s after it; at most 14 trials get as far as the hold window before failing. The training reward stays at 0.76 to 0.85 without a trend.
- (b) Correction on the tracker: the same, with more of the failures just after the reference (102 to 166 of 200), which is where the tracker alone falls.
- Prediction (a) was wrong and prediction (b) was right. The drop criterion is met: neither run reaches 0.2 at any evaluation, so the idea that a standard learned controller removes the low-friction requirement at this budget is dropped. As far as this project knows, the requirement is a property of the rig, not only of the linear controller.
- Limits of that conclusion: one seed, 20 plant hours, one transition (the swing-up, with a reference planned for the default friction), the reward and observations of the baseline. On the low-friction variant the same learner needed 6 to 12 hours, so the budget was not short by its own standard. It does not show that no controller can do it: a hold-only task, a longer budget, or a reward that tolerates a small limit cycle were not tried.

## Probe 3: why does the correction on the tracker stall near 0.9?

Written 2026-12-07, before any run.

**Where it comes from.** Probe 1: over three seeds the corrected tracker reaches 0.70 to 0.92 on the direct motion 100->111 within 4 plant hours and then stops improving; its failures are still during the motion. Which of the possible limits it is decides what a method built on this would need.

**Three explanations, one run each** (same case, learner, budget and scoring as probe 1, one seed):
- (a) **It does not know the hardware.** `--privileged`: the policy also sees every drawn parameter of the episode's rig (masses, lengths, friction, encoder offsets). No rig has this; it is a ceiling. Beforehand, on the CPU: the `known` tracker (the model-based tracker given the true joint damping, no learning) on the same motion.
- (b) **It lacks authority.** `--act-scale 1`: the correction may use the whole force range, not 0.3 of it.
- (c) Both together.

**Predictions.** (a) is the likely limit: the model-based failures on this variant were traced to the damping draw, and the tracker's own damping estimate comes too late in a 4 s motion. So (a) should reach 0.95 or above within 20 hours and (b) should not beat probe 1.

**What each outcome means.** If (a) or (c) reaches 0.95 at two or more evaluations and (b) does not: the limit is information, and the direction is identifying the hardware (before or during the motion), learned or model-based. If (b) alone gets there: the limit is authority and the method is the plain correction with a wider range. If none does: the limit is the learner or the motion itself (some rigs in the spread may not be able to follow this motion at all), and for such motions routes remain the answer; the correction idea is then kept only as a way to start learning from the tracker's level, not as a way to reach the bar.

**Result** (2026-12-07, one training seed each; 200 trials on seed 1 at each evaluation).

The model-based trackers on this motion, no learning, 1,000 trials on seed 11 (200 on seed 1): classical 0.515 (0.490), damping-estimating 0.587 (0.620), given the true joint damping (`known`) 0.670 (0.680).

| plant hours | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| probe 1 for comparison (three seeds, range) | 0.26-0.73 | 0.82-0.88 | 0.70-0.86 | 0.77-0.82 | 0.80-0.92 | 0.77-0.90 | 0.74-0.90 | 0.79-0.88 | 0.72-0.83 | 0.84-0.91 |
| (a) sees the drawn hardware | 0.070 | 0.685 | 0.805 | 0.600 | 0.765 | 0.620 | 0.670 | 0.600 | 0.630 | 0.600 |
| (b) full force range | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.030 | 0.055 | 0.580 | 0.265 | 0.720 |
| (c) both | 0.000 | 0.000 | 0.000 | 0.000 | 0.015 | 0.020 | 0.150 | 0.085 | 0.170 | 0.170 |

- No variant reaches 0.95 at any evaluation, and none beats probe 1. The prediction that information was the limit was wrong: the policy that sees every drawn parameter does worse than the one that does not (0.60 to 0.81 against 0.70 to 0.92), and the model-based tracker given the true damping reaches only 0.67.
- A wider correction is worse, not better: with the whole force range the learner first destroys the tracker's performance (0.000 for 10 to 12 plant hours) and has only partly recovered by 20. The small range is what made probe 1 start from the tracker's level.
- By what was written beforehand, this is the third outcome: the limit is the learner or the motion, not information or authority. For motions like this one, routes remain the answer (100->000->111: 0.991 with no training), and the correction on the tracker is kept only as a way to start learning from the tracker's level, not as a way to reach the bar.
- Not established: whether some rigs in the spread cannot follow this motion at all (a per-trial analysis of which draws fail under every controller was not made); more than one seed per variant; why seeing the hardware hurts (more inputs for the same learner and budget is one plain possibility).

## Probe 4: would knowing the rig's constants make cheaper hardware work?

Written 2026-12-07, before any run.

**Where it comes from.** Three links work on `lab` hardware (parts within 2% of nominal) and fail the swing-up on `mid` (5%; 0.200 of 200 trials) and `hobby` (10%; 0.000). The earlier single-effect ladders say parameter spread is what breaks the tracker. Masses, lengths and friction of a built rig are constants that can be measured, so the spread may be a calibration problem and not a hardware limit. The grades also differ in control rate, delay, encoder resolution and jitter, which calibration cannot change. This probe separates the two before any identification method is built.

**Setup.** `scripts/score_calibrated.py`: three links, joint friction 0.02, the stored reference 000->111 of each grade, `full` realism, the classical tracker with its gains, filter and internal model designed for each trial's true physical parameters (masses, lengths, centres of mass, inertias, friction coefficients). The reference is unchanged: it is still the motion planned for the nominal rig. Encoder offsets are not given. 120 trials on seed 1 per grade, against the same trials with the nominal design. This is an oracle: it measures what perfect calibration of the tracker would be worth, not a method.

**Predictions.** `mid` rises from about 0.2 to 0.8 or more. `hobby` rises from 0 to at least 0.3; its 12-bit encoders, 500 Hz rate and 4 ms delay may still be too coarse.

**Drop criterion.** If `mid` stays below 0.5 with the true-parameter design, calibrating the tracker alone does not make mid-grade hardware work. One more tier would then be tested on about 20 rigs, replanning the motion for the rig as well, before the calibration direction is dropped. If `mid` passes 0.8, the direction is worth building: identify the constants from a short free swing and design for them.

**Result** (2026-12-07; 120 trials on seed 1 per grade, all failures are plant failures).

| grade | designed for the nominal parameters | designed for the trial's true parameters |
|---|---|---|
| `mid` | 0.267 | 0.333 |
| `hobby` | 0.000 | 0.000 |

- Both predictions were wrong. Knowing every physical constant of the rig moves `mid` by 0.07 (8 trials of 120, within what 120 trials can resolve) and `hobby` not at all.
- The drop criterion's first condition is met: calibrating the tracker alone does not make mid-grade hardware work. So on these grades the tracker's ignorance of the constants is not what fails; what remains is the reference, which is still the motion planned for the nominal rig and so is not a motion of the drawn rig, and the grade's own limits (rate, delay, encoder resolution, jitter).
- The second tier named beforehand, replanning the motion for each rig, has not been run. It is the test that would decide the calibration direction; until then the direction is neither kept nor dropped.

**Second tier, written before its run.** `scripts/score_calibrated.py --replan`: as above, and the motion is also planned again for each rig's true parameters (the stored motion's solve repeated for the rig's model, warm-started from the stored motion, then verified against that model), so the reference is a motion of the rig the trial draws. The first 60 of the same 120 trials per grade. A rig whose replanning fails or does not verify counts as a failed trial and is reported separately.

Prediction: `mid` reaches 0.6 or more. Given the record of the predictions above, low confidence.

Drop criterion: if `mid` stays below 0.5, the calibration direction is dropped for making cheaper hardware work: with the rig's constants known to both the planner and the tracker, what remains on `mid` is its electronics (1 kHz, 16-bit encoders, delay) and the pushes. If it passes 0.8, calibration is worth building as a method: identify the constants from a short free swing, then plan and design for them.

**Second-tier result** (2026-12-07; the first 60 of the same trials per grade).

| grade | nominal motion and design | tracker designed for the rig (first tier, 120 trials) | motion planned and tracker designed for the rig |
|---|---|---|---|
| `mid` | 0.333 (20 of 60) | 0.333 | 1.000 (60 of 60) |
| `hobby` | 0.000 | 0.000 | 0.467 (28 of 60) |

- On `mid` every one of the 60 replanned motions verified and every trial succeeded (worst hold error 4.82 degrees, median 2.58; track use at most 0.70). The prediction (0.6 or more) held, and the result passes the 0.8 line: by the criterion written beforehand, calibration is worth building as a method.
- On `hobby`, 12 of the 60 replanned motions did not verify against their own rig (counted as failures); of the 48 that did, 28 succeeded, with 16 plant failures and 4 band failures. From 0.000 that is a large change, and not enough.
- Together with the first tier this locates the problem exactly: the tracker can be designed for the wrong rig or the right one and it makes little difference, but the motion has to be one the rig can actually do. A reference planned for nominal parameters is not a motion of a rig whose parts are 5% off, and its feedforward force is wrong all the way through.
- What this is not: a method. The rig's constants were given, exactly. A real version has to identify them, from a free swing or a short excitation, to some accuracy that has not been measured here, and the replanning took 1 to 3 seconds per rig warm-started from the stored motion. Not established: other transitions, more than 60 trials, how accurate the identification has to be, the same test on `lab` (where it might remove the need for trial-selected motions and routes), and whether the remaining `hobby` failures are its electronics or its replanning.

## Probe 5: can four links be held at all?

Written 2026-12-07, before any run. The owner chose four links as the next direction the same day.

**Where it comes from.** The only four-link result found in the literature is swing-up and balance (2025); nothing was found on moving between all 16 equilibria. Before a planner or any learning is extended to four links, the cheapest question is whether this project's hold works there, because for three links the hold decided what hardware was needed.

**Setup.** The simulator and tracker are general in the number of links; only the parameter table stopped at three. A fourth link is added by continuing the pattern (0.15 m rod, no end mass, so 15 g; the third link now carries a joint's 50 g and weighs 70 g). That fourth link is a starting value chosen here, not a design. `scripts/score_hold.py`: for each of the 16 configurations, trials that start at rest in it and must hold it (2 s plus the 10 s window, 5 degree band), `lab` grade, joint friction 0.02, classical tracker with the committed gains, on the nominal plant (one run) and under `full` realism (200 trials, seed 1).

**Predictions.** The nominal plant holds all 16. Under `full`, all-up (1111) holds in at least 0.8 of trials; the configurations with the light last link up above a hanging link are the weakest, as 011 was for three links.

**Drop criterion.** If all-up fails on the nominal plant, or holds in fewer than 0.5 of `full` trials and one bounded pass over the hold's angle scale does not bring it above 0.8, the four-link direction stops here with that answer: the limit would be this rig design, and the next question would be a different fourth link, which is the project owner's call. If it passes, the next step is planning: do the 240 transitions have motions within the limits.

**Result** (2026-12-07; classical tracker, 200 trials on seed 1 at `full`, one run on the nominal plant).

| last link | configurations | nominal plant | `full` |
|---|---|---|---|
| down | 0000, 0010, 0100, 0110, 1000, 1010, 1100, 1110 | all hold | 1.000 for seven, 0.985 for 0110 |
| up | 0001, 0011, 0101, 0111, 1001, 1011, 1101, 1111 | all hold, 1.8 to 4.9 degrees off for the seven that are not all-up | 0.280, 0.070, 0.220, 0.015, 0.375, 0.090, 0.335, 0.045 |

- The first prediction held (the nominal plant holds all 16) and the second did not: all-up holds in 0.045 of `full` trials, not 0.8. Every configuration with the last link up fails and every one with it down holds. The pattern is as predicted, the size is not.
- The bounded pass over the hold's angle scale does not help: all-up scores 0.040, 0.040 and 0.030 at scales 0.005, 0.003 and 0.02 (committed: 0.01).
- Which effect breaks it, all-up, one effect at a time on the nominal plant: the pushes alone leave 0.140 (111 plant failures); encoder offsets alone 0.745; parameter spread and friction draws alone 1.000, but those two say little, because without a disturbance the plant sits exactly on the equilibrium. So the four-link all-up hold does not recover from the pushes that three links shrug off (a 20 ms push of up to 5% of the force limit on the cart, or 5% of a link's gravity torque on a joint, every 2 s on average).
- Joint friction is part of it and not all: at joint friction 0 and 0.005, all-up holds in 0.205 and 0.225.
- A weight at the end of the last link is not a fix: all-up scores 0.235, 0.185, 0.120 and 0.055 with 20, 50, 100 and 300 g, against 0.045 with none. A small weight helps 0001 much more (0.280 to 0.815 with 20 g).
- **The drop criterion is met.** With this rig design and this tracker, four links cannot be held with the last link up under the project's disturbances, so the four-link direction stops at its first step with that answer. What would reopen it is a decision that is the project owner's: a different fourth link or link proportions, smaller pushes, or a hold controller of another kind. Only one family of linear hold designs was tried, as for the default-friction finding on three links.

## Probe 6: identify the rig from a 10-second calibration run, then plan for it

Written 2026-12-07, before the scoring run (after a first look at the fit on three rigs, which is reported below as such).

**Where it comes from.** Probe 4's oracle: with a rig's constants given exactly, planning the motion for that rig makes `mid` hardware work (60 of 60 against 20 of 60). The constants were handed over. This probe replaces the oracle with something a rig could do.

**Setup.** `npend.control.identify`: the rig starts with its links hanging at rest; the cart follows a sum of four sines (0.4 to 1.9 Hz, 30% of the track half-length) under a plain position loop for 10 s, with pushes, encoder quantization and unknown encoder offsets as in `full`. Only encoder readings and the commands sent are recorded. The simulator's physical parameters are then fitted to that record: 0.25 s windows simulated open loop from the recorded state, mismatch at the encoders minimized over 21 multipliers on the nominal values, a weak prior at nominal, windows hit by a push dropped. Then, as in probe 4's second tier, the motion is planned again and the tracker designed for the fitted rig, and the usual trial is run on the true rig (`scripts/score_calibrated.py --identify 10`). The same first 60 trials per grade as probe 4. Samples used per rig: 10 s of calibration, no training.

**First look, before this was written** (three `mid` rigs): the fit brings the mean squared mismatch from 250 to 700 down to 0.02 to 0.03; masses, the first two lengths, centres of mass and viscous friction come out within about 1% (logs within 0.01), the last link's length and the inertias are not identifiable from this data and stay at nominal, joint Coulomb friction is rough. The calibration is violent: the last link spins through many turns.

**Predictions.** `mid`: at least 0.8 (the oracle gave 1.000; the unidentified inertias and last length are the risk). `hobby`: at least 0.3 (the oracle gave 0.467 and its 12-bit encoders make the fit worse).

**Drop criterion.** If `mid` is below 0.5, identification as built is not accurate enough; the next step would be to measure how much error the plan tolerates by perturbing the oracle, before trying a better experiment. If `mid` is at 0.8 or above, this is a working method for that grade: 10 s of data per rig against the learned baseline's 6 to 12 hours on `lab` (a TQC run on `mid` is started alongside for a like-for-like figure).

**Result** (2026-12-07; three-link swing-up 000->111, joint friction 0.02, the first 60 trials of seed 1 per grade).

| grade | nominal motion and design | constants given exactly (probe 4) | constants identified from 10 s of calibration | TQC trained on this grade |
|---|---|---|---|---|
| `mid` | 0.333 (20 of 60) | 1.000 (60 of 60) | 1.000 (60 of 60) | 0.000 at every evaluation to 30 plant hours |
| `hobby` | 0.000 | 0.467 (28 of 60) | 0.433 (26 of 60) | not run |

- Both predictions held. On `mid`, identifying the rig from 10 seconds of encoder data does as well as being told its constants: every replanned motion verified against its fitted model and every trial succeeded (worst hold error 4.98 degrees, median 2.84; track use at most 0.70). On `hobby` it matches the oracle too (26 against 28 of 60; 14 replanned motions did not verify), so what is left there is not the identification.
- What the fit recovers on `mid`, as root-mean-square error of the log multipliers over the 60 rigs: cart mass and the first two lengths under 0.001; link masses, centres of mass and cart friction 0.003 to 0.009; the last joint's viscous damping 0.003. What it does not: the last link's length (0.031, the size of the spread itself) and the inertias (0.026) stay at nominal, the first joint's viscous damping is rough (0.13) and joint Coulomb friction is not identified at all (0.24 to 0.62). The plan works regardless, so those are not what the swing-up depends on.
- The learned baseline on the same grade: TQC, 30 plant hours, 0.000 of 200 trials at all fifteen evaluations (one seed). On `lab` it needed 6 to 12 hours; on `mid`, where the parts vary by 5%, it has not started to work in 30.
- **By the criterion written beforehand this is a working method for `mid`**: 10 seconds of data per rig and no training, against a standard learner that fails with 30 hours. It uses only what a rig has (encoder readings and its own commands). It is the first positive result of the method search.
- What it is not, yet. One transition, 60 trials, one seed. The ingredients are standard (identify a model, then optimize a trajectory for it and design a tracker around it); what may be worth reporting is the measured gap on this problem and the finding from probe 4 that the motion, not the tracker, is what has to fit the rig. No literature check has been made for this result. The calibration run is violent (the last link spins through many turns) and was not designed, only made to work. The fit takes about a minute per rig and the replanning a few seconds. Not tried: the other 55 transitions, routes and chains, `lab` (where it might make trial-selected motions and routes unnecessary), the default joint friction, four links, shorter calibration, and a real rig, where the model's form is itself uncertain.

**Confirmation runs** (added the same day; `mid`, joint friction 0.02, 10 s of calibration, 60 trials each, the planner's stored motions and the classical tracker, no trial selection and no routes):

| transition | seed | nominal plan | identified, then planned |
|---|---|---|---|
| 000->111 | 1 | 20 of 60 | 60 of 60 |
| 000->111 | 11 | 10 of 60 | 59 of 60 (one band failure) |
| 010->101 | 1 | 31 of 60 | 60 of 60 |
| 000->011 | 1 | 1 of 60 | 59 of 60 (one band failure) |
| 111->000 | 1 | 57 of 60 | 60 of 60 |
| 101->111 | 1 | 0 of 60 | 59 of 60 (one replanned motion did not verify) |

- Over the six runs: 357 of 360 (0.992). The result is not specific to the swing-up or to seed 1.
- 101->111 is the direct motion that on `lab` hardware the trackers followed in 0.19 of trials at best, and that the 56-transition result does through all-down. Here it is followed directly in 59 of 60, on worse hardware, with the planner's cheapest motion. So the hard motions were hard for the same reason as the rest: the motion was planned for a rig that was not the rig. This suggests trial-selected motions, the damping-estimating tracker and routes were all compensating for that one thing; it has not been tested on all 56 transitions or on `lab`.
- A second TQC seed trained on `mid` also scores 0.000 at every evaluation to 30 plant hours.
- Literature check (vault note "Identify-then-plan for multi-link pendulums"): the pipeline is standard practice on hardware; what was not found reported is this three-way comparison under one parameter spread on a multi-link cart pendulum, and the finding that the motion, not the tracker, has to fit the rig. Three primary papers could not be opened.

## Probe 7: identify, then plan, on all 56 transitions

Written 2026-12-07, before the run.

**The doubt.** Five transitions on `mid` pass with the planner's cheapest motions once the rig is identified, including one that needed a route on `lab`. Does that hold for all 56, so that identification replaces trial-selected motions, the damping-estimating tracker and routes, on hardware a grade worse than they needed?

**Setup.** Three links, `mid`, joint friction 0.02, every transition between different configurations, the stored motion of `data/references_jf0.02`, the classical tracker, 10 s of calibration per rig (each rig is identified once and its fit reused for every transition, `--fits-from`), the first 60 trials of seed 1, from rest. A transition passes at 57 of 60 or more (0.95).

**Prediction.** At least 50 of the 56 pass. The ones most at risk are those into 011, whose hold was the weakest on `lab`; the hold gain is unchanged here.

**Drop criterion.** If fewer than 40 pass, identification does not replace selection and routes, and the two would have to be combined. If 50 or more pass, the next steps are chains and the same test on `lab`, and the method is the project's main result.

**Result** (2026-12-07; 60 trials per transition, 3,360 in all).

- **54 of the 56 transitions pass** (57 of 60 or more), and 3,323 of the 3,360 trials succeed (0.989). With the nominal plan on the same trials, 8 of the 56 pass and 0.417 of trials succeed. The prediction (at least 50) held.
- The two that do not pass both end at 011: 001->011 at 42 of 60 (18 plant failures) and 101->011 at 54 of 60 (6 replanned motions did not verify against their own fitted rig, counted as failures). The other five transitions into 011 pass at 57 to 59.
- Of the 37 failed trials, 18 are plant failures (all in 001->011), 5 are band failures and 14 are motions whose replanning did not verify.
- This used the planner's cheapest stored motion for every transition, the first tracker with its committed gains, no trial selection, no damping estimator and no routes, on hardware one grade below what those three were needed for. On `lab` the same stored motions with the same tracker passed 17 of 56.

Successes of 60, identified then planned, with the nominal plan's successes in brackets:

| from \ to | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
|---|---|---|---|---|---|---|---|---|
| 000 |  | 60 (25) | 60 (21) | 59 (1) | 60 (24) | 60 (5) | 60 (6) | 60 (20) |
| 001 | 60 (60) |  | 60 (32) | 42 (0) | 59 (39) | 59 (4) | 60 (5) | 60 (1) |
| 010 | 60 (23) | 60 (0) |  | 59 (18) | 60 (60) | 60 (31) | 60 (59) | 60 (9) |
| 011 | 60 (17) | 60 (13) | 60 (60) |  | 60 (49) | 60 (20) | 60 (20) | 60 (14) |
| 100 | 59 (49) | 60 (10) | 60 (37) | 59 (6) |  | 60 (14) | 60 (14) | 60 (2) |
| 101 | 60 (13) | 59 (13) | 60 (33) | 54 (7) | 60 (60) |  | 60 (21) | 59 (0) |
| 110 | 60 (37) | 60 (11) | 60 (60) | 57 (36) | 60 (42) | 60 (19) |  | 60 (6) |
| 111 | 60 (57) | 60 (35) | 60 (52) | 59 (23) | 60 (36) | 60 (11) | 59 (60) |  |

- Not established: chains; a second seed for all 56 (the swing-up has one); `lab` and `hobby`; whether the two failing transitions need another motion, a route, or the hold fix; the default joint friction; four links; how short the calibration can be. The 60 rigs were each identified once and the fit reused across transitions, as a real rig would do.

## Probe 8: the same on `lab` hardware

Written 2026-12-07, before the run.

**The doubt.** On `lab` the 56-transition result needed trial-selected motions, the damping-estimating tracker, the tighter hold and routes for 23 transitions. Probe 7 says identification replaces most of that on `mid`. On `lab` the parts are closer to nominal (2%), so identification has less to correct; does it still turn the stored motions (17 of 56 passing) into a pass, without selection or routes?

**Setup.** As probe 7 on `lab`: joint friction 0.02, the stored motions of `data/references_jf0.02`, the classical tracker with the committed gains, 10 s of calibration per rig with the fit reused across transitions, the first 60 trials of seed 1, from rest, pass at 57 of 60.

**Prediction.** At least 52 of 56 pass; transitions into 011 are again the weakest.

**What each outcome means.** 52 or more: identify-then-plan alone does on `lab` what the four-part pipeline did, and the simpler pipeline is the one to carry forward (chains, a second seed, four links). Fewer than 40: on `lab` the remaining failures are not about the rig's constants, and the selection and routes keep their place.

**Result** (2026-12-08; 60 trials per transition, 3,360 in all).

- **55 of the 56 transitions pass** and 3,334 of the 3,360 trials succeed (0.992). With the nominal plan on the same trials, 19 pass and 0.658 of trials succeed. The prediction (at least 52) held. Every replanned motion verified against its fitted rig.
- The one that does not pass is 001->011: 39 of 60, all 21 failures plant failures. It is the same transition that fails on `mid` (42 of 60), so it is this stored motion, not the grade. The other six transitions into 011 pass at 59 or 60, each losing at most one trial to the band.
- So on `lab`, identification alone does what took trial-selected motions, the damping-estimating tracker and routes: 55 of 56 against their 56 of 56 (at 1,000 trials), with the planner's cheapest motions and the first tracker. One transition still needs another motion or a route.

Successes of 60, identified then planned, with the nominal plan's successes in brackets:

| from \ to | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
|---|---|---|---|---|---|---|---|---|
| 000 |  | 60 (32) | 60 (30) | 59 (0) | 60 (60) | 60 (10) | 60 (17) | 60 (52) |
| 001 | 60 (60) |  | 60 (31) | 39 (2) | 60 (39) | 60 (25) | 60 (40) | 60 (31) |
| 010 | 60 (23) | 60 (7) |  | 59 (26) | 60 (60) | 60 (23) | 60 (60) | 60 (21) |
| 011 | 60 (30) | 60 (26) | 60 (60) |  | 60 (60) | 60 (56) | 60 (60) | 60 (36) |
| 100 | 60 (38) | 60 (51) | 60 (57) | 59 (26) |  | 60 (27) | 60 (34) | 60 (11) |
| 101 | 60 (37) | 60 (47) | 60 (60) | 59 (23) | 60 (60) |  | 60 (53) | 60 (3) |
| 110 | 60 (58) | 60 (37) | 60 (60) | 60 (56) | 60 (60) | 60 (57) |  | 60 (11) |
| 111 | 60 (60) | 60 (59) | 60 (60) | 59 (37) | 60 (60) | 60 (33) | 60 (60) |  |

- Not established: 1,000 trials per transition and a second seed, as the four-part pipeline has; chains; a fix for 001->011 (its trial-selected motion or its route through 000 are the obvious candidates); the default joint friction; four links.

**The transitions that failed, as routes through all-down** (2026-12-08; `scripts/score_calibrated.py --route`, each leg planned again for the fitted rig, 60 trials): 001->000->011 scores 58 of 60 on `lab` (direct: 39) and 58 of 60 on `mid` (direct: 42); 101->000->011 scores 58 of 60 on `mid` (direct: 54). With those, every transition passes at 57 of 60 or more on both grades: one route on `lab` and two on `mid`, where the four-part pipeline used 23.

## Probe 9: chained runs for a rig that has identified itself

Written 2026-12-08, before the run.

**The doubt.** The design asks that transitions also be reliable inside chains of 20 in a row. The four-part pipeline passes that on `lab` (0.994 to 0.995 of attempted transitions). Does identify-then-plan, with each transition planned for the fitted rig and started from wherever the last one left the plant?

**Setup.** `scripts/score_calibrated_chains.py`: the 60 rigs of the runs above, each identified once from its 10 s calibration; each rig does its own random walk of 20 transitions from all-down; every transition's stored motion is planned again for the fitted rig and the classical tracker designed for it; the two routes above are used (`--via`); the trial rule and the hand-over between transitions are those of `scripts/score_chains.py`. `mid` first, then `lab`. 1,200 transitions at most per grade, so about 21 attempts per transition: enough for the overall rate, not for a per-transition verdict.

**Prediction.** At least 0.97 of attempted transitions succeed on each grade, and no decline along the chain.

**What each outcome means.** At 0.97 or above the simpler pipeline meets the design's chained requirement as far as 1,200 transitions can show, and what remains is scale (1,000 trials, more seeds). Below 0.9, starting a rig-specific plan from a cart that is off-centre and moving is a problem the from-rest runs did not show.

**Result** (2026-12-08; 60 rigs per grade, seed 1).

| grade | attempted transitions that succeeded | rigs finishing all 20 | steps 1-5 | 6-10 | 11-15 | 16-20 |
|---|---|---|---|---|---|---|
| `mid` | 1,048 of 1,062 (0.987) | 46 of 60 | 0.990 | 0.982 | 0.988 | 0.987 |
| `lab` | 1,182 of 1,183 (0.999) | 59 of 60 | 0.997 | 1.000 | 1.000 | 1.000 |

- The prediction held on both grades: above 0.97, and no decline along the chain. All 56 transitions were attempted on each grade.
- `mid`, the 14 failures: 7 end outside the 5 degree band (hold errors 5.2 to 7.6 degrees), 3 are plant failures, and in 4 the replanned motion did not verify against the fitted rig (not attempted, counted as failures). Those 4 are the same rig and transition pairs whose replanned motion did not verify from rest in probe 7 (14 of its 3,360 did not), so they belong to the replanning step, not to chaining. Two of the three plant failures started with the cart more than 0.4 m from the centre, the furthest starts in the run.
- `lab`, the one failure: 010->011, 6.6 degrees in the hold.
- Transitions into 011 are again over-represented among the `mid` failures (6 of 14), including one each of the two routes through 000.
- Not established: per-transition rates inside chains (about 20 attempts each); a second seed; 1,000 trials from rest; the default joint friction; four links.

## Probe 10: a second seed for all 56 on `mid`

Written 2026-12-08, before the run.

**The doubt.** Probe 7's 54 of 56 is one seed: one set of 60 rigs, one set of fits, one set of pushes. The swing-up has a second seed (59 of 60); the other 55 transitions do not. Is 54 of 56 a property of the method or of those 60 rigs?

**Setup.** As probe 7 with seed 11 in place of seed 1: `mid`, joint friction 0.02, the stored motions of `data/references_jf0.02`, each of 60 new rigs identified once from its own 10 s calibration run and the fit reused across transitions, every motion planned again for the fitted rig, the classical tracker with the committed gains, from rest, pass at 57 of 60. Direct motions only; afterwards any transition that fails is run as a route through 000, as was done for seed 1.

**Prediction.** At least 52 of 56 pass directly and at least 0.98 of the 3,360 trials succeed; whatever fails ends at 011; with a route through 000 for the failures, all 56 pass.

**What each outcome means.** 52 or more with failures only into 011: the result is the method's, and the open items are scale (1,000 trials) and the conditions not tried (default joint friction, four links). Fewer than 48, or failures spread over other targets: seed 1's rigs were lucky, and the claim is cut back to what both seeds support.

**Result** (2026-12-08; 60 trials per transition, 3,360 in all).

- **51 of the 56 transitions pass directly** and 3,307 of the 3,360 trials succeed (0.984). With the nominal plan on the same trials 7 pass (mean 0.39). The prediction of at least 52 was wrong by one; 0.98 of trials held; and all five failures end at 011, as predicted.
- **The routes do not rescue them, so the last part of the prediction was wrong.** 001, 101, 100 and 110 to 000 to 011 score 56, 56, 55 and 56 of 60, every failure in the hold window and none a plant failure. 000 to 011 has no route through 000 and scores 55.
- **What fails is holding 011 on `mid`, not reaching it.** Over the seven transitions into 011 the largest link error in the 10 s hold has a median of 3.0 degrees and a 95th percentile of 5.0 against the 5 degree band (seed 1: 3.4 and 4.6). Every other target is far inside: medians 0.3 to 1.4 degrees, and 2.4 for 111. So a trial into 011 passes or fails on a margin of about a degree, and seed 1's 59 of 60 on five of those transitions was the favourable side of that. Three rigs of the 60 account for 18 of the 41 failures into 011.
- **Identification is not the limit there.** 000 to 011 planned and designed for each rig's true constants scores 57 of 60 on the same trials (identified: 55), also losing two trials to the band.

Both seeds together, successes of 120 for the transitions into 011 (the bar is 114):

| from | 000 | 001 | 010 | 100 | 101 | 110 | 111 |
|---|---|---|---|---|---|---|---|
| seed 1 + seed 11 | 59 + 55 | 42 + 44 | 59 + 58 | 59 + 56 | 54 + 53 | 57 + 56 | 59 + 57 |

- **What both seeds support on `mid`:** the 49 transitions that do not end at 011 pass on both seeds (5,862 of 5,880 trials, 0.997). The seven into 011 succeed in 768 of 840 (0.914); four of them reach 114 of 120 and three do not. Seed 1's "all 56 with two routes" (probe 8's addendum) does not hold on a second seed and is withdrawn for `mid`. `lab` has one seed.
- Next, if this line is kept: why 011 holds with a 3 degree error on `mid` (16-bit encoders, the 2 ms delay, or the pushes), and whether a hold designed for it closes the margin. The probe-5 result for four links was also a hold failure under pushes.

## Probe 11: is the 011 hold's margin a matter of the hold gain?

Written 2026-12-08, before the run.

**The doubt.** Probe 10 put the remaining failures of identify-then-plan on `mid` in the hold at 011: a median error of 3.0 degrees against the 5 degree band. The same figure on `lab` is 2.9 (95th percentile 4.3 against 5.0 on `mid`), so it belongs to the configuration under pushes more than to the grade. The hold gain has one knob that was set once for `lab` (`Q_ANGLE_HOLD = 0.01` rad). Does another value widen the margin at 011 on `mid`?

**Setup.** `scripts/score_hold.py`: trials that start at rest in 011 (and 111, the next weakest) and must stay within 5 degrees for 10 s after 2 s, `mid`, joint friction 0.02, full realism, the classical tracker with the nominal design, 200 trials on seed 1, for `--hold-angle` 0.02, 0.01 (the committed value), 0.005 and 0.0025.

**Prediction.** At 0.01, 011 holds in 0.92 to 0.97 of trials. A tighter value (0.005 or 0.0025) lifts it to 0.98 or more without lowering 111.

**What each outcome means.** If a value reaches 0.98 at 011 and keeps 111: rerun the transitions into 011 on both seeds with it; the knob is a committed gain, so changing it is recorded as a ruling. If none does: this knob is not the fix, as it was not for four links (probe 5), and the hold needs another design (a weight per link, a disturbance estimate) or smaller pushes, which is the project owner's constant.

**Result** (2026-12-08; 200 trials per cell, hold only, nominal design).

| `Q_ANGLE_HOLD` | 011: rate (plant / band failures) | 111: rate (plant / band failures) |
|---|---|---|
| 0.02 | 0.630 (15 / 59) | 0.950 (1 / 9) |
| 0.01 (committed) | 0.650 (34 / 36) | 0.935 (7 / 6) |
| 0.005 | 0.670 (47 / 19) | 0.905 (19 / 0) |
| 0.0025 | 0.510 (89 / 9) | 0.625 (74 / 1) |

- **Both parts of the prediction were wrong.** At the committed value 011 holds in 0.650 of trials, not 0.92 to 0.97, and no value of the knob comes near 0.98: a tighter hold trades band failures for plant failures (the cart travels further), a looser one the reverse.
- The 0.65 is with the hold designed for nominal parts. In the transitions of probes 7 and 10, where the tracker is designed for the fitted rig, trials into 011 succeed in 0.91. So at 011 on `mid` the hold design does have to fit the rig, which probe 4's "designing only the tracker for the true constants changes nothing" (measured on the swing-up to 111) did not show.
- On the nominal `mid` plant with no pushes 011 already holds with a standing error of 0.5 to 1.3 degrees, where 111 holds at 0.0: this configuration has a steady oscillation of its own before any disturbance.
- This knob is not the fix, as it was not for four links. The hold at 011 on `mid` needs another design or smaller pushes.

**Follow-up, not predicted beforehand: which effect does it** (scratch run, hold only at the committed gain, nominal design, 200 trials, each realism effect added alone to the nominal `mid` plant).

| effect added | 011: rate | 011: hold error, median / 95th pct (deg) | 111: rate | 111: hold error (deg) |
|---|---|---|---|---|
| none | 1.000 | 0.9 / 0.9 | 1.000 | 0.0 / 0.0 |
| pushes | 0.985 | 3.1 / 4.7 | 1.000 | 2.4 / 3.6 |
| part spread | 0.910 (12 plant failures) | 1.0 / 1.8 | 1.000 | 0.0 / 0.0 |
| friction spread | 1.000 | 1.3 / 2.1 | 1.000 | 0.0 / 0.0 |
| encoder offsets | 1.000 | 0.9 / 1.0 | 1.000 | 0.7 / 0.8 |
| timing jitter | 1.000 | 1.0 / 1.1 | 1.000 | 0.0 / 0.0 |
| all (`full`) | 0.650 | 3.4 / 7.5 | 0.935 | 2.6 / 4.7 |

- Two causes, and they multiply. **Pushes** alone put the hold error at 011 at 3.1 degrees with a 95th percentile of 4.7, so they use nearly the whole 5 degree band on a perfectly known rig. **Part spread** alone, with 5% parts and a hold designed for nominal ones, makes 12 of 200 rigs fall with nothing disturbing them. Identification removes most of the second (0.65 becomes about 0.91 in the transitions); the first is what is left, and it is set by the push model and the band, both the project owner's.
- 011 also has a standing error of 0.9 degrees with no realism effect at all (`ideal`), which 111 does not.

## Probe 12: a hold that damps the hanging links

Written 2026-12-08, before the run.

**The doubt.** At 011 the whole hold error is on the first link, the one that hangs: in 200 of 200 hold-only trials under pushes it carries the largest error (median 3.0 degrees; the two upright links 1.7 and 1.0). A hanging link on a low-friction joint swings when pushed and the hold gain, which weights every link alike, lets it ring. Would a hold gain that weights the hanging links' angle and rate more leave enough of the band?

**How the candidate was chosen** (exploration, seed 1, hold only at 011 on `mid`, pushes alone on the nominal plant, 200 trials per setting, 18 settings of the gain's scales). Shared scales (`W_ANGLE_RATE`, `R_FORCE`, `Q_ANGLE_RATE`, `Q_CART`, `Q_CART_RATE`) moved the median between 2.5 and 3.5 degrees and the 95th percentile between 3.7 and 5.7. Scaling only the first link's angle scale by 0.3 and its rate scale by 0.1 gave a median of 2.5 and a 95th percentile of 3.6 (from 3.0 and 4.7), with the motor at its limit in about 7% of ticks. None changes the median much: the first swing after a push is over before feedback can act. What a gain can change is how long the link keeps swinging, so how often two pushes add up.

**Setup.** `npend.control.lqg.HOLD_DOWN_ANGLE = 0.3` and `HOLD_DOWN_RATE = 0.1` for links that hang at the target (`scripts/score_calibrated.py --hold-down 0.3 0.1`; the committed values, 1.0, leave the gain as it was). Identify-then-plan as probes 7 and 10, `mid`, the fits of seeds 1 and 11 reused, 60 trials each: the five transitions into 011 whose failures were in the hold (from 000, 010, 100, 110, 111), and 001 and 101 to 011 as routes through 000.

**Prediction.** Each of the five reaches 114 of 120 over the two seeds (they were at 114, 117, 115, 113, 116); the seven together go from 768 of 840 to at least 800, counting the two routes in place of the direct motions; no more than 5 plant failures in all.

**What each outcome means.** If it holds: the weighting goes on to all 56 transitions on both seeds (it changes the hold wherever a link hangs, which is every target but 111), and to the four-link hold, which failed the same way. If the five do not improve or plant failures appear: the gain found under pushes alone does not survive part spread and friction, and the 011 margin stays a matter of the push size and the band.

**Result** (2026-12-08; stopped after the first two of the fourteen runs, which already decided it).

| seed 11, 60 trials | committed hold | hanging-link weights |
|---|---|---|
| 000->011 | 55 (1 plant, 4 band) | 54 (5 plant, 1 band) |
| 010->011 | 58 (0 plant, 2 band) | 55 (5 plant, 0 band) |

- **The prediction was wrong.** The weighting does what the exploration said for the band (failures in the hold 6 to 1, median hold error 3.0 to 2.5 degrees) and brings 10 plant failures in 120 trials where there was 1, already past the limit of 5 set for all fourteen runs.
- The plant failures are the same rigs in both transitions (33, 35, 47 and 56 of the 60; none of them failed with the committed hold in 010->011). So the stronger gain is unstable on particular rigs, which the pushes-only exploration on the nominal plant could not show.
- With probes 5 and 11 this is the third hold knob that trades failures in the band for plant failures. The hold at 011 on `mid` stays where probe 10 left it: about a degree inside the band, set by the push size against the 5 degree rule. The knob stays in the code at 1.0 (no effect).

**Decision (owner, 2026-12-08).** The 5 degree band stays and applies to a hanging link like any other. Widening it, or exempting the hanging link, to rescue 011 would be changing the rule after seeing the result. So the transitions into 011 on `mid` count as they scored: a limit of the method on that hardware, not an open tuning question.

## Probe 13: a second seed for all 56 on `lab`

Written 2026-12-08, before the run.

**The doubt.** Probe 8's 55 of 56 on `lab` is one seed. On `mid` the second seed took 54 down to 51, all of it in the hold at 011. On `lab` that hold has more room (95th percentile of the hold error 4.3 degrees against 5.0 on `mid`). Does 55 of 56 stand?

**Setup.** As probe 8 with seed 11: `lab`, joint friction 0.02, the stored motions, 60 new rigs each identified once from a 10 s calibration run, every motion planned again for the fitted rig, the classical tracker with the committed gains, direct motions only, from rest, pass at 57 of 60.

**Prediction.** At least 54 of 56 pass and at least 0.985 of the 3,360 trials succeed; 001->011 fails again; any other failure ends at 011.

**What each outcome means.** If it holds: on `lab` the result is the method's, with the one stored motion as its known failure. If three or more fail, or failures appear at other targets: the `lab` claim is cut back to what both seeds support, as was done for `mid`.

**Result (2026-12-08). The prediction held.** `out/id56_lab_s11/`, 60 rigs, 60 trials per transition.

| | seed 1 (probe 8) | seed 11 |
|---|---|---|
| transitions passing at 57 of 60 | 55 of 56 | 55 of 56 |
| trials succeeding | 3,334 of 3,360 (0.992) | 3,339 of 3,360 (0.994) |
| nominal plan, same trials, passing | 19 | 17 |
| plant failures / band failures | 21 / 5 | 21 / 0 |
| failing transition | 001->011, 39 of 60 | 001->011, 41 of 60 |

On seed 11 only three transitions lose a trial at all: 001->011 (19 falls), 010->001 and 100->101 (one fall each). No trial fails the band, so the 011 hold that is marginal on `mid` is not on `lab`. As a route through all-down, 001->000->011 scores 60 of 60 on the same rigs (`out/id_route_lab_s11_001_000_011.jsonl`; 58 of 60 on seed 1). Over both seeds: 6,673 of 6,720 direct trials (0.993), and all 56 transitions pass on both with that one route.

Tally: twenty predictions, seven wrong, two partly right.

## Probe 14: how short can the calibration run be?

Written 2026-12-08, before the run.

**The doubt.** Every identify-then-plan result uses a 10 s calibration run. That length was a first guess, never tested. The method's cost in plant data is this number, so it should be measured.

**Setup.** `mid`, joint friction 0.02, seed 1, 60 rigs, 60 trials, direct motions, everything as probe 7 except the calibration length: 5, 3 and 2 s (the cart motion fades in and out over 1 s each, so 2 s is the shortest the excitation allows, and its slowest sine, 0.4 Hz, does not complete a cycle below 2.5 s). Two transitions: the swing-up 000->111 (10 s: 60 of 60; nominal plan 20) and the direct 101->111 (10 s: 59 of 60). Each length identifies its own fits.

**Prediction.** 5 s passes both (57 of 60 or more). 3 s passes the swing-up. 2 s fails at least one of the two.

**What each outcome means.** The shortest length that passes both becomes the stated plant-data cost, to be confirmed on all 56 before it replaces 10 s in any claim. If nothing shorter than 10 s passes, the cost stays 10 s.

**Result (2026-12-08). Partly wrong: 2 s did not fail.** `out/probe14/`, successes of 60.

| calibration | 000->111 | 101->111 |
|---|---|---|
| 10 s (probes 6 and 7) | 60 | 59 |
| 5 s | 60 | 60 |
| 3 s | 60 | 60 |
| 2 s | 60 | 59 (one fall) |
| none (nominal plan) | 20 | 0 |

Every length passes both transitions, including the shortest the excitation allows. Two seconds of cart motion with the links hanging, most of it fading in or out, is enough for the fit to carry these two motions. By the rule written above, 2 s is the candidate plant-data cost and has to pass all 56 before it replaces 10 s in any claim: probe 15.

Tally: twenty-one predictions, seven wrong, three partly right.

## Probe 15: all 56 on `mid` after a 2 s calibration

Written 2026-12-08, before the run.

**The doubt.** Probe 14 tested two transitions. The 10 s fit carries 54 of 56 on these rigs (probe 7); a 2 s fit is noisier, and the motions with the least margin (into 011, and the long ones) are where that would show.

**Setup.** Probe 7 with one change: `mid`, joint friction 0.02, seed 1, the same 60 rigs, 60 trials, direct motions, the fits from probe 14's 2 s calibration (`out/probe14/s2_000_111.jsonl`).

**Prediction.** At least 52 of 56 pass and at least 0.975 of the 3,360 trials succeed (10 s: 54 and 0.989). The two that fail at 10 s (001->011, 101->011) fail again; every other failure ends at 011.

**What each outcome means.** If it holds with failures only at 011: the calibration can be stated as 2 s, with 10 s as the tested margin. If transitions that do not end at 011 fail: 2 s is too short for the full set, and the next length up (3 s) is the candidate.

**Result (2026-12-08). The bars held; one detail was wrong.** `out/id56_mid_2s/`, the same 60 rigs and trials as probe 7.

| | 10 s (probe 7) | 2 s |
|---|---|---|
| transitions passing at 57 of 60 | 54 of 56 | 55 of 56 |
| trials succeeding | 3,323 of 3,360 (0.989) | 3,320 of 3,360 (0.988) |
| the 49 not ending at 011 | 2,934 of 2,940 | 2,927 of 2,940 |
| the seven into 011 | 389 of 420 | 393 of 420 |
| plant / band failures / not replanned | 18 / 5 / 14 | 27 / 2 / 11 |
| failing | 001->011 (42), 101->011 (54) | 001->011 (37) |

The 2 s fit does what the 10 s fit does. The one failure is the stored motion that fails everywhere (001->011). 101->011, which failed at 10 s because six replans did not verify, passes at 59 here (one unverified replan): which replans verify moves with the fit, so that transition was a near miss, not a fixed failure, and the prediction that it would fail again was wrong. The lowest score outside 011 is 57 of 60 (101->001, three unverified replans).

So on these 60 rigs the plant-data cost of the method is 2 s of calibration, the shortest the excitation allows. One seed; the 10 s results on the other seed and on `lab` stand as the tested margin.

Tally: twenty-two predictions, seven wrong, four partly right.

## Probe 16: the 2 s calibration on a second seed

Written 2026-12-08, before the run.

**The doubt.** Probe 15 is one set of 60 rigs. On `mid` the second seed was the harder one at 10 s (51 of 56 against 54, every failure at 011).

**Setup.** Probe 10 with one change: `mid`, joint friction 0.02, seed 11, 60 rigs, 60 trials, direct motions, each rig identified from a 2 s calibration run.

**Prediction.** At least 49 of 56 pass and at least 0.975 of the 3,360 trials succeed (10 s: 51 and 0.984). All 49 transitions that do not end at 011 pass; every failure ends at 011.

**What each outcome means.** If it holds: the method's plant-data cost is stated as 2 s on `mid`, on two seeds. If a transition not ending at 011 fails: 2 s is not enough in general, 3 s is tried on that seed, and 10 s stays the stated cost until a shorter length passes both seeds.

**Result (2026-12-09). The prediction held.** `out/id56_mid_s11_2s/`, the same 60 rigs and trials as probe 10.

| | 10 s (probe 10) | 2 s |
|---|---|---|
| transitions passing at 57 of 60 | 51 of 56 | 52 of 56 |
| trials succeeding | 3,307 of 3,360 (0.984) | 3,291 of 3,360 (0.979) |
| the 49 not ending at 011 | 2,928 of 2,940, all pass | 2,928 of 2,940, all pass (lowest 58) |
| the seven into 011 | 379 of 420 | 363 of 420 |
| plant / band failures / not replanned | 17 / 28 / 8 | 31 / 28 / 10 |
| failing | 000, 001, 100, 101, 110 ->011 | 000, 001, 100, 101 ->011 |

Outside 011 the two calibration lengths give the same count to the trial. Into 011 the 2 s fit loses 16 more trials, 14 of them on 001->011 (30 of 60 against 44), the stored motion that fails everywhere; band failures are the same, 28 and 28.

Over both seeds with the 2 s calibration: the 49 transitions not ending at 011 all pass on both (5,855 of 5,880 trials, 0.996; 10 s: 5,862); the seven into 011 succeed in 756 of 840 (0.900; 10 s: 768). So the method's plant-data cost on `mid` is 2 s per rig, on two seeds, with the same limit at 011 as before. Not tested at 2 s: `lab`, chains.

Tally: twenty-three predictions, seven wrong, four partly right.

## Probe 17: the 2 s calibration on `lab`

Written 2026-12-09, before the run.

**The doubt.** `lab` is the grade where all 56 transitions pass (55 directly and 001->011 as a route, two seeds), but only after a 10 s calibration. `lab` parts vary by 2%, not 5%, so there is less to identify and a shorter run should do; it has not been tried.

**Setup.** Probe 8 with one change: `lab`, joint friction 0.02, seed 1, 60 rigs, 60 trials, direct motions, each rig identified from a 2 s calibration run. Then 001->000->011 as a route with the same fits.

**Prediction.** 55 of 56 pass directly and at least 0.985 of the 3,360 trials succeed (10 s: 55 and 0.992); the one failure is 001->011; its route passes (57 of 60 or more).

**What each outcome means.** If it holds: all 56 three-link transitions pass on `lab` after 2 s of plant data per rig, one seed. If another transition fails: 10 s stays the stated cost on `lab`.

**Result (2026-12-09). The prediction held.** `out/id56_lab_2s/`, the same 60 rigs and trials as probe 8.

| | 10 s (probe 8) | 2 s |
|---|---|---|
| transitions passing at 57 of 60 | 55 of 56 | 55 of 56 |
| trials succeeding | 3,334 of 3,360 (0.992) | 3,335 of 3,360 (0.993) |
| plant / band failures | 21 / 5 | 21 / 4 |
| 001->011 direct | 39 of 60 | 40 of 60 |
| 001->000->011 | 58 of 60 | 58 of 60 |

The two lengths are indistinguishable on `lab`: the same six transitions lose trials, all into 011, within one trial of each other. So all 56 three-link transitions pass on `lab` after 2 s of plant data per rig, 55 directly and one as a two-step route (one seed at 2 s; two seeds at 10 s).

Tally: twenty-four predictions, seven wrong, four partly right.

**Decision (owner, 2026-12-09).** Stages 4 and 5 are closed with identify-then-plan as their result. The design's stop point for stage 4 asked whether a neural controller could match the classical one; on three links nothing learned did (TQC: 6 to 12 plant hours for the swing-up on `lab`, nothing on `mid`; two learned-method probes negative, one partial), so the one- and two-link neural controllers are not run. Stage 6 (map, sensitivity sweeps, report) is next. Probe 18 below was already running and is finished as planned.

## Probe 18: chained runs after a 2 s calibration

Written 2026-12-09, before the run.

**The doubt.** The 2 s results are all from rest. Probe 9 showed the 10 s fits hold up over 20 transitions in a row; a noisier fit could show its errors where one motion starts from the end of the last.

**Setup.** Probe 9 with one change: 60 rigs each doing 20 random transitions in a row, seed 1, joint friction 0.02, the fits from the 2 s calibrations (`out/id56_lab_2s/000_111.jsonl`, `out/id56_mid_2s/000_111.jsonl`), the same routes as probe 9 (001->011 through 000 on both grades, 101->011 through 000 on `mid`).

**Prediction.** `lab`: at least 0.995 of attempted transitions succeed and at least 57 of 60 rigs finish all 20 (10 s: 0.999 and 59). `mid`: at least 0.975 and at least 42 rigs (10 s: 0.987 and 46).

**What each outcome means.** If it holds: the 2 s calibration is the stated cost from rest and in chains. If a grade falls short: 2 s is stated for motions from rest only on that grade, and 10 s for chains.

**Result (2026-12-09). The prediction held.** `out/id_chains_lab_2s.jsonl`, `out/id_chains_mid_2s.jsonl`.

| | `lab`, 10 s | `lab`, 2 s | `mid`, 10 s | `mid`, 2 s |
|---|---|---|---|---|
| attempted transitions succeeding | 1,182 of 1,183 (0.999) | 1,178 of 1,180 (0.998) | 1,048 of 1,062 (0.987) | 1,038 of 1,055 (0.984) |
| rigs finishing all 20 | 59 of 60 | 58 of 60 | 46 of 60 | 43 of 60 |
| plant / band failures / not replanned | 0 / 1 / 0 | 1 / 1 / 0 | 3 / 7 / 4 | 6 / 8 / 3 |

Chains cost the 2 s fit a few transitions per thousand on each grade. Both `lab` failures and 8 of the 17 on `mid` are on transitions into 011. So the 2 s calibration is the stated plant-data cost from rest and in chains, with the same limit at 011 on `mid` as the 10 s calibration has.

Tally: twenty-five predictions, seven wrong, four partly right.

## Probe 19: the design's bar, 1,000 trials per transition

Written 2026-12-09, before the run. Stages 4 and 5 are closed; this is the first run of stage 6, kept in this log because it tests the same method under the same rule of writing the prediction first.

**The doubt.** The design calls a transition reliable if at least 95% of 1,000 randomized trials succeed. Every identify-then-plan number so far is from 60 trials, where 57 of 60 is a pass and one trial is 1.7 points. The transitions into 011 score 58 or 59 of 60 on `lab`; 60 trials cannot tell 0.97 from 0.94.

**Setup.** `lab`, joint friction 0.02, seed 1, 1,000 rigs (`--trials 1000`, a rig set of its own), each identified from a 2 s calibration run, every motion planned again for the fit, the classical tracker with the committed gains, from rest. All 56 direct motions, and 001->000->011 as a route. Run in three passes (the first 250 trials of every transition, then to 500, then to 1,000) so that a full grid exists after about half a day and the run can be stopped between passes; `out/id56_lab_2s_1000/`.

**Prediction.** At 1,000 trials at least 54 of 56 pass directly at 0.95, 001->011 fails directly and passes as a route, at least 0.985 of all direct trials succeed, and every transition that falls short ends at 011.

**What each outcome means.** If every transition passes directly or as that route: three links meet the design's bar from rest on `lab` with a 2 s calibration and no training (one seed). If others fall short: they are tried as routes through all-down, and what still fails is reported as failing.

**Result.** (to be filled in)

## Observation (2026-12-09): what the calibration run does to the links

Not a probe: no prediction was written, and it was seen while rendering one trial of probe 19's rigs as a video (`out/demo_calibrated.py`, single process, alongside the run). It bears on every identify-then-plan result above.

**What was seen.** The calibration's cart motion peaks at 0.3 m (`TRAVEL` of the track half-length) and is hard enough to throw the links over the top. On three `lab` rigs (trials 0, 6 and 17 of probe 19's set, joint friction 0.02): in the 2 s run a link makes 1.0 to 1.1 full turns, in the 10 s run 4.5 to 9.2; no run reached a track end. At the end of the 2 s run the links are about 90 degrees from hanging and still turning at 8 to 15 rad/s.

**After it** (`out/settle_after_calibration.py`): with the calibration's cart loop holding the cart at the centre and pushes still arriving, the largest link swing in a 5 s window is 14 to 44 degrees at 30 s, 10 to 28 at 2 minutes and 6 to 17 at just under 4 minutes, for both calibration lengths. None of the six runs stays inside 5 degrees within 4 minutes.

**What it means.** Every scored trial starts from rest (`reset`), as a separate run from the calibration. The figure of 2 s is the plant data the fit needs. It is not the time until a rig with these joints is ready for its first transition: that includes minutes of waiting, or a step that damps the swing, or a gentler calibration, and none of the three has been tried. The earlier descriptions of the calibration as the links swaying were wrong.

## Probe 20: does the fit need the violent calibration?

Written 2026-12-09, before the run. Probe 19 is still running; this one runs in a single process beside it.

**The doubt.** The observation above: the calibration throws the links over the top and they take minutes to settle on these joints, so a rig is not ready 2 s after it starts. The cart amplitude (`TRAVEL`, 0.3 of the track half-length) was a first guess, never tested. If a much smaller shake gives a fit that carries the plan just as well, the links stay near hanging and the wait can become short. If it does not, the method needs the violent motion and the wait is part of its cost.

**What was measured first, to choose the amplitudes** (`out/excitation_vs_travel.py`, eight `mid` rigs, the 2 s run, no trial scored). The links' largest swing from hanging grows in proportion to the cart's amplitude: 140 to 158 degrees at 0.3 (cart peak 22.5 cm), 25 to 30 at 0.05 (3.75 cm), 10 to 12 at 0.02 (1.5 cm), 2.0 to 2.5 at 0.005 (0.38 cm). The swing does not end with the run: 15 to 20 s later it is 10 to 13, about 4 and about 1 degree for those three amplitudes.

**Setup.** Everything as probe 14's 2 s runs (`mid`, joint friction 0.02, seed 1, the first 60 rigs of 120, direct motions, each trial from rest, each amplitude identifying its own fits) except `TRAVEL`: 0.05, 0.02 and 0.005. The same two transitions: the swing-up 000->111 and the direct 101->111, which at 0.3 score 60 and 59 of 60 and with no calibration 20 and 0. `out/score_gentle.py` sets the amplitude and calls `scripts/score_calibrated.py` unchanged with one worker; `out/probe20/`. The records do not store the amplitude, so each amplitude has its own files, named for it.

**Prediction.** 0.05 and 0.02 pass both transitions (57 of 60 or more). 0.005 fails 101->111 and keeps the swing-up at 50 or more. The reasoning: near hanging the links still show every constant the full motion depends on, so the fit should survive a smaller swing until the encoder steps, the pushes and the fit's prior at nominal are no longer small beside it; at 2 degrees of swing they are not. The fit has been sturdier than predicted before (probe 14).

**What each outcome means.** If 0.02 passes both: a calibration that keeps the links within about 12 degrees of hanging is enough on these two, and the next probe is the whole sequence as one unbroken run (calibrate, damp the swing with the hold at all-down, then the transition, with no reset in between), which is what a rig would do. If only 0.05 passes: the same, with a larger swing to damp. If none passes: the method needs the violent motion, and the minutes of settling (or a controller that brings spinning links to rest) are part of what it costs. Either way this is two transitions on one seed and says nothing yet about all 56.

**Result (2026-12-09). The prediction was wrong: no gentle amplitude passes both transitions.** Successes of 60, the same 60 rigs in every row:

| Cart amplitude (`TRAVEL`) | Largest link swing in the run | 000->111 | 101->111 |
|---|---|---|---|
| 0.3 (probe 14) | 140 to 158 degrees | 60 | 59 |
| 0.05 | 25 to 30 | 60 | 48 |
| 0.02 | 10 to 12 | 59 | 29 |
| 0.005 | 2.0 to 2.5 | 42 | 7 |
| no calibration | | 20 | 0 |

Every failure is a plant failure, and every motion was replanned on its fit. The swing-up survives down to a 1.5 cm shake and the direct 101->111 does not survive even the 3.75 cm one. Of the three claims in the prediction, one held (0.005 fails 101->111); 0.05 and 0.02 each pass only the swing-up, and 0.005 leaves the swing-up at 42, not 50 or more.

What the fits got wrong, as the median size of the error in the log-multiplier over the 60 rigs (0.01 is about 1%):

| | link masses | lengths of links 1 and 2 | joint damping, links 1/2/3 | cart damping |
|---|---|---|---|---|
| 0.3 | 0.006 to 0.007 | 0.001 | 0.10 / 0.04 / 0.01 | 0.008 |
| 0.05 | 0.009 to 0.011 | 0.004 to 0.005 | 0.27 / 0.12 / 0.04 | 0.021 |
| 0.02 | 0.012 to 0.016 | 0.008 to 0.009 | 0.33 / 0.19 / 0.07 | 0.060 |
| 0.005 | 0.017 to 0.021 | 0.017 to 0.020 | 0.30 / 0.37 / 0.28 | 0.171 |

The fitted model matches its own calibration data better at the small amplitudes than at 0.3 (median leftover mismatch 0.004 to 0.007 against 0.010), while its parameters are further from the rig's. So the gentle data does not pin the parameters down, and the reasoning in the prediction ("near hanging the links still show every constant the full motion depends on") was wrong in practice at 2 s. One reading, not tested: close to hanging the motion is nearly linear and depends on fewer combinations of the constants, and it is the large swings that separate them. Some entries are no worse at the small amplitudes because they are poor at every amplitude (the top link's length at 0.032, the dry joint friction at 0.13 to 0.34): the 2 s run does not identify them, and the plans pass at 0.3 without them.

**What it means, by the rule written before the run:** none passes, so the method as built needs the violent calibration, and bringing the links to rest afterwards is part of what it costs. Two things soften that and neither has been measured: the calibration is done once per rig, not once per move (every transition in probes 14 to 19 reuses one fit per rig), so the wait is a one-time cost; and a longer gentle run, other frequencies, or amplitudes between 0.05 and 0.3 were not tried. Two transitions, one seed, `mid` only.

## Probe 21: the whole sequence as one unbroken run

Written 2026-12-09, before the run. Probe 19 is still running; this one runs in a single process beside it.

**The doubt.** Every scored trial so far starts from a reset: links hanging at rest, cart at the centre. A rig gets no reset. After the calibration its links are spinning (the observation above), and probe 20 says the calibration cannot be made gentle. So: can a rig get itself from the end of the calibration to a state the planned motions start from, with what it already has, and how long does that take?

**What was measured first, to choose the rule** (`out/settle_then_go.py`, eight `mid` rigs of probe 14's 2 s run, no trial scored). After the calibration the cart loop keeps the cart at the centre. After a wait of 30, 45, 60, 90 or 120 s the hold at all-down (the tracker's own hold, designed for the fit) is switched on for 10 s, then 000->111 is run from wherever the links are. Of the 40 runs:

- The hold drove the cart into a track end in 5, all with the links swinging 40 to 48 degrees when it was switched on (5 of the 13 runs above 40 degrees). In the 27 runs below 40 degrees it never did.
- Where the hold survived, the swing was 0.01 to 0.33 degrees in its tenth second (under 0.25 in its fifth). The cart ended 1 to 12 cm from the centre, not at it.
- The swing-up then succeeded in 33 of 35. Both failures were band failures at 111 (5.3 and 5.4 degrees).
- The links come within 30 degrees after anything from under 30 s (one rig) to more than 120 s (one rig).

**Setup.** `mid`, joint friction 0.02, seed 1, the first 60 rigs of 120 with their fits from probe 14's 2 s calibration (the fits every 2 s probe on this seed used). Each rig, with no reset anywhere: the 2 s calibration from hanging at rest; the cart held at the centre until the encoders have shown every link within 30 degrees of hanging for 2 s (checked each second; a rig that has not got there in 600 s counts as a failure); the hold at all-down for 10 s; then, from that state, 000->111, and separately from the same state 000->101 followed by 101->111 from where that ended. The trial rule is unchanged (2 s to settle, every link within 5 degrees for 10 s, no track end). From rest these score 60, 60 and 59 of 60 on the same rigs. `out/score_unbroken.py`, `out/probe21/unbroken.jsonl`; two rigs were run as a check of the script before this was written (waits of 80 and 77 s, all three motions succeeded).

**Prediction.** No hold fails. The wait is under 200 s on every rig, median 80 to 110 s. 000->111 scores 55 to 58 of 60, 000->101 58 or more, and 101->111 after it 55 or more. So the sequence works on most rigs and I do not expect all three to clear 57: the two band failures in 35 during sizing are the reason.

**What each outcome means.** If all three reach 57: a `mid` rig is ready for work one and a half to three minutes after it starts calibrating, with no reset and nobody touching it, and the limit stated in the observation becomes a measured cost. Next would be the same on `lab` and a chain of 20 from the unbroken start. If the holds fail, or a motion scores more than 3 below its from-rest count: the records hold the cart's offset and the swing at the start of each motion, so the cause can be read off, and the next probe is one change to the hand-over (start the reference where the cart is, or hold longer), written before it is run. If rigs do not settle in 600 s: the wait is the problem and a controller that takes energy out of large swings is what is missing. One seed, three motions, `mid` only.

**Result (2026-12-10). 54 of 60 rigs do the whole sequence, and the hold is the step that fails, which the prediction ruled out.**

| Step | Result on 60 rigs |
|---|---|
| wait until the links are within 30 degrees | all 60 get there; 21 to 237 s, median 104 s, two over 200 s |
| the hold at all-down, 10 s | drives the cart into a track end on 5 rigs; on the other 55 the swing ends at 0.32 degrees or less (median 0.09), the cart 0 to 15 cm from the centre (median 7 cm) |
| 000->111 from that state | 55 of the 55 that got there (60 of 60 from rest) |
| 000->101 from that state | 55 of 55 (60 of 60 from rest) |
| 101->111 after it | 54 of 55; the one failure is rig 13, which also fails it from rest (59 of 60 from rest) |

Counted of 60, as the prediction was written: 55, 55 and 54. A rig whose hold survived was ready 33 to 249 s after the calibration started (median 114 s).

Against the prediction: "no hold fails" was wrong (5 of 60, all switched on at just under 30 degrees, after waits of 40 to 204 s); "under 200 s on every rig" was wrong for two rigs; the median wait (104 s) and the swing-up count (55) were inside the predicted ranges; 000->101 (58 or more predicted) and 101->111 (55 or more) fell short by the hold failures. The reason given for the shortfall was wrong: no motion failed at the band. Counted as wrong.

What it shows:

- **The moves do not care that there was no reset.** From the held state they score what they score from rest, with the cart up to 15 cm off centre at the start and the same hold errors at the target (medians 2.5, 1.5 and 2.7 degrees against 2.8, 1.5 and 2.8 from rest). The two band failures seen in sizing did not recur in 55.
- **The hand-over hold is the weak step.** Sizing saw no failure below 40 degrees in 27 runs; here 5 of 60 fail at 30. So the size of the swing alone does not decide it. The hold was designed to keep hanging links hanging, not to catch links swinging 30 degrees, and the cart peak reaches the track end.
- **The wait is the larger cost**: about two minutes, set by the joints' low friction.

**What it means, by the rule written before the run:** the holds fail, so the next probe is one change to the hand-over, written before it is run. The records point at the hold, not at the motions. Candidates, none tried: switch the hold on at a smaller swing (longer wait), a hold with a softer cart gain for the catch, or a controller that takes energy out of large swings so that the wait shrinks as well. One seed, three motions, `mid` only.

**Probe 19 was stopped on 2026-12-10 at a transition boundary so the session could be handed over; it resumes by rerunning `out/run_id56_lab_2s_1000.sh`.** At that point 46 of 56 transitions were complete at 250 trials: 45 at 0.95 or above, 33 at 250 of 250, 000->011 at 240, 001->011 at 155 (fails directly, as predicted), and 11,219 of 11,250 direct trials (99.7%) not counting 001->011. Not a result yet.

## Probe 22: the same method on a plant it was not fitted to

Written 2026-12-12, before the run.

**The doubt.** An outside review of 2026-12-12 put it as "the simulator is grading its own homework", and the README already lists it as a limit: every rig scored so far has exactly the form the fit assumes. The calibration record is produced by `npend.dynamics`, and the fit, the planner and the tracker all use `npend.dynamics`. A real rig has friction that sticks, a belt that stretches, play in the drive, links that bend, a motor whose force is not what was asked for, and encoders whose error depends on the angle. None of these has a term in the fitted model. So: does identify-then-plan still carry the base rig when the plant has them?

**What was built** (`src/npend/validation/`, `scripts/score_validation.py`, `tests/test_validation_plant.py`). A second plant on MuJoCo 4.1 that shares no dynamics code with the rest: MuJoCo's rigid-body motion in joint-relative coordinates with its own RK4, and the drive (delay, jitter, lag, speed-dependent force limit), the encoders and the pushes written again in NumPy. The controller's side is unchanged and sees encoder readings only: the calibration's cart loop, `identify`, `replan`, and the tracker with the integral hold and the offsets read at rest. The effects it can add:

| Group | What it is | Typical | Severe |
|---|---|---|---|
| stiction | joint and cart dry friction as a constraint that really sticks, larger at rest than moving (Stribeck, dying away over 0.05 rad/s and 0.01 m/s) | 1.5 times the Coulomb figure at rest | 2.5 times |
| belt | the motor is a second mass (30% of the cart's), joined to the cart by a spring and damper (damping ratio 0.05); force acts on the motor and the cart's encoder is on the motor shaft | 35 Hz resonance | 15 Hz |
| backlash | play in that coupling (on an 80 Hz coupling when there is no belt figure) | 0.1 mm | 0.5 mm |
| flex | each link is two rigid halves on a stiff hinge at its middle (damping ratio 0.02); the encoder sees the inner half, the trial is judged on the line from joint to far end | 60 Hz | 25 Hz |
| actuator | force constant off by a fixed factor per rig; force ripple with position (32 mm period); cogging force with no command; command quantized; small commands give nothing | 5%, 3%, 0.5% of the force limit, 12 bit, 0.5% | 15%, 8%, 1.5%, 10 bit, 1.5% |
| encoder | each joint encoder's error varies once and twice per turn, random phase per joint (on top of the fixed offset and the 16 bit steps) | 0.10 and 0.05 degrees | 0.30 and 0.15 degrees |

Every figure in the table is mine (Claude's), chosen as what a belt-driven rig of this size with ordinary parts might show; none is measured, and the split of a group into "typical" and "severe" is a judgement. The plant keeps the base rig's own limits as they are (delay, lag, 16 bit, pushes at 0.05, parts within 5%, joint friction drawn between half and twice 2e-4 N m).

**Checked before this was written** (no effect level was scored). With no effects and no friction the MuJoCo plant and `npend.dynamics` agree to 1e-7 rad over one second of a forced swing of all three links, and to five decimals over two seconds of chaotic tumbling; so the equations of motion this project derived by hand are confirmed by a second engine. With friction they agree to 2e-4 (this plant holds the tanh friction term over a physics step). One rig was run through the whole script on the level with no effects, one transition (000 to 111, a success, hold error 3.7 degrees) to see that the script works. In open loop, at the typical sizes, the belt changes the links' motion by about 0.003 rad over a second, flex by 0.00006, all together by 0.04.

**Setup.** The stage 6 base point: three links on `mid`, `params.BASE_RIG`, the 60 rigs of seed 21 (the same parameter draws), 2 s calibration, the four first-pass transitions (000 to 111, 101 to 111, 111 to 000, and 000 to 011 on its own). Pushes and jitter come from this plant's own random numbers, so trials are not the stage 6 trials rig for rig. Levels: `parity` (no effects), each group alone at its typical size, `all` (every group at typical), `severe` (every group at severe), and `all_nominal` (the `all` plant with no calibration: library motion, tracker for the drawing). `./dev python scripts/score_validation.py run --level NAME`, records in `out/validation/NAME/`.

On the same rigs the repository's own plant scored 60, 60, 60 and 59 of 60 (stage 6, run 9).

**Predictions.** "Pooled" is the three transitions that do not end at 011, of 180.

| Level | Pooled | 000 to 011 | Why |
|---|---|---|---|
| parity | 177 or more | 54 to 60 | the same physics on another engine; only the push draws differ |
| stiction | 171 or more | 50 to 59 | at rest the joints see 3e-4 N m, and stage 6 passed 3e-4 as plain Coulomb friction (180 and 55) |
| belt | 162 or more, best guess 174 | 45 to 58 | the one I am least sure of: a 35 Hz resonance with little damping sits not far above where the feedback is still strong; I expect ringing, not collapse |
| backlash | 174 or more | within 4 of parity | 0.1 mm of cart is 0.02 degrees of link |
| flex | 174 or more | within 4 of parity | the links' own bending is tiny beside the 5 degree band |
| actuator | 171 or more | 50 to 59 | a wrong force constant is the same as every mass being off by that factor, which the fit can absorb; the ripple is smaller than the pushes |
| encoder | 165 or more | 40 to 56 | the offsets are read with the links hanging, and the once-per-turn error is different with a link up (up to 0.2 degrees on the first joint at 111, on the second at 011); the integral hold has to absorb it, and near its cap it may not |
| all | 150 to 175, best guess 165 | 35 to 52 | the belt and the encoder error together; I do not expect the 95% bar to be shown |
| severe | under 90 | under 20 | a 15 Hz belt alone should defeat the tracker |
| all_nominal | under 120 | under 30 | as on the repository's plant, the plan for the drawing does not carry a drawn rig |

I also expect the fit's leftover mismatch to rise on `belt`, `encoder` and `all` (median above 0.05 against about 0.02 on `parity`), and failures on `encoder` and `all` to be mostly the cart (track end, or the cart rule) and not the links' band.

**What each outcome means.** `parity` under 174 or with 011 under 50: the two plants disagree and nothing else here can be read until that is found. `all` at 171 or more pooled: the method does not depend on the plant having the fitted form, at these sizes, and the next step is the same on all eight transitions and a second seed. `all` between 150 and 170: it survives with a visible cost, and the single-group levels say which effect to deal with first (a notch for the belt, an offset reading with links up, friction with a breakaway term in the fit). `all` under 150 while every single group passes: the effects compound and need to be studied in pairs. Any single group under 162: that effect at that size breaks the method as built, and what the controller would need is the next probe. `severe` is there to show where it breaks; if it passes, the sizes were too timid. Whatever comes out, this is still simulation with invented sizes: it can show that the method does not need its own model to be exact, and it cannot show that a built rig will work. One seed, four transitions, 60 rigs.

**Result (2026-12-12). The method does not survive the typical plant, and one effect does nearly all of it: the belt. Five of ten predictions held; the central one was wrong.** Successes of 60 (`severe`: of 20), the same rigs in every row; in brackets the prediction.

| Level | 000 to 111 | 101 to 111 | 111 to 000 | Pooled of 180 | 000 to 011 | Prediction |
|---|---|---|---|---|---|---|
| parity | 60 | 59 | 60 | 179 (177 or more) | 57 (54 to 60) | held |
| flex | 60 | 59 | 60 | 179 (174 or more) | 56 (within 4 of parity) | held |
| stiction | 58 | 59 | 60 | 177 (171 or more) | 53 (50 to 59) | held |
| actuator | 60 | 48 | 60 | 168 (171 or more) | 41 (50 to 59) | wrong |
| backlash | 60 | 45 | 60 | 165 (174 or more) | 26 (within 4 of parity) | wrong |
| encoder | 59 | 44 | 60 | 163 (165 or more) | 37 (40 to 56) | wrong, narrowly |
| belt | 0 | 0 | 36 | 36 (162 or more) | 12 (45 to 58) | wrong |
| all | 0 | 0 | 43 | 43 (150 to 175) | 9 (35 to 52) | wrong |
| all_nominal | 0 | 0 | 24 | 24 (under 120) | 1 (under 30) | held |
| severe, 20 rigs | 0 | 0 | 0 | 0 of 60 (under 90 of 180) | 0 of 20 (under 20 of 60) | held |

`severe` was cut to the first 20 rigs once `all` had failed (it could no longer say anything new), and the single levels were run before it; nothing else departs from the setup. The full table with the cart judged is `docs/reports/validation/results.md`. Of the two side predictions, the leftover mismatch of the fit did rise on `belt` (0.61) and `all` (1.6) against 0.012 on `parity`, but on `encoder` it is 0.045, just under the 0.05 I named, and it rose on `backlash` (0.59) and `actuator` (0.38), which I did not predict; the failures on `encoder` and `all` are the cart reaching a track end (34 of 40 and 186 of 188), as predicted.

What it shows:

- **The two plants agree.** `parity` scores 179 and 57 where the repository's own plant scored 180 and 59 on the same rigs, with other push draws. Together with the open-loop check, the results of stages 1 to 6 are not an artefact of the simulator's own integration or of the hand-derived equations.
- **The belt breaks the method as built.** With a 35 Hz drive resonance and the cart's position read at the motor, no rig completes a motion that ends with links up, and 24 of 60 fail even the swing-down, part-way through the motion while the links are still high. The fits are not what fails: masses are within 2% and lengths as on `parity`. The cart leaves the track within 0.0 to 0.7 s of the motion's end on the swing-up, which is where the feedback gains are highest. My reading, not yet tested: the feedback loop drives the resonance. The prediction's "ringing, not collapse" was wrong.
- **Stiction and link flex cost nothing visible at these sizes.** 177 and 179 pooled. The two things the README names first as missing are not the ones that hurt.
- **Three effects I expected to be harmless or mild each cost 12 to 16 of 60 on 101 to 111 and 16 to 31 on 000 to 011**, while leaving the swing-up and the swing-down whole: encoder error that varies with angle, the actuator group, and backlash on its 80 Hz coupling. Nearly all of these failures (106 of 120) are the cart running off the track around the end of the motion, from 0.6 s before it to 1.2 s after; the rest are links outside the band. 000 to 011 was already the marginal hold; 101 to 111 was not known to be fragile (60 of 60 in stage 6).
- **Calibration still helps on the bad plant**, 43 against 24 pooled, but it is no longer the difference between failing and passing.
- **`all` is about what `belt` is.** The other effects add little once the belt is there.

**What it means, by the rule written before the run:** `belt` is under 162, so that effect at that size breaks the method as built, and what the controller needs is the next probe; `encoder` (163), `backlash` (165) and `actuator` (168) are above the line but below the 95% bar, and all three lose it on the same two transitions. The claim the project can make changes: identify-then-plan as built passes on rigs whose drive is rigid, and the outside review's main criticism was right in substance. What is not shown: that the sizes are right (they are mine), or that a real belt at 35 Hz behaves like a spring between two masses. Probe 23 asks how stiff the drive must be and which actuator error matters. One seed, four transitions, 60 rigs.

## Probe 23: how stiff the drive has to be, and which actuator error does the damage

Written 2026-12-12, before its runs, while probe 22's last levels (`backlash`, `flex`, `severe`) were still running. What was known when this was written: probe 22's `parity`, `all`, `all_nominal`, `belt`, `encoder`, `stiction` and `actuator` in full, and the first 20 rigs of `backlash` (swing-up 20 of 20, 101 to 111 13, 000 to 011 9). Probe 22's own result is written under it once those levels finish.

**The doubt.** Probe 22 found two things its predictions missed. A 35 Hz belt alone takes the swing-up from 60 of 60 to 0 of 60, the cart leaving the track within a few tenths of a second of the motion's end, with fits whose mass errors are about 1%. And the `actuator` group costs 12 of 60 on 101 to 111 and 16 on 000 to 011 without touching the swing-up, and the failures do not follow the force-constant error. Two questions follow, and neither can be read from probe 22: how stiff must the drive be before the controller as built works, and which of the actuator's five errors is the one that matters. A third comes with them: `backlash` puts its 0.1 mm of play on an 80 Hz coupling with the motor as a second mass, so its losses may be the coupling's and not the play's.

**Setup.** As probe 22, the first 30 rigs of the 60, with `--set` changing one figure of a level:

- Drive stiffness: `belt` with the resonance at 50, 80, 120 and 200 Hz (points `belt_50` and so on), transitions 000 to 111, 101 to 111 and 000 to 011. `belt_80` is also `backlash` without the play.
- Actuator: `parity` plus one part of the actuator group at its typical size, transitions 101 to 111 and 000 to 011: the force-constant error alone (`act_gain`, 5%), the ripple alone (`act_ripple`, 3%), the cogging force alone (`act_cogging`, 0.5% of the force limit, about 1 N), and the deadband with the 12 bit command (`act_deadband`, 0.5%).

On those 30 rigs `parity` scored 30, 29 and 29 on the three transitions (read from its records; the first commit of this probe said 28 for the last, a slip).

**Predictions.**

| Point | 000 to 111 | 101 to 111 | 000 to 011 |
|---|---|---|---|
| belt_50 | under 10 | under 10 | under 10 |
| belt_80 | 28 or more | 16 to 24 | 10 to 18 |
| belt_120 | 28 or more | 22 to 28 | 18 to 26 |
| belt_200 | 29 or more | 27 or more | 25 or more |
| act_gain | | 27 or more | 25 or more |
| act_ripple | | 23 to 29 | 20 to 27 |
| act_cogging | | 24 or fewer | 22 or fewer |
| act_deadband | | 27 or more | 25 or more |

Reasoning. The belt failures come as the motion hands over to the hold with links up, where the feedback is strongest, and the fits are good; so I read them as the loop driving the resonance, and expect a threshold in frequency: the swing-up back by 80 Hz (the first `backlash` rigs say so), the two fragile transitions only by 200 Hz. `belt_80` should score what `backlash` scores, which would clear the play itself. Of the actuator's parts I suspect the cogging force: a force of about 1 N that changes sign every 16 mm of travel, beside 2.5 N of cart friction, acts on the cart exactly while the hold is making small corrections, and it also spoils the fit (the leftover mismatch on `actuator` is 0.1 to 0.9 against 0.012 on `parity`). The force-constant error should be harmless because the fit can absorb it, and the deadband of 1 N is below the cart's friction. I am not confident in the split between ripple and cogging.

**What each outcome means.** A clear threshold in the belt rows gives the first hardware requirement that comes from the validation plant: the drive's resonance has to be above it for this controller, or the controller needs the resonance in its model (the fit could carry a motor mass and a belt stiffness) or a filter at it. If even 200 Hz does not restore the fragile transitions, the second mass itself, and not its frequency, is what hurts, and the motor's share of the mass is the next thing to vary. If `belt_80` scores well above `backlash`, the play matters after all. In the actuator rows, the part that loses the most is the one to put into the fitted model or to specify the motor by; if no single part loses more than 3 of 30, they act together and the group has to be studied in pairs. 30 rigs per point, one seed: a difference of 3 or 4 between two rows is not a finding.

**Result (2026-12-12). The drive has to resonate above about 100 Hz for the controller as built; of the actuator's errors, cogging and ripple share the loss and neither is the one.** Successes of 30, the same 30 rigs in every row; `parity` scores 30, 29 and 29 on them and probe 22's full levels are given for the same 30.

| Point | 000 to 111 | 101 to 111 | 000 to 011 | Prediction |
|---|---|---|---|---|
| belt at 35 Hz (probe 22) | 0 | 0 | 6 | |
| belt_50 | 0 | 0 | 18 | under 10 each: held on two, wrong on 000 to 011 |
| belt_80 | 27 | 15 | 20 | 28 or more, 16 to 24, 10 to 18: each missed by 1 or 2 |
| belt_120 | 29 | 29 | 29 | swing-up held; the other two predicted lower (22 to 28, 18 to 26) |
| belt_200 | 29 | 29 | 28 | held |
| backlash, on its 80 Hz coupling (probe 22) | 30 | 22 | 15 | |
| actuator, all five parts (probe 22) | 30 | 22 | 18 | |
| act_gain | | 29 | 29 | held |
| act_deadband | | 29 | 29 | held |
| act_ripple | | 28 | 24 | held |
| act_cogging | | 27 | 25 | wrong (24 or fewer, 22 or fewer) |

What it shows:

- **There is a threshold, between 80 and 120 Hz.** At 120 and 200 Hz the plant with a second mass on a spring scores what the rigid plant scores, and the fit's leftover mismatch is back to 0.012 to 0.015. At 80 Hz the swing-up mostly works and the two fragile transitions lose a third to a half; at 50 Hz and below no motion ending at 111 succeeds. The fragile transitions come back sooner than I predicted (by 120 Hz, not 200).
- **The second mass alone does no harm**, since a stiff belt restores everything with the same 30% of the cart's mass on the motor side.
- **How the 50 Hz failures look is different from 35 Hz.** At 50 Hz every swing-up ends with the cart on the track and the links outside the band (30 of 30), an oscillation in the hold that does not run away; at 35 Hz the cart leaves the track. And 000 to 011 does better at 50 Hz (18) than at 35 (6) or than the swing-up at 80 would suggest. I have no explanation for the second.
- **The play itself is not shown to matter.** `belt_80` (27, 15, 20) and `backlash` (30, 22, 15) differ by 3, 7 and 5 in both directions; by the rule written before the run that is not a finding. The losses on `backlash` are the 80 Hz coupling's.
- **The force-constant error and the deadband are harmless**, as predicted: the fit absorbs a 5% force error into the masses. Cogging loses 2 and 4, ripple 1 and 5, and together with the other parts the group loses 7 and 11: they add up, and my guess that cogging was the one was wrong. Both also raise the fit's leftover mismatch (0.15 and 0.11 against 0.012).
- **Everything that hurts also spoils the fit, and everything harmless leaves it alone.** Leftover mismatch 0.01 for the levels that pass (stiction, flex, force constant, deadband, belt at 120 Hz and above), 0.05 to 0.6 for those that lose trials. That does not say which way the cause runs: a plant the model cannot follow gives both a poor fit and a tracker whose predictions are off.

**What it means, by the rule written before the run:** there is a clear threshold, so the validation plant gives its first hardware requirement: with this controller the drive's first resonance has to be above roughly 100 Hz (between 80 and 120; not located more finely), or the controller has to know about the resonance. For scale, and as my estimate only: a 5 kg cart with 1.75 kg of links on a belt needs a stiffness of a few hundred kN/m to put that resonance at 100 Hz, which is a short, wide, well-tensioned belt or a screw or linear motor, not a long thin one. In the actuator group no single part loses more than 5 of 30; ripple and cogging are both position-dependent forces the model lacks, and they are the two to specify a motor by. Open: whether the belt failures come from the feedback loop driving the resonance or from the tracker's model being wrong about the plant (probe 24). 30 rigs per point, one seed.

## Probe 24: is it the fit or the loop?

Written 2026-12-12, before the run.

**The doubt.** Probes 22 and 23 leave two readings of every loss on the validation plant. One: the effect corrupts the calibration record, the fitted constants are a little wrong, and the plan and tracker built on them fail. The other: the constants are fine and the plant simply does not behave as any set of rigid-body constants says, so the tracker's predictions are off and its feedback drives what it does not model. They call for different work (a sturdier fit, or a controller that knows about the effect), and probe 23's last observation cannot tell them apart.

**Setup.** `scripts/score_validation.py run --oracle`: no calibration; the planner and the tracker are given each rig's true masses, lengths, centres of mass, inertias and friction figures and its true fixed encoder offsets. Not something a rig can do. Three points on the first 30 rigs: `belt` at 35 Hz (000 to 111 and 101 to 111), `belt` at 80 Hz (the same two), and `encoder` (101 to 111 and 000 to 011). With the fit, those scored 0 and 0; 27 and 15; 19 and 19.

**Prediction.** The true constants change little: belt at 35 Hz 3 or fewer on both; belt at 80 Hz 24 to 30 and 10 to 20; encoder 14 to 24 on both. The reasoning: the fitted masses and lengths were already within 1 to 4%, and what the tracker lacks is the belt and the angle-dependent error themselves, which no rigid-body constant contains.

**What each outcome means.** If the oracle scores within 5 of the fit: the loss is the plant's form, and the next step is in the controller (the resonance in the model or a filter at it; the encoder error mapped during calibration). If the oracle scores 25 or more where the fit lost: the fit is the weak step and a calibration that is harder to corrupt is the next thing to try. In between: both. 30 rigs, one seed.

**Result (2026-12-12). Both, and the split is clean; the prediction was wrong on three of six cells.** Successes of 30, the same rigs.

| Point | Transition | With the fit | True constants given | Prediction |
|---|---|---|---|---|
| belt at 35 Hz | 000 to 111 | 0 | 0 | held (3 or fewer) |
| belt at 35 Hz | 101 to 111 | 0 | 0 | held |
| belt at 80 Hz | 000 to 111 | 27 | 29 | held (24 to 30) |
| belt at 80 Hz | 101 to 111 | 15 | 29 | wrong (10 to 20) |
| encoder | 101 to 111 | 19 | 29 | wrong (14 to 24) |
| encoder | 000 to 011 | 19 | 18 | held |

- **At 35 Hz the loss is the plant's form.** Perfect knowledge of every rigid-body constant changes nothing: 0 of 60. The controller has to know about the resonance, or the drive has to be stiffer.
- **At 80 Hz the loss is the fit.** With the true constants the same plant scores 58 of 60, as the rigid plant does. So the controller itself tolerates an 80 Hz drive, and what fails there is the 2 s calibration: the belt's motion in the record pulls the fitted constants off (masses and lengths by 3% against 1 to 2% on the rigid plant, the joints' friction figures by a factor of about two; leftover mismatch 0.35), and 101 to 111 does not forgive that.
- **The encoder error splits by transition.** On 101 to 111 it is the fit (29 with the true constants against 19): the angle-dependent error corrupts the calibration record, in which the joints turn through large angles. On 000 to 011 it is the plant's form (18 against 19): the offsets are read with the links hanging, the second joint is folded at 011, and its reading is wrong there by up to 0.2 degrees whatever constants the tracker has.
- **101 to 111 is the transition that is sensitive to the fit.** It scored 60 of 60 in stage 6 on fits from clean records and loses a third to a half as soon as the record is slightly corrupted, by any of belt, ripple, cogging or encoder error. That was not known.

**What it means, by the rule written before the run:** in between, so both. Three separate pieces of work follow, none started: a calibration whose fit is harder to corrupt (a longer or slower run, a fit that leaves out the band where the drive resonates, friction figures held nearer their priors), which by this result would move the drive requirement from about 100 Hz down towards 50 to 80 Hz and recover 101 to 111 under encoder error; the belt in the model or a filter at its resonance, for drives below that; and reading the encoder offsets with links up as well as hanging, for holds at folded configurations. The true-constants runs are not something a rig can do. 30 rigs per point, one seed.

## Probe 25: a calibration fit that a ringing drive does not corrupt

Written 2026-12-12, before the scored runs.

**The doubt.** Probe 24 showed that on an 80 Hz drive the controller is fine when given the true constants (58 of 60) and that the 2 s fit is what fails (101 to 111: 15 of 30). Can the fit be made to ignore what it cannot model, and does that move the drive requirement?

**What was measured first, to choose the change** (scratch scripts, 16 rigs, calibration records only; no trial scored). Two figures per fit: the leftover mismatch, and "model error", the difference between the fitted model and the rig's true rigid-body model over 0.25 s open-loop stretches of the swing-up and of 101 to 111 (root mean square over the link angles, rad; the drawing's model scores 0.11).

- Why the fit goes wrong on a belt: the calibration's own cart loop sets the drive ringing (its command's spread rises from 37 to 50 N), the cart's speed read at the motor is off by 0.09 m/s (14% of its size) and the links are shaken at 80 Hz, which the 20 ms velocity fit smooths away. The windows then start from states the rigid model cannot continue. Model error 0.021 against 0.0023 on the rigid plant.
- Low-pass filtering the readings and commands before the fit (zero phase): at 25 Hz the model error on the 80 Hz belt falls to 0.0051, on the 50 Hz belt from 0.0066 to 0.0036, and on the rigid plant from 0.0023 to 0.0014. 35 Hz does the same; 18 Hz is worse (0.0078 on the 80 Hz belt) and 12 Hz ruins the fit (0.016 on the rigid plant). 25 Hz was taken as the first value that worked, not tuned further.
- A 4 s calibration, alone or with the filter, does not help (0.015 on the 80 Hz belt alone).
- Fitting each encoder's angle-dependent error as four more constants per joint, which would have dealt with both of probe 24's encoder findings, does not work: the error it reports at the upright configurations is off by 0.15 degrees (median) where no correction at all is off by 0.18, on the rigid plant it invents an error of 0.07 degrees that is not there, and with a belt it is off by up to 2.5 degrees. A 2 s run with the links swinging about hanging does not pin that error down. The code was removed.
- Cogging and ripple (model error 0.008) are untouched by any of this.

**What was built.** `identify.make_identify(..., lowpass_hz=)`, off by default; `scripts/score_validation.py --fit lowpass_hz=25`.

**Setup.** As probe 23: the first 30 rigs, transitions 000 to 111, 101 to 111 and 000 to 011. Points, each with the plain fit where it has not been run and with the filtered fit: the rigid plant (`parity`; plain 30, 29, 29), the 80 Hz belt (plain 27, 15, 20), the 50 Hz belt (plain 0, 0, 18), and two new plants: every effect of `all` with the belt at 120 Hz and with it at 80 Hz (`all_120`, `all_80`), which ask what the typical rig scores once its drive is stiff.

**Predictions.**

| Point | Fit | 000 to 111 | 101 to 111 | 000 to 011 |
|---|---|---|---|---|
| parity | filtered | 28 or more | 28 or more | 27 or more |
| belt at 80 Hz | filtered | 28 or more | 22 to 28 | 22 to 28 |
| belt at 50 Hz | filtered | 5 or fewer | 5 or fewer | 15 to 24 |
| all_120 | plain | 27 or more | 10 to 20 | 8 to 18 |
| all_120 | filtered | within 4 of plain | within 4 of plain | within 4 of plain |
| all_80 | plain | 20 to 28 | 5 to 14 | 5 to 14 |
| all_80 | filtered | 26 or more | 10 to 20 | 8 to 18 |

Reasoning. On the 80 Hz belt the filter brings the model error to about where the encoder level's is, and the true constants gave 29, so 101 to 111 should recover most of the way but perhaps not all. At 50 Hz the swing-up failures are an oscillation in the hold with the cart on the track, which reads as the loop and not the fit, so I do not expect the filter to help there; no true-constants run was made at 50 Hz, so this is a guess. With every effect present and a stiff drive, the encoder error and the cogging and ripple should each still take their share of the two fragile transitions (19 and 19, 22 and 18 alone), and the filter addresses neither.

**What each outcome means.** If the filtered fit scores 26 or more on 101 to 111 on the 80 Hz belt and does not lower `parity`: the filter becomes the recommended fit, and the drive requirement for this controller moves from "above about 100 Hz" to "80 Hz or above". If it also rescues 50 Hz, the requirement moves further and probe 24's reading of 35 Hz needs a run at 50 Hz with the true constants. If `all_120` loses half of the fragile transitions with either fit: a stiff drive is necessary and not sufficient, and the encoder error and the motor's position-dependent force are the next two things between this method and a typical rig; both need a different calibration, not a different fit. 30 rigs per point, one seed.

**Result (2026-12-12). The filter repairs the fit on a ringing drive and costs nothing on a rigid one; a stiff drive is necessary and not sufficient.** Successes of 30, the same rigs; 17 of 21 predicted cells held.

| Point | Fit | 000 to 111 | 101 to 111 | 000 to 011 | Prediction |
|---|---|---|---|---|---|
| parity | plain (probe 22) | 30 | 29 | 29 | |
| parity | filtered | 29 | 29 | 28 | held |
| belt at 80 Hz | plain (probe 23) | 27 | 15 | 20 | |
| belt at 80 Hz | filtered | 29 | 27 | 25 | held |
| belt at 80 Hz | true constants (probe 24) | 29 | 29 | | |
| belt at 50 Hz | plain (probe 23) | 0 | 0 | 18 | |
| belt at 50 Hz | filtered | 0 | 0 | 28 | held on two; 000 to 011 predicted 15 to 24 |
| all_120 | plain | 29 | 20 | 12 | held |
| all_120 | filtered | 29 | 18 | 11 | held |
| all_80 | plain | 30 | 13 | 4 | swing-up predicted 20 to 28, 000 to 011 5 to 14 |
| all_80 | filtered | 30 | 19 | 2 | 000 to 011 predicted 8 to 18 |

What it shows:

- **On the 80 Hz belt the filtered fit recovers nearly everything the true constants gave**: 101 to 111 from 15 to 27 (29 with the true constants), 000 to 011 from 20 to 25. The leftover mismatch falls from 0.35 to 0.07.
- **It does no harm on the rigid plant** (29, 29, 28 against 30, 29, 29).
- **At 50 Hz it rescues 000 to 011 completely (28, from 18) and the motions that end at 111 not at all (0 and 0).** Those 60 failures are again the links oscillating outside the band in the hold with the cart on the track (59 of 60), with a fit that is now good (leftover mismatch 0.02). So at 50 Hz the hold at all-up is what fails, not the fit and not holds in general: the hold at 011 is fine there. This fits probe 24's reading of 35 Hz and narrows it to the loop around the upright target.
- **With every typical effect and a 120 Hz drive, the rig keeps the swing-up (29) and loses a third of 101 to 111 (20) and more than half of 000 to 011 (12).** The filter changes nothing there (18 and 11), as predicted: what is left is the encoder error and the motor's cogging and ripple, which alone cost about as much (19 and 19; 22 and 18).
- **With every effect and an 80 Hz drive the hold at 011 all but collapses (4 plain, 2 filtered)**, where the 80 Hz belt alone gives 20 and 25 and the other effects with a stiffer drive give 12. Twenty-two of the 54 failures are links outside the band, not the cart at a track end. The effects compound at 011 and I did not predict it. The swing-up, oddly, is 30 of 30 on this plant with either fit.

**What it means, by the rule written before the run:** the filtered fit scores 27 on 101 to 111 on the 80 Hz belt and does not lower `parity`, so it is the recommended fit (`--fit lowpass_hz=25`; still off by default so that earlier commands reproduce their results). The drive requirement of probe 23 becomes: 80 Hz or above with the filtered fit, for a rig whose only fault is the drive. It does not rescue the swing-up at 50 Hz, so the true-constants run at 50 Hz is not needed to know that the loop is the limit there. And `all_120` loses half of the fragile transitions with either fit: a stiff drive is necessary and not sufficient. Between this method and the typical rig there are now two named things, the encoders' angle-dependent error and the motor's position-dependent force, and probe 25's scratch work says neither can be had from the 2 s calibration as it is (the encoder error is not pinned down by it; a longer run does not average the force out). Each needs its own measurement: for the encoders, readings at known configurations or a slow full turn of each joint; for the motor, a slow constant-speed pass of the cart. Also open: why the effects compound at 011 on the 80 Hz drive, and a hold at all-up that tolerates a 50 Hz drive. 30 rigs per point, one seed; differences of 3 or 4 are not findings.

## Observation (2026-12-13): the unbroken run on the stage 6 base rig

Not a probe: no prediction was written before the first run. `scripts/score_recovery.py` and that run are GPT-6 Astra's, made in the owner's session; the matched arm on all 60 rigs and this entry are Claude's. It bears on the limit stated in the observation of 2026-12-09 and on probe 21.

**Setup.** The stage 6 base rig on `mid`, seed 21, the 60 rigs of the base point, 000 to 111 only. Each rig, with no reset anywhere: the 2 s calibration from hanging at rest; the calibration's cart loop holds the cart at the centre until every link has stayed within 30 degrees of hanging through two windows of 1 s (the fit's offsets removed from the readings; 600 s allowed); the hold at all-down, designed for the fit with the integral state and the offsets as in stage 6, for 10 s; then the replanned swing-up from that state, scored by the stage 6 rule. Links that went over the top are handled by moving the reference by whole turns, not the plant. Three arms on each rig: continuous (the above), reset (the stage 6 trial: from rest, with the trial's own disturbance stream), and matched (from rest, with the disturbance stream the continuous swing-up had, pushes in progress included). Simulated time does not include the fit or the replan.

**Result.**

| | Astra's run | Claude's run |
|---|---|---|
| the links come within 30 degrees | all 60; 16 to 131 s, median 78 s, 11 over 100 s | the same |
| the hold at all-down, 10 s | no failure; cart peak 0.09 to 0.47 m of 0.75 | the same |
| 000 to 111, continuous | 59 of 60 (57 with the cart judged) | 59 of 60 (56) |
| 000 to 111, reset | 60 of 60 (57) | 60 of 60 (57) |
| 000 to 111, matched | rig 30 only: fails | 59 of 60 (57) |

The reset arm is the stage 6 base point's own figure for this transition, 60 of 60 (57). A rig starts its swing-up 28 to 143 s after the calibration starts (median 90 s). The fit and the replan took 17 s of computing (median; 29 s at most), less than the wait on every rig.

The one continuous failure is rig 30 in both runs, a band failure (5.88 and 5.78 degrees). From rest with the same disturbances it fails as well (5.24 and 5.21); from rest with the trial's own it passes (2.89 and 3.06).

**The matched arm on all 60.** Astra ran it on rig 30. Before running the rest I told the owner what I expected, in the session and not in a commit: continuous 59 and matched 59, both failing on rig 30 only, no rig passing one and failing the other, and a mean difference in hold error between -0.2 and +0.3 degrees. All of it held. Continuous minus matched, hold error over the 60 rigs: mean -0.01 degrees, standard deviation 0.29, median size 0.07, largest 1.19 (rig 53, the continuous run the better one). With the cart judged, rig 2 fails continuous only, on the mean cart speed of the last second (0.104 m/s against the 0.10 limit; 0.096 matched).

**Two machines.** Astra's run was in WSL and mine in a Linux virtual machine on the same computer, with the lock file's versions of JAX, NumPy, SciPy and CasADi, on the CPU. They are not the same to the last bit. The wait and the cart peak in the hold are identical on all 60 rigs; the hold errors after the swing-up are identical on 35 and differ on 25, by up to 1.0 degree continuous and 1.4 reset. No rig changes between pass and fail under the links-only rule; rig 2 does with the cart judged. So a figure this close to a limit can move with the build of the solver, and the two columns above are kept apart.

What it shows:

- **On this rig the reset costs nothing that 60 rigs can show.** With the disturbances held the same, starting from the caught state and starting from rest differ by a hundredth of a degree on average and agree on every rig. The one failure is the pushes.
- **The hold at all-down catches every rig here.** Probe 21 lost 5 of 60 at this step on the first rig.
- **The cost is the wait:** about a minute and a half before the first motion, set by how long the links take to settle.

What it does not show: why the hold works here and failed in probe 21. The rig (ten times the joint friction, links ten times heavier, a 5 kg cart), and the hold (the integral state, the offsets removed) changed together between the two. One rig, one seed, one transition, `mid` only.

Records: `out/recovery/base` (Astra), `out/recovery/matched/30.json` (Astra), `out/recovery/matched_claude_vm` (Claude). `scripts/score_recovery.py`, `tests/test_recovery.py`.

## Probe 26: is it the rig or the hold that catches the links?

Written 2026-12-13, before the run. Claude's, on the owner's word to take the observation above further.

**The doubt.** Probe 21 lost 5 of 60 rigs to the hold at all-down on the first rig. The observation above lost none on the stage 6 base rig. Two things changed between them: the rig, and the hold, which stage 6 gave the integral of the cart's position error and the encoder offsets read at rest. Which of the two catches the links decides whether a light rig can do the unbroken sequence.

**Setup.** Probe 21's rigs: `mid`, joint friction 0.02, the grade's own links and cart, seed 1 split into 120 keys, the first 60. `scripts/score_recovery.py` with its rig options, the sequence of the observation above; the fit is made from each rig's own 2 s calibration, not read from probe 14's records. Two arms on the same rigs, both in the virtual machine of the observation, three processes:

- plain hold (`--plain-hold --catch-only`): the tracker as probe 21 had it, up to the end of the 10 s hold. `out/probe26/plain_hold`.
- stage 6 hold: the whole sequence with the swing-up, continuous and from a reset. `out/probe26/stage6_hold`.

**What was seen first.** Rigs 0 and 1 were run in both arms as a check of the options, into a scratch folder. All four were caught. The cart's peak in the hold was 0.53 m on both rigs with the plain hold and 0.26 m on both with the stage 6 hold. Rig 0 repeats probe 21's record (wait 80 s, peak 0.533 m). Rig 1 does not: it waits 99 s here and waited 77 s there (peak 0.53 m against 0.40). Probe 21 ran on another machine, and through a minute of free swinging the last bits matter, so the plain arm repeats probe 21 as a distribution and not rig by rig.

Before that check I expected the stage 6 hold to change little and the failures to stay. The halved cart peak changed my mind, and the prediction below is made knowing it.

**Prediction.** Plain hold: 3 to 8 of 60 fail in the hold (probe 21: 5), not necessarily probe 21's rigs; median wait 90 to 115 s. Stage 6 hold: 0 or 1 fail in the hold, every rig the plain hold loses is caught, and the median cart peak is under 0.35 m. The swing-up then scores 57 or more of 60 continuous and 59 or 60 from a reset.

**What each outcome means.** If the plain hold loses 3 or more and the stage 6 hold at most 1: the hold is what catches the links, the base rig's weight and friction were not needed for it, and the one change to the hand-over that probe 21 left open is the stage 6 hold. The unbroken sequence then works on the first rig on `mid`, at whatever the swing-up scores. If the stage 6 hold loses within 2 of the plain hold: the rig is the reason, and the hand-over on a light rig is still open. If the plain hold loses 1 or none: this script on this machine does not repeat probe 21's failures, and the comparison says nothing about them until the difference is found. Which of the hold's two changes does it, the integral state or the offsets, is not separated. One seed, one transition, `mid` only.

**Result (2026-12-13). The hold is what catches the links. With the stage 6 hold all 60 of probe 21's rigs are caught, and all 60 swing up with no reset.**

| | plain hold | stage 6 hold |
|---|---|---|
| wait until the links are within 30 degrees | all 60; 21 to 237 s, median 105 s | the same, but for 1 to 3 s on nine rigs |
| the hold at all-down, 10 s | drives the cart into a track end on 5 rigs: 29, 40, 50, 52 and 59 | no failure |
| cart peak in the hold (the track end is at 0.75 m) | median 0.50 m | 0.10 to 0.45 m, median 0.31 m |
| 000 to 111 from that state | not run | 60 of 60 (57 with the cart judged) |
| 000 to 111 from a reset | not run | 60 of 60 (60) |

Against the prediction: every figure held. The plain hold lost 5 (3 to 8 predicted) after a median wait of 105 s (90 to 115); the stage 6 hold lost none (0 or 1), caught the five the plain hold loses, and kept the median cart peak at 0.31 m (under 0.35); the swing-up scored 60 continuous (57 or more) and 60 from a reset (59 or 60). Counted as right, with the note above that it was made after seeing two rigs. The caution about the machine was not needed for the failures: the five rigs are probe 21's five, after the same waits. The wait does differ from probe 21's on four other rigs (1, 22, 37 and 46), and the cart peak agrees on 40 of the 60.

What it shows:

- **The hold decides it, not the rig.** On the five rigs the plain hold loses, the stage 6 hold's cart peaks at 0.41 to 0.45 m. The base rig's heavier links and cart and its friction were not what made the observation's hold work.
- **The swing-up does not care that there was no reset,** as in probe 21 and the observation. Hold error at 111: median 3.0 degrees continuous and 2.8 from a reset, on different disturbance streams.
- **Three rigs fail the cart rule in the continuous run only** (10, 11 and 27: a mean cart speed of 0.12 m/s over the last second, against the 0.10 limit). Run afterwards, with no prediction, as the observation did for its one failure: from rest under the same disturbances all three fail it the same way (0.11 to 0.12 m/s; `out/probe26/matched_three`). So that is the pushes too.
- **The wait is still the cost.** A rig starts its swing-up 33 to 249 s after the calibration starts, median 117 s.

**What it means, by the rule written before the run:** the plain hold loses 5 and the stage 6 hold none, so the hold is what catches the links, and the one change to the hand-over that probe 21 left open is the hold stage 6 already has. The unbroken sequence works on the first rig on `mid`: 60 of 60 for the swing-up. Not separated: which of the hold's two changes does it. Not done: probe 21's other two motions (000 to 101, then 101 to 111), `lab`, a second seed, and the chain of 20 from the unbroken start that probe 21 named as its next step. One seed, one transition, `mid` only.

Records: `out/probe26/plain_hold`, `out/probe26/stage6_hold`, `out/probe26/matched_three`.

## Probe 27: what the unbroken run still rested on

Written 2026-12-13, before the runs. Claude's, on the owner's word to finish this line of work.

**The doubt.** The observation above and probe 26 each rest on one seed, one grade and the swing-up alone, and probe 26 left the hold's two changes together. Four questions are left before "scored trials start from rest" can be replaced by a measured wait: does the base rig's result hold on its second seed; does the sequence work on `lab`, the grade of the README's figures; does the motion after the first one care; and which of the hold's two changes catches the links.

**Setup.** `scripts/score_recovery.py`, the sequence of the observation above, the stage 6 hold and tracker unless said, 60 rigs an arm, in the same virtual machine. Records under `out/probe27/`.

| Arm | Rig and rigs | What is run |
|---|---|---|
| `base_seed22` | stage 6 base rig, `mid`, seed 22 (the base point's second seed) | 000 to 111, continuous and from a reset |
| `first_lab` | first rig (joint friction 0.02), `lab`, seed 1 split into 120, the first 60 (probe 17's rigs) | 000 to 111, continuous and from a reset |
| `first_mid_route` | first rig, `mid`, seed 1 split into 120, the first 60 (the rigs of probes 21 and 26) | 000 to 101, then 101 to 111 from where that ended; each also from a reset |
| `integral_only` | as `first_mid_route` | the catch alone, hold with the integral state and without the offsets |
| `offsets_only` | as `first_mid_route` | the catch alone, hold with the offsets and without the integral state |

From a reset, earlier runs give: `base_seed22` 60 of 60 (stage 6); `first_lab` 60 of 60 (probe 17, with the tracker from before stage 6, so the reset arm here is not a repeat of it); 000 to 101 and 101 to 111 on `mid` 60 and 59 of 60 (probe 21, rig 13 failing the second).

**What was seen first.** As a check of the new options, into a scratch folder: rigs 0 and 1 of `first_mid_route` passed both motions in both arms, and rig 0 of `first_lab` passed (wait 37 s, cart peak in the hold 0.16 m).

**Predictions.**

| Arm | Wait, median | Hold failures | Continuous | From a reset |
|---|---|---|---|---|
| `base_seed22` | 65 to 90 s | none | 58 to 60 | 59 or 60 |
| `first_lab` | 30 to 70 s | none | 59 or 60 | 60 |
| `first_mid_route`, 000 to 101 | 105 s (probe 26's) | none | 59 or 60 | 60 |
| `first_mid_route`, 101 to 111 | | | 57 or more of those that get there | 58 to 60 |
| `integral_only` | | 0 or 1; median cart peak under 0.35 m | | |
| `offsets_only` | | 4 to 6; median cart peak 0.45 to 0.55 m | | |

Reasoning. Nothing so far has shown the swing-up caring how it was started, so the three sequence arms should sit within two of their reset counts. `lab` has the longer track and the finer encoders, and its one rig settled in half the time. The offsets on `mid` are a small fraction of a degree and a hold that is told them should behave as one that is not, so I expect the integral state to be the change that keeps the cart in. If 101 to 111 loses a rig I expect rig 13.

**What each outcome means.** If the three sequence arms have no hold failure and each continuous count is 57 or more and within 3 of its reset count: no reset is needed on either rig or either grade tried, for the first motion or the one after it, and the limit is restated as the wait. If an arm falls short, that arm is the limit and is stated as one. Of the two hold arms, the one with at most 1 failure names the change that catches the links; if both have, either is enough; if neither has, it takes both.

**Not run, and why.** The chain of 20 from the unbroken start, which probe 21 named as its next step. After its first motion such a chain is the chain already scored from a reset (probe 18 and stage 6), each motion starting from the hold the last one ended in. `first_mid_route` tests that hand-on once, directly. Seven of 56 transitions start at 000 and two of them are scored here.

**Result (2026-12-13). No arm needs the reset, and the integral state is what catches the links.** Successes of 60; with the cart judged in brackets; 14 of 16 predicted cells held.

| Arm | Wait | Hold failures | Continuous | From a reset | Prediction |
|---|---|---|---|---|---|
| `base_seed22` | 23 to 139 s, median 77 s | none (cart peak 0.25 m median, 0.44 most) | 60 (58) | 60 (58) | held |
| `first_lab` | 18 to 191 s, median 88 s | none (0.23 m median, 0.44 most, of 1.0) | 58 (57) | 60 (57) | wait predicted 30 to 70 s, continuous 59 or 60 |
| `first_mid_route`, 000 to 101 | 21 to 237 s, median 105 s | none (0.31 m median, 0.45 most) | 60 (60) | 60 (60) | held |
| `first_mid_route`, 101 to 111 | | | 58 of 60 (56) | 59 (58) | held |
| `integral_only` | | none; cart peak 0.26 m median | | | held |
| `offsets_only` | | 6: rigs 29, 34, 40, 50, 52, 59; cart peak 0.53 m median | | | held |

The reset count of `base_seed22` is stage 6's own for that seed, 60 (58).

The continuous failures, each run again afterwards from rest under the same disturbances, with no prediction, as the observation did:

- `first_lab`, rigs 28 and 35: band failures at 5.56 and 5.47 degrees. From rest with the same disturbances, 5.56 and 5.46: the pushes. From rest with the trial's own, 3.30 and 1.92.
- 101 to 111, rig 13: the plant fails in both arms, as it did in probe 21.
- 101 to 111, rig 31: 5.07 degrees, outside the band by less than a tenth. From rest at 101 with the same disturbances, 4.90, inside it by a tenth. The pushes take it to the edge and the start decides the side. Under the links-only rule this is the one trial in all of these runs where the start made the difference.

What it shows:

- **The second seed repeats the first on the base rig.** 60 of 60 either way, no hold failure, the same wait.
- **`lab` does the sequence too, and I was wrong about its wait.** One rig had settled in 37 s; the 60 take 88 s (median) and 25 of them more than 100 s, no faster than `mid`. On two rigs (waits of 19 and 20 s) the links had settled before the fit and the replan were computed, so there the computer is what the rig waits for.
- **The motion after the first does not care either.** 101 to 111, starting from the hold that the first motion ended in, scores 58 against 59 from rest.
- **The integral state alone keeps the cart in; the offsets alone do nothing.** Without the integral state the hold loses six rigs, the plain hold's five and rig 34, which the plain hold kept at 0.7497 m of the 0.75. With it, those six peak at 0.41 to 0.46 m.

**What it means, by the rule written before the runs:** the three sequence arms have no hold failure and their continuous counts (60, 58, 60 and 58) are each 57 or more and within 3 of the reset counts (60, 60, 60 and 59), so no reset is needed on either rig or either grade tried, for the first motion or the one after it. "Scored trials start from rest" is now a measured cost: a wait of one to two minutes for the links to settle (medians 77 to 105 s, the longest 237 s), once per rig, after which the motions score what they score from rest. The integral state has at most 1 failure and the offsets have six, so the integral state is the change that catches the links.

Still one seed an arm, and two of the seven motions that start at 000. Nothing has been tried to shorten the wait.

Records: `out/probe27/base_seed22`, `first_lab`, `first_mid_route`, `integral_only`, `offsets_only`, and the reruns in `lab_matched` and `route_matched_31`.

## Probe 28: the rest of the motions, a second seed, the chain, and a shorter wait

Written 2026-12-13, before the runs. Claude's, to close what probe 27 listed as not run.

**The doubt.** Four things were left: five of the seven motions out of 000 had not been started from the caught state; the first rig had one seed; the chain of 20 from the unbroken start, which probe 21 named, had been argued away and not run; and nothing had been tried on the wait.

**Setup.** `scripts/score_recovery.py`, the stage 6 hold and tracker, 60 rigs an arm. Records under `out/probe28/`.

| Arm | Rig and rigs | What is run |
|---|---|---|
| `move_001`, `move_010`, `move_011`, `move_100`, `move_110` | stage 6 base rig, `mid`, seed 21 | 000 to that target from the caught state, and from a reset |
| `first_mid_seed11` | first rig, `mid`, seed 11 split into 120, the first 60 (probe 16's rigs) | 000 to 111, continuous and from a reset |
| `chain_20` | base rig, `mid`, seed 21 | each rig's walk of 20 motions (stage 6 run 19's walks, 001 to 011 through 000), once from the caught state and once from rest; each stops at its first failure |
| `gate_45`, `gate_60`, `gate_90` | base rig, `mid`, seed 21 | the catch alone, with the hold switched on once the links are within 45, 60 or 90 degrees of hanging in place of 30 |
| `gate_full` | base rig, `mid`, seed 21 | the whole sequence with the swing-up, at the widest of those gates that loses at most 1 rig in the hold |

All in the virtual machine of the earlier runs but `chain_20`, which takes six or seven minutes a rig and runs in a cloud container, a third build; both of its arms come from the same run there.

From a reset, earlier runs give: 000 to 011 on the base rig 59 of 60 on this seed, and the other motions out of 000 57 or more (stage 6); 000 to 111 on probe 16's rigs 59 of 60, with the tracker from before stage 6; the chain 52 of 60 rigs finishing and 1,107 of 1,115 steps passing, seven of the eight failures at 011 (run 19).

**What was seen first.** As a check of the new options, into a scratch folder: rig 0's walk cut to three motions passed all three from the caught state, and its chain from rest failed the first, 000 to 011, at 5.27 degrees; 000 to 011 alone on rig 0 gave the same two results. With the gate at 45 degrees rigs 0 and 1 waited 40 and 14 s (81 and 46 at 30 degrees) and were caught with the cart peaking at 0.52 m on both (0.31 and 0.37 at 30).

**Predictions.**

| Arm | Hold failures | Continuous | From a reset |
|---|---|---|---|
| `move_001`, `move_010`, `move_100`, `move_110` | none | each 58 to 60, and within 2 of its reset count | each 58 to 60 |
| `move_011` | none | 56 to 60 | 57 to 60 |
| `first_mid_seed11` | none; median wait 90 to 120 s | 58 to 60 | 59 or 60 |
| `chain_20` | none | 46 to 56 rigs finish, within 5 of the chain from rest; 98.5% of steps or more | 48 to 56 rigs finish; 98.5% of steps or more |
| `gate_45` | 0 to 4; median wait 30 to 50 s; median cart peak 0.40 to 0.50 m | | |
| `gate_60` | 5 to 25; median wait 15 to 35 s | | |
| `gate_90` | 25 or more; median wait under 20 s | | |
| `gate_full` | as its gate | within 2 of its reset count | 60 |

Reasoning. Nothing yet has made a motion care how the rig got to its start, so the moves and the chain should sit beside their reset arms, with 011 the place they lose trials. The hold's cart peak grew from 0.3 to 0.5 m between 30 and 45 degrees on two rigs; the worst rig at 30 degrees peaks at 0.47 m, so at 45 I expect the worst few to reach the track end, and most to at 60. So I expect the wait can be cut by about half and not much further without a different hold.

**What each outcome means.** If every move and the second seed are within 3 of their reset counts with no hold failure: the first motion out of the catch is settled for all seven targets on the base rig and for two seeds on each rig. If the chain from the caught state finishes within 5 rigs of the chain from rest: the argument that it is the same chain after its first motion stands, now with a run behind it. For the gate: the widest gate that loses at most 1 rig, with the swing-up after it within 2 of its reset count, becomes the recommended gate and its wait the stated cost; if 45 degrees already loses more than 1, the gate stays at 30 and the wait can only be shortened by a hold built for large swings, which stays open.

**Result (2026-12-14). Every motion out of 000 and the chain of 20 score from the caught state what they score from rest, and the hold can be switched on at 45 degrees, which halves the wait.** Successes of 60, with the cart judged in brackets; 16 of 18 predicted cells held.

| Arm | Hold failures | Continuous | From a reset | Prediction |
|---|---|---|---|---|
| `move_001` | none | 60 (60) | 60 (60) | held |
| `move_010` | none | 60 (60) | 60 (60) | held |
| `move_011` | none | 59 (58) | 59 (59) | held |
| `move_100` | none | 60 (60) | 60 (60) | held |
| `move_110` | none | 60 (60) | 60 (60) | held |
| `move_101`, added afterwards | none | 60 (60) | 60 (60) | no prediction of its own |
| `first_mid_seed11` | none; wait 35 to 200 s, median 103 s | 60 (58) | 59 (57) | held |
| `chain_20` | none | 51 rigs finish; 1,118 of 1,127 steps, 99.2% | 51 rigs finish; 1,110 of 1,119 steps, 99.2% | held |
| `gate_45` | none; wait 14 to 85 s, median 40 s; cart peak 0.36 m median, 0.61 most | | | cart peak predicted 0.40 to 0.50 m |
| `gate_60` | 3 (rigs 6, 18, 25); median wait 25 s; cart peak 0.45 m median | | | 5 to 25 failures predicted |
| `gate_90` | 28; median wait 12 s | | | held |
| `gate_full`, at 45 degrees | none | 59 (54) | 60 (57) | held |

`move_101` was not in the plan: 000 to 101 had been scored on the first rig in probe 27 and I had counted it as done, which on the base rig it was not. It was run after the other arms were in, with the other moves' prediction as the only one it can be held to. With it, and 000 to 111 from the observation and probe 27, that is all seven motions out of 000 on the base rig.

- **000 to 011.** Rig 0 fails from a reset (5.27 degrees) and passes from the caught state; rig 30 fails from the caught state (6.75) and, run again from rest under the same disturbances, fails there too (6.91). Rig 30 is the rig whose swing-up failed in the observation, under the same stream.
- **The second seed of the first rig.** Rig 6 fails from a reset (6.97 degrees) and passes continuous.
- **The chain.** Both arms lose nine steps, seven into 011 and two into 111, all of them the links outside the band in the hold; stage 6's run 19 had 52 rigs, 1,107 of 1,115 steps, seven into 011 and one into 111. No rig fails in both arms: 42 finish both, nine only the chain from the caught state and nine only the chain from rest. All 60 first steps pass from the caught state and 59 from rest. Rigs 0 to 27 ran in the cloud container and 28 to 59 in the virtual machine, both arms of a rig on the same one (25 and 23 of 28 finish in the container, 26 and 28 of 32 in the virtual machine). `MACHINES.md` in the record folders of `chain_20` and `move_110`, which ran in the container whole, says so.
- **The gate.** At 45 degrees every rig waits less than at 30, by 39 s (median): the wait is 40 s against 78 s, and a rig starts its swing-up 26 to 97 s after the calibration starts (median 52 s) where it was 28 to 143 s (median 90 s). The hold catches all 60 with the cart at most 0.61 m out, of 0.75. I had expected the worst few rigs to reach the track end at 45 degrees and they do not; three do at 60, fewer than I expected, and half do at 90. The swing-up after a 45 degree gate scores 59 against 60 from a reset. Its one failure (rig 17, 6.40 degrees) and its five further rigs that fail the cart rule were run again from rest under the same disturbances, and all six fail the same way there (6.36 degrees; mean cart speeds of 0.10 to 0.11 m/s against the 0.10 limit): the pushes.

**What it means, by the rule written before the runs:** every move and the second seed are within 3 of their reset counts with no hold failure, so the first motion out of the catch is settled for all seven targets on the base rig and for two seeds on each rig. The chain from the caught state finishes on as many rigs as the chain from rest, so the argument that it is the same chain after its first motion now has a run behind it. And 45 degrees is the widest gate tried that loses at most 1 rig, with the swing-up after it within 2 of its reset count, so it is the recommended gate on the base rig (`--gate-deg 45`; the default stays 30 so that earlier commands reproduce their results) and the stated cost of having no reset there is a wait of 40 s (median), 85 s at most.

The limits of these runs: one seed for the moves, the chain and the gate; the gate was tried on the base rig only, in steps of 15 degrees, so where between 45 and 60 it starts to fail, and what the first rig or `lab` allow, are not known. Shortening the wait further takes a hold built for swings of more than 45 degrees.

Records: `out/probe28/`, one folder an arm, and the reruns in `gate_full_matched` and `move_011_matched`.

## Probe 29: the 45 degree gate on the other rig, the other grade and the other seed

Written 2026-12-14, before the runs. Claude's.

**The doubt.** Probe 28 found that the hold can be switched on at 45 degrees on the base rig, on one seed. The first rig is lighter and its joints have a tenth of the friction, `lab` has another track and other electronics, and one seed is one seed.

**Setup.** `scripts/score_recovery.py --gate-deg 45`, the whole sequence with the swing-up, continuous and from a reset, 60 rigs an arm, in the virtual machine. Each arm is on the rigs of a run already made at 30 degrees, so the waits compare rig by rig. Records under `out/probe29/`.

| Arm | Rigs | At 30 degrees |
|---|---|---|
| `first_mid_45` | first rig, `mid`, seed 1 (probe 26) | median wait 105 s, cart peak 0.31 m median and 0.45 most, 60 continuous and 60 from a reset |
| `first_lab_45` | first rig, `lab`, seed 1 (probe 27) | 88 s, 0.23 m and 0.44 of 1.0, 58 and 60 |
| `base_seed22_45` | base rig, `mid`, seed 22 (probe 27) | 77 s, 0.25 m and 0.44, 60 and 60 |

**Predictions.**

| Arm | Hold failures | Wait, median | Continuous | From a reset |
|---|---|---|---|---|
| `first_mid_45` | 0 or 1 | 50 to 70 s | 58 to 60 | 60 |
| `first_lab_45` | none | 40 to 60 s | 57 to 60 | 60 |
| `base_seed22_45` | 0 or 1 | 35 to 45 s | 58 to 60 | 60 |

Reasoning. On the base rig the wider gate raised the cart's peak by about 1.3 times, median and largest alike. The same factor on these arms' largest peaks gives about 0.6 m, inside every track. The base rig's wait halved; the first rig's links lose their swing more slowly, so I expect a little less than half there.

**What each outcome means.** An arm that loses at most 1 rig in the hold, with its swing-up within 2 of its reset count, takes the 45 degree gate. If all three do, 45 degrees is the recommended gate on both rigs and both grades and the wait it gives is the stated cost of having no reset. An arm that does not keeps 30 degrees, and is said to.

**Result (2026-12-14). All three arms take the 45 degree gate; it costs one rig in the hold on the base rig's second seed.** Successes of 60, with the cart judged in brackets; 10 of 12 predicted cells held.

| Arm | Hold failures | Wait | Cart peak in the hold | Continuous | From a reset | Prediction |
|---|---|---|---|---|---|---|
| `first_mid_45` | none | 14 to 128 s, median 46 s (105 s at 30 degrees) | 0.27 m median, 0.60 most | 60 (58) | 60 (60) | wait predicted 50 to 70 s |
| `first_lab_45` | none | 16 to 101 s, median 35 s (88 s) | 0.28 m median, 0.56 most, of 1.0 | 60 (60) | 60 (57) | wait predicted 40 to 60 s |
| `base_seed22_45` | 1: rig 29 | 18 to 72 s, median 40 s (77 s) | 0.36 m median | 58 (58) | 60 (58) | held |

- **The wait falls by more than half on the first rig**, where I expected a little less than half: by 57 s (median, rig by rig) on `mid` and 50 s on `lab`, against 39 s on the base rig. Every rig waits less than at 30 degrees but two on `lab`.
- **Rig 29 of the base rig's second seed is lost in the hold.** At 45 degrees its hold is switched on 22 s after the calibration and the cart reaches the track end; at 30 degrees it waited 67 s and the cart peaked at 0.16 m. On the first seed the largest peak at 45 degrees was 0.61 m, so on this rig the 45 degree gate is one rig in 120 from free.
- **The other continuous failure there is the pushes.** Rig 3 ends at 5.98 degrees; from rest under the same disturbances, run afterwards, 6.00.
- A rig starts its swing-up 26 to 140 s after the calibration starts on the first rig on `mid` (median 58 s), 28 to 113 s on `lab` (median 47 s) and 30 to 84 s on the base rig's second seed (median 52 s).

**What it means, by the rule written before the runs:** each arm loses at most 1 rig in the hold and its swing-up is within 2 of its reset count (60 and 60, 60 and 60, 58 and 60), so 45 degrees is the recommended gate on both rigs and both grades. With it the cost of having no reset is a wait of 35 to 46 s (median, over four sets of 60 rigs; the longest 128 s) in place of 77 to 105 s, and about one base rig in a hundred lost to the hold where 30 degrees lost none. The script's default stays at 30 degrees so that earlier commands reproduce their results.

One seed for the first rig and for `lab` at this gate, the swing-up only, and no gate between 45 and 60 degrees.

Records: `out/probe29/`, and the rerun of rig 3 in `base_seed22_45_matched`.
