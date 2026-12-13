# Stage 6: where identify-then-plan stops working

Final report of stage 6, 2026-12-13. The plan, every prediction as it was written before its run, and every result are in [plan.md](plan.md); the table of all points is [results.md](results.md), written from the trial records by `scripts/stage6.py report`. This report states what those runs establish and what they do not.

## The question and the method

Stages 1 to 5 ended with one method that works in this simulator: run the cart for 2 seconds and record it, fit the simulator's constants to the record, plan each motion again for the fitted rig, and follow it with a classical tracker. Stage 6 asks where that stops working when the hardware is changed one figure at a time.

- **The base rig.** Three links of 0.8, 0.75 and 0.2 kg, joint friction 2e-4 N m, on a 5 kg cart with about 200 N of force, `mid` electronics (16 bit encoders, 1 kHz, 2 ms delay, 2 ms motor lag, parts within 5% of the drawing), a 2 second calibration, and a hold that returns the cart to the centre. It is heavier and has more friction than the rig of stages 1 to 5, to be closer to rigs people build. It is not a measured rig.
- **A point.** 60 simulated rigs, each with its own parts, pushes and encoder offsets, on seed 21. Each rig is calibrated once and then does each scored transition from rest.
- **A trial passes** when every link ends within 5 degrees of the target and stays there for 10 seconds without the cart reaching a track end. A stricter rule is recorded as well: the cart within 0.10 m of the centre and averaging under 0.10 m/s over the last second.
- **A transition passes** at 57 of 60 or more (95%). Pooled figures carry a 95% interval that treats each rig as a cluster.
- **Predictions** were written and committed before each run. The predictions that were wrong are listed at the end; they are where the project learned something.

## What holds

**The 49 three-link transitions that do not end at 011 pass, on two seeds, without exception.** Each scores 57 of 60 or more on both seeds; together they give 5,869 of 5,880 trials on 120 rigs (99.8%, 99.7 to 99.9).

**The seven that end at 011 succeed 95.0% of the time as a group, and no better.** With 001 to 011 done as a route through 000 (its direct motion scores 31 and 36 of 60), the seven give 798 of 840 on the two seeds (90.7 to 97.4). On the first seed all seven reached the bar, which is where "all 56 are reachable" came from; on the second seed one of the seven did. The section on the weak case below says why.

**Transitions can be chained.** Sixty rigs each did a random walk of 20 transitions, each starting from the state the last one ended in. 52 finished all 20, and 1,107 of 1,115 chained transitions succeeded (99.3%, 98.6 to 99.6). A chained transition is no harder than one from rest.

**The same rig on better hardware is at least as good.** On `lab` the eight scored transitions give 420 of 420 and 59 of 60 for 000 to 011, and the stricter cart rule fails no trial.

**One and two links pass everything on `mid` and `lab`:** 835 of 840 on `mid` and 840 of 840 on `lab`, over all 14 transitions. With one and two links the uncalibrated controller does as well; the calibration is what three links need. On the base rig without it, none of the eight scored transitions passes (3 to 54 of 60).

## Where it gives

Each row changes one figure from the base. Counts are of 60, for 000 to 111, 101 to 111, 111 to 000, and then 000 to 011.

| axis | holds at | gives at | what fails |
|---|---|---|---|
| encoder resolution (base 16 bits) | 15 bits: 60, 59, 60; 56 | 14 bits: 60, 48, 60; 45. 12 bits: 58, 19, 54; 13 | the cart reaches the track end |
| joint friction (base 2e-4 N m) | 3e-4 N m: 60, 60, 60; 55 | 5e-4 N m: 51, 50, 60; 38 | links leave the band in the hold |
| size of random pushes (base 0.05 of the reference load) | the base: 60, 60, 60; 59 | 1.5 times: swing-up 53, 000 to 011 36. Twice: 32, 31, 60; 18 | links leave the band in the hold |
| the cart against the links | 5 kg under 1.75 kg of links, with 82.5 or 202.5 N: 011 at 56 and 59 | 1 kg with light bearings: 011 at 19 and 13. 2 kg with heavy bearings: 30 | the cart runs to the track end holding 011 |
| parts off the drawing (base 5%) | 20%: 60, 59, 60; 53 | not reached | a few holds at 011 |
| fixed encoder offset (base 0.05 degrees) | 0.5 degrees: 60, 60, 60; 58 | not reached | nothing |
| command delay, told to the controller (base 2 ms) | 15 ms: 60, 60, 60; 53 | not reached; the simulator cannot hold more than 15 ms | only holds at 011 |
| motor lag, told to the controller (base 2 ms) | 30 ms: 60, 60, 60; 49 | not reached | only holds at 011 |
| hardware grade | `mid`, `lab` | `hobby`: one link 46 and 43 of 60; one of twelve two-link transitions passes | the planner refuses the motion for the fitted rig |

In words:

1. **What the controller reads is the tightest figure.** One bit of encoder resolution is the whole margin: the base's 16 bits hold, 15 bits hold all but the hold at 011, and at 14 bits a fifth of the trials from 101 to all-up end with the cart at the end of the track. The `hobby` grade's 12 bits would stop three links on this rig by themselves.
2. **What the controller is told about its own timing does not limit it.** Fifteen milliseconds of delay and thirty of motor lag, each many times the base, cost nothing on the swing-up or the swing-down.
3. **How far the parts are from the drawing does not matter**, up to four times the grade's figure, and neither does a fixed encoder offset once the calibration has read it at rest. This is what the calibration is for, and it does it.
4. **Friction and pushes have near limits.** Joint friction can rise by half before the bar is lost. Pushes one and a half times the base size lose it, and the push size is an invented figure, not a measured one, so every result here is conditional on it.
5. **The cart must be heavy against the links, and why is not understood.** A 5 kg cart holds 011 and a 1 kg cart does not, whatever the motor. Run 13 took mass, bearing friction and force limit apart and no single ratio explains the pattern.
6. **`hobby` fails before the motion starts.** With one link, a fifth of the rigs get a fit the planner cannot plan for. Of the 691 `hobby` trials that did run, 690 passed.

## The weak case is always the same one

Holding 011 (bottom link down, the top two up) sits close to the 5 degree band on every rig tried. It is what fails first along every axis that wears down gradually (delay, lag, spread, friction), it accounts for seven of the eight failed steps in the chains, and it decides the second seed of the 56.

It is a property of the rig, not of the motion that gets there. On seed 22 the six direct transitions into 011 lose 30 trials of 360, and 22 of those are four rigs that fail from five or six of the six starts, each ending 5.2 to 6.4 degrees out. On seed 21 the same six lose 6 trials, on two rigs. So a seed with two such rigs in 60 passes every transition into 011 (59, 58, 59, 59, 60, 59) and a seed with four or five passes one (54, 55, 55, 57, 53, 56). Over the 120 rigs the six give 684 of 720, 95.0% (90.5 to 97.4): three of them reach 95% of 120 and three stop at 113. The route for 001 to 011 scores what its last leg scores, 59 and 55.

Nothing in stage 6 changes that hold. A result that needs 011 held should count on about 19 trials in 20, not 99 in 100, and on roughly one rig in twenty that holds it just outside the band from most starts.

The stricter cart rule fails trials almost only at all-up, where the cart is still moving a little at the end (about 3 of 60 on the base, on the same few rigs from every start; more with a coarser encoder or a slower motor). It fails none on `lab`.

## What this does not establish

- **Nothing here is hardware.** Every rig above is this simulator with different numbers, and the fit, the planner and the tracker share its equations. The project's second, independent simulator (probes 22 to 25 in [../method-search/probes.md](../method-search/probes.md)) shows what that hides: a belt drive that stretches defeats the method unless the drive is stiff. That result limits every figure in this report.
- **The push size, the joint friction and the cart's bearing friction are chosen figures**, and two of them are axes where the limit is near the base.
- **Most points are one seed of 60 rigs and four of the eight transitions.** Only the base has two seeds and all 56, and the second seed moved its result into 011 from seven of seven passing to one of seven. A sweep point's count for 000 to 011 carries that much seed-to-seed play. An edge quoted as "between 15 and 14 bits" is located to that precision on one seed.
- **Causes not separated:** why a coarse encoder sends the cart to the track end (the fit, the plan and the tracker all read the same quantized angles); which of `hobby`'s figures spoils its fits; why a light cart runs away holding 011; why the planner's direct motion from 001 to 011 diverges on half the rigs.
- **Axes not run:** an encoder error that varies with angle, the control rate, the force limit and track length, link length, actuator error the model has no term for, and the length of the calibration. They are listed in the plan's table of axes.
- **Not run for want of a GPU:** a learned controller trained on the identified model, the recipe Koo et al. (2026) used on a real triple pendulum. It is written in the plan as a probe.

## Predictions that were wrong

Kept because they are the checks that could have gone the other way.

| run | predicted | found |
|---|---|---|
| 1 | 000 to 011 at 48 to 58 of 60 on the first base rig | 19: the 1 kg cart runs off the track. The base became the 5 kg cart |
| 3 | pushes at twice the base size cost 3 to 15 points over three transitions | they cost 28: 36 and 34 of 60 into all-up |
| 14 | failures into 011 are holds outside the band | 001 to 011 fails by the cart reaching the track end during the motion |
| 16 | 14 bit encoders change nothing | the bar is lost at 14 bits |
| 16 | 8 ms of delay loses a transition into all-up | nothing is lost there up to 15 ms |
| 16 | 30 ms of motor lag loses the transitions into all-up | both at 60 of 60 |
| 17 | one link passes on `hobby`, eight of twelve two-link transitions pass | one link fails; one of twelve passes |
| 20 | on the second seed three to five of the six direct transitions into 011 pass | one passes; the pooled rate was as predicted (91.7%) but spread evenly under the bar |
| 20 | the route for 001 to 011 loses only holds outside the band | two of its five losses are the cart at the track end |

## Where the records are

Trial records are not in the repository (`out/` is ignored); each point is repeated with the command given under its run in the plan, and the libraries the runs used are under `data/`. `scripts/stage6.py report` rebuilds [results.md](results.md) from the records.
