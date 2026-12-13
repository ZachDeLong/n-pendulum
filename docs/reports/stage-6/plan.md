# Stage 6: sensitivity sweeps

Written 2026-12-10 after the owner's decisions of that date, before any run of it. Predictions are written here before their runs, as in `../method-search/probes.md`; results go under them when the runs finish, and the tables are written by `scripts/stage6.py report` into `results.md`.

## The question

Starting from a rig on which identify-then-plan works, change one thing about the hardware at a time and find where three-link success collapses. The controller is rebuilt at each value: each rig is identified, its motion planned again and its tracker designed, which takes seconds.

## The base point

| | |
|---|---|
| Rig | `params.BASE_RIG`: links of 0.8, 0.75 and 0.2 kg, joint Coulomb friction 2e-4 N m, joint viscous friction 1e-3 N m s, on a 5 kg cart (rulings 1 and 7; until the evening of 2026-12-10 the base had the grade's own 1 kg cart, and runs 1 to 6 below were made on it) |
| Grade | `mid` with the cart at five times its own: 5 kg, cart friction 5 N s/m and 2.5 N, 30 m/s² (202.5 N with these links), 16 bit encoders, 1 kHz, 2 ms delay, parts within 5% |
| Method | 2 s calibration from hanging at rest, constants fitted, the library motion planned again for the fit, classical tracker designed for the fit |
| Hold | with the integral of the cart's position error as a state, and the encoder offsets read at rest removed (ruling 3) |
| Trials | `full` realism, from rest, 60 rigs on seed 21 (no earlier decision used this seed) |
| Rules | recorded for every trial: links within 5 degrees for 10 s without a track end (`success`, the rule of every earlier figure), and the same with the cart within 0.10 m of the centre and under 0.10 m/s at the end (`success_cart`) |

What differs from the rig of probes 4 to 21: the links are ten times heavier and the joint friction ten times larger, which by itself changes nothing (the equations scale), but the cart and its friction are not ten times larger, so the links now weigh 1.75 kg on a 1 kg cart instead of 0.175 kg. That is a new rig and its libraries were planned for it (`data/references_jf0.2_lm10`, all 56 three-link transitions planned on `mid` at 2.5 s each).

## How a point is scored

Eight transitions, 60 rigs each: 000 to 111, 101 to 111, 111 to 000, 010 to 101, 110 to 001, 100 to 010, 011 to 100, and 000 to 011. The first seven are pooled and reported with a 95% interval. 000 to 011 is reported on its own, because holding 011 on `mid` is the known weak case (probes 9 to 12) and would set every pooled figure.

Per-transition pass counts are not used to locate a collapse: at 60 trials a transition whose true rate is 93% passes 57 of 60 four times in ten. A point "passes" when the pooled rate's interval lies above 95%, "fails" when it lies below, and is otherwise reported as its interval.

A first pass along an axis uses four of the eight (000 to 111, 101 to 111, 111 to 000, 000 to 011) to find where the rate changes; the eight are run at the base and at the last value that passes. All 56 are run only at the base and at the last passing value of each axis, and only once the axis is settled.

One reference column, at the base only: the same trials with the nominal plan and the nominal tracker, to show what identification buys.

## Axes

| Axis | Values | Needs | State |
|---|---|---|---|
| Friction dead zone: joint friction against link weight | joint friction 5e-4, 1e-3, 2e-3 and 5e-3 N m on the base links (dead zone of the last link 0.15, 0.29, 0.58 and 1.5 degrees; base 0.06) | a planned library at each value (about 20 minutes each for `mid`) | 5e-4 and 1e-3 run (run 6): the bar is lost between 2e-4 and 5e-4 |
| The cart's weight against the links' | carts of 1, 2, 5 and 10 kg under the base links | a planned library at each value | run (run 1c): holding 011 needs about 5 kg |
| Push size | 0.025, 0.10, 0.20 of the reference load (base 0.05) | nothing | planned below |
| Parameter spread | 10% and 20% (base 5%) | nothing | planned below |
| Encoder offset | up to 0.2 and 0.5 degrees (base 0.05) | nothing | planned below |
| Encoder resolution | 15, 14, 12 bit (base 16) | nothing | run (run 16): the bar is lost between 15 and 14 bits |
| Command delay, motor lag | 6, 8, 15 ms; 10, 30 ms (base 2 ms and 2 ms) | nothing | run (run 16): into all-up nothing is lost up to 15 ms and 30 ms; the hold at 011 wears down |
| Encoder error that varies with angle, and noise | 0.05 to 0.8 degrees | a change to the simulator's encoder model | not yet built |
| Control rate | 500 Hz, 250 Hz | a library at each rate | not yet written |
| Force limit, top speed, track length | | a library at each value | not yet written |
| Link length scale | down to 0.5 | a library at each value | not yet written |
| Actuator error the model does not have (force scale, lag and delay unknown to the controller) | | plant-side changes; a scratch check exists (review of 2026-12-10) | not yet built |
| Calibration length and amplitude | | nothing; probes 14 and 20 started it on the light rig | not yet written |

Also owed before the report, from the review: one and two links through identify-then-plan on every grade, three links on `hobby` beyond the swing-up, the base on `lab`, chains of 20 on the base rig, and the unbroken sequence (probe 21) on the base rig.

## Run 1: the base point

(Runs 1 to 6 were made while the base had the grade's own 1 kg cart. Their records are now the points `cart1` and `cart1_plain_hold`, and to repeat them the commands below take `--rig cart1`. The base on the 5 kg cart is run 7.)

`./dev python scripts/stage6.py run --point base`

**Prediction** (written before the run). The seven pooled transitions: 408 or more of 420 under the links-only rule (97%). 000 to 011: 48 to 58 of 60. With the cart judged, the pooled rate is at least 90%: the integral hold kept the cart within 8 cm in four trials on the light rig, but a push in the last second of a trial can leave the cart moving faster than 0.10 m/s, so some loss is expected. The nominal plan passes (57 of 60) on at most three of the eight transitions.

Why it could be wrong: nothing has been run on this rig. Its links outweigh its cart, which the light rig's never did, and the integral hold has not been scored under pushes.

**What each outcome means.** If the pooled rate is 97% or more: the heavier rig on a realistic cart behaves as the light one did, ruling 1's rig stands as the base, and the sweeps start from it. If it is clearly lower (interval below 95%): the cause is read from the records first (falls during the motion, the band, or the calibration leaving the track), and the same eight are run with `--rig light` on the same seed to tell the rig from the seed and from the new hold, before any sweep.

**Result (2026-12-10).** The seven pooled transitions: 420 of 420 under the links-only rule, so that part of the prediction held. 000 to 011: 19 of 60, far under the predicted 48 to 58, and the prediction is counted as wrong. With the cart judged the pooled rate is 403 of 420 (96.0%, interval 93.6 to 97.5), inside the prediction. The nominal plan passes on one of the eight (111 to 000, 60 of 60; the others 2 to 53 of 60), as predicted.

| | 000 to 111 | 101 to 111 | 111 to 000 | 010 to 101 | 110 to 001 | 100 to 010 | 011 to 100 | 000 to 011 |
|---|---|---|---|---|---|---|---|---|
| Identified and replanned, links-only rule | 60 | 60 | 60 | 60 | 60 | 60 | 60 | 19 |
| The same, cart judged | 52 | 52 | 60 | 60 | 59 | 60 | 60 | 18 |
| Nominal plan and tracker, same trials | 3 | 3 | 60 | 20 | 33 | 53 | 31 | 2 |

What the records show:

- **The heavier rig on the `mid` cart does the seven as the light one did**, with no failure in 420 trials. Its fits are as good as the light rig's (median error of the link masses 0.3 to 0.5%, lengths of links 1 and 2 0.1%, cart mass 0.3%).
- **The cart now stays at the centre.** Over the 439 successful trials its largest excursion in the hold window is 14 cm and it ends a median of 0.5 cm from the centre, against 10 to 50 cm of wander with the old hold on the light rig. All 17 pooled trials that fail the cart rule fail its speed figure only: the cart is within 5 cm and moving at 0.10 to 0.19 m/s at the last tick, 16 of them at all-up. The speed at one instant is a poor measure of "at rest"; the figure (Claude's) should become an average over the last second or be dropped. The owner's call.
- **000 to 011 fails in the hold, by the cart leaving the track.** All 40 plant failures reach a track end with the links far from the target; one trial fails the band. On the light rig the same transition failed by the band, not by falling (probes 9 to 12). The fits of the failed and the successful rigs do not differ.

By the rule written before the run, the cause comes before any sweep. Run 1b and run 2 are that.

## Run 1b: the light rig on the same seed, with the same hold

`./dev python scripts/stage6.py run --point light --rig light`

The light rig (links of 20 to 80 g, joints of 2e-5 N m, the `mid` cart) is, exactly, the base rig's links on a cart ten times heavier with ten times the force and ten times the cart friction: the equations scale. So this run is the base point with a 10 kg cart in place of the 1 kg one, on the same 60 rigs' draws, and it tells the cart from the seed and from the new hold.

Written after run 1 and before this run, with one exception: 000 to 011 was started first, as the fallback run 1 names, and stood at 15 of 16 when this was written.

**Prediction.** The seven pooled: 408 or more of 420. 000 to 011: 50 or more of 60. Cart judged: 90% or more of the pooled trials. If so, the 1 kg cart under 1.75 kg of links is what breaks the hold at 011, and the base rig's cart is a decision to put to the owner before the sweeps go on: a cart that outweighs its links, or the hold at 011 reported as a limit of a light cart.

Changed before it ran (2026-12-10): only 000 to 011 is scored on the light rig tonight (`--point light --rig light --transitions 000_011`). The other seven pass on both rigs' earlier seeds and would say little, and the processor time goes to run 1c instead. The prediction for the seven is withdrawn, not tested.

**Result (2026-12-10). The cart is the cause.** On the light rig, which is the base links on a 10 kg cart, 000 to 011 scores 58 of 60 on the same draws (57 with the cart judged; one fall, one band failure), against 19 of 60 on the 1 kg cart. The prediction (50 or more) held. Neither the seed nor the new hold explains the base rig's failure (run 2 below has the old hold at 17 of 60).

## Run 1c: the links' weight against the cart's

Written before it ran, with the light rig's 000 to 011 at 44 of 46.

If the 1 kg cart is the cause, the size of the effect is the next thing to know. No new rig parameter is needed: with the joint friction kept in proportion to the link weight, links of k times the starting weight on the `mid` cart are, exactly, the base links on a cart of 10/k kg (with the force and the cart's friction in the same proportion). So:

| Point | Links (multiple of the starting ones), joint friction | The same as the base links on a cart of | Links' weight over cart's |
|---|---|---|---|
| base | 10, 2e-4 N m | 1 kg | 1.75 |
| `lm_5` | 5, 1e-4 N m | 2 kg | 0.875 |
| `lm_2` | 2, 4e-5 N m | 5 kg | 0.35 |
| light | 1, 2e-5 N m | 10 kg | 0.175 |

`./dev python scripts/plan_all.py --n 1 2 3 --grades mid --joint-friction 0.1 --link-mass 5`, then `./dev python scripts/stage6.py run --point lm_5 --joint-friction 0.1 --link-mass 5 --transitions 000_011 000_111`; the same with 0.04 and 2.

**Prediction.** 000 to 011: 30 to 50 of 60 at `lm_5` and 50 or more at `lm_2`. 000 to 111: 58 or more at both. I have no mechanism to offer: a hold-only check with the nominal design (not the identified one) showed no effect of the cart's weight on the hold at 011, which this run may contradict.

**What it means.** The lightest cart, against the links, on which 011 holds is a figure for the builder, and the base rig's cart is then the owner's to rule on.

**Result (2026-12-10). The hold at 011 needs a cart that outweighs the links.** Same 60 draws at every point, new hold.

| The base links on a cart of | Links' weight over cart's | 000 to 011, of 60 (cart judged) | 000 to 111, of 60 (cart judged) |
|---|---|---|---|
| 1 kg (base) | 1.75 | 19 (18) | 60 (52) |
| 2 kg (`lm_5`) | 0.875 | 50 (49) | 59 (49) |
| 5 kg (`lm_2`) | 0.35 | 58 (57) | 60 (47) |
| 10 kg (light) | 0.175 | 58 (57) | not run |

The prediction held: 50 at `lm_5` (30 to 50 predicted) and 58 at `lm_2` (50 or more), the swing-up at 59 and 60. At 2 kg nine of the ten failures are still the cart leaving the track in the hold; at 5 kg one trial fails the band and one was not replanned inside the solver's time limit, on a loaded machine.

What it means:

- **The base rig of ruling 1 has too light a cart for its links.** The other seven transitions do not care (420 of 420 on the 1 kg cart), so this is about holding 011, the configuration with the bottom link hanging. From about 5 kg, three times the links' weight, the result is the light rig's. Why is not established: the hold-only check with the nominal design showed no effect of the cart's weight.
- **It is the owner's to rule on.** A 5 kg cart under 1.75 kg of links at 30 m/s² needs 200 N, against 82 N on the 1 kg cart. The alternatives are lighter links at the same dead zone (the `lm_2` point is also, exactly, links of 0.16, 0.15 and 0.04 kg on joints of 4e-5 N m on the 1 kg cart), or the 1 kg cart with 011 reported as its limit. Until he rules, the sweeps below run on the seven transitions that do not depend on it.
- The cart rule fails 8 to 13 of 60 swing-ups at every cart weight, all on the speed figure at the last tick, as in run 1.

## Run 2: the hold of probes 4 to 21 on the base rig

`./dev python scripts/stage6.py run --point base_plain_hold --plain-hold --transitions 000_111 111_000 000_011`

The same rigs and fits with no integral state and the offsets not removed, on three transitions.

**Prediction.** Links-only rule: within two points of run 1 on each transition. Cart judged: under half of the trials pass, against 90% or more in run 1. If the links-only rate is clearly higher here than in run 1, the integral state costs link accuracy and its weight (`lqg.Q_CART_INT`, a first value) is the thing to look at.

**Result (2026-12-10).** Same rigs and fits, three transitions.

| | 000 to 111 | 111 to 000 | 000 to 011 |
|---|---|---|---|
| Links-only rule, old hold / new hold | 60 / 60 | 60 / 60 | 17 / 19 |
| Cart judged, old hold / new hold | 21 / 52 | 60 / 60 | 7 / 18 |
| Cart at the end, median and largest, cm (successful trials), old hold | 13.5, 35 | 1.1, 3.6 | 13.8, 36 |
| The same, new hold | 0.9, 4.5 | 0.1, 0.5 | 1.0, 4.3 |
| Largest link error in the hold, median, degrees, old / new | 2.4 / 2.5 | 0.3 / 0.3 | 3.4 / 3.2 |

The links-only prediction held (no difference). The cart prediction held where the links are up: at all-up 21 of 60 pass the cart rule with the old hold and 52 with the new one. With the links down the cart rests at the centre under either hold. So the integral state and the measured offsets put the cart at the centre and cost nothing in link accuracy on these three, and they neither cause nor cure the failure at 011.

## Run 3: push size

`./dev python scripts/stage6.py run --point push_0.10 --set push_scale=0.10 --transitions 000_111 101_111 111_000 000_011`, and the same at 0.20 and 0.025.

**Prediction.** At 0.10 the three pooled transitions fall to between 85% and 97% and 000 to 011 falls below 40 of 60. At 0.20 the pooled rate is under 70%. At 0.025 everything is at or above the base and 000 to 011 reaches 57 of 60. So the result depends on an invented number, and the report has to plot it.

**Result at 0.10 (2026-12-10; three transitions, 000 to 011 left out because it fails at the base on this cart).** 000 to 111: 36 of 60. 101 to 111: 34. 111 to 000: 60. Pooled 130 of 180 (72%), under the predicted 85 to 97%: counted as wrong. Pushes twice the base size take the two transitions that end at all-up from 60 of 60 to under 60%, and 49 of the 50 failures are the links outside the band in the hold with the plant alive. The swing-down does not notice. So the base point's 420 of 420 sits close to an edge in an invented number, as the review suspected, and the report has to plot this axis. 0.025, 0.075 and 0.20 are not run yet. One seed.

## Run 4: encoder offset

`... --point offset_0.2 --set enc_offset_deg=0.2`, and 0.5.

**Prediction.** With the offsets read at rest and removed, both values score within two points of the base under both rules. This is the simulator's most generous case: the links hang exactly plumb before the calibration, so the reading at rest is the offset to within one count. On a rig the reading is only as good as the friction dead zone at rest (0.06 degrees for the last link here). That limit is the dead-zone axis, not this one.

**Result at 0.2 degrees (2026-12-10; three transitions, 60 rigs each).** Prediction held. 000 to 111: 60 of 60 (52 with the cart judged); 101 to 111: 60 of 60 (52); 111 to 000: 59 of 60 (59). Pooled 179 of 180 (99.4%, 96.9 to 99.9) against the base's 180 of 180 on the same three, and 163 against 164 with the cart judged. The one failure is a rig that was not replanned inside the time limit, not a hold failure. The largest cart excursion in the hold is 7 cm and the median cart position at the end 0.4 cm. The 16 cart-rule failures are the same last-tick speed figure as on the base. 0.5 degrees is not run yet.

## Run 5: parameter spread

`... --point spread_0.10 --set spread=0.10`, and 0.20.

**Prediction.** 10%: within two points of the base. 20%: pooled 90% or more. The method's claim is that this axis is nearly flat, because the plan is made for the fit and not for the drawing. If 20% collapses, the first things to read are the fits' errors and how many calibrations leave the track: the calibration's cart loop is tuned on the nominal mass.

## Run 6: the friction dead zone

`./dev python scripts/plan_all.py --n 1 2 3 --grades mid --joint-friction 0.5 --link-mass 10`, then `./dev python scripts/stage6.py run --point jf_0.5 --joint-friction 0.5 --transitions 000_111 101_111 111_000 000_011`; the same at 1, 2 and 5.

**Prediction.** 5e-4 N m (dead zone 0.15 degrees): pooled 85 to 97%. 1e-3 N m (0.29 degrees): 50 to 90%. 2e-3 and 5e-3: under 50%, with 5e-3 near zero. I am least sure of this one. The only evidence is the uncalibrated tracker on a library planned for another friction (0.455 and 0.135 on the swing-up at the values that correspond to 5e-4 and 1e-3 here), and part of that fall was the plan not matching; against that, the tracker's gains still ignore Coulomb friction.

**What it means.** The last value that passes is the joint friction a three-link rig with these links has to reach, in N m, to be compared with bearing and slip-ring figures. If 1e-3 N m passes, a slip ring is still out (0.02 to 0.05 N m) but sealed bearings are in.

**Result at 1e-3 N m (2026-12-10; run before 5e-4, on three transitions: 000 to 111, 101 to 111, 111 to 000).** 14, 20 and 60 of 60. The two motions that end at all-up collapse and the swing-down does not notice. The prediction for this value was 50 to 90% over the transitions scored; the two all-up ones give 34 of 120 (28%), so it is counted as wrong, on the low side. The failures are in the hold, not the motion: 63 of the 86 are the links outside the 5 degree band with the plant alive (median hold error 5.4 and 6.2 degrees), and 23 swing-ups end at a track end. The dead zone of the last link is 0.29 degrees at this friction, so the hold error is some twenty times the dead zone: the hold hunts, as it did on the light links at the corresponding friction. So on these links the limit lies between 2e-4 and 1e-3 N m; 5e-4 is queued. A sealed bearing pair is not yet in. The hold's gains still ignore Coulomb friction, and a hold that does not is the untried thing that could move this limit.

**Result at 5e-4 N m (2026-12-10, the same three transitions).** 52, 52 and 60 of 60: 164 of 180 (91%), inside the predicted 85 to 97%. The two that end at all-up are at 87% each, under the 95% bar; 15 of their 16 failures are the band, with the plant alive, and the median hold error is 3.6 degrees against 2.5 at the base. With the cart judged they fall to 31 and 27 of 60, again on the speed figure: the hold hunts harder.

| Joint friction on the base links | Dead zone of the last link | 000 to 111 | 101 to 111 | 111 to 000 |
|---|---|---|---|---|
| 2e-4 N m (base) | 0.06 degrees | 60 | 60 | 60 |
| 5e-4 N m | 0.15 | 52 | 52 | 60 |
| 1e-3 N m | 0.29 | 14 | 20 | 60 |

So with this hold the 95% bar is lost somewhere between 2e-4 and 5e-4 N m per joint on links of 0.2 to 0.8 kg, and holding the links up is what fails, not moving them. 2e-4 N m is about what two instrument bearings give with little margin. 2e-3 and 5e-3 were not run: 1e-3 already fails. Values between 2e-4 and 5e-4, and a hold whose design accounts for Coulomb friction, are the next things on this axis. One seed, three transitions, `mid` only.

## Run 7: the base on the 5 kg cart (ruling 7)

The owner chose the 5 kg cart on 2026-12-10. `cart_mass` is now a rig parameter (cart mass and cart friction as a multiple of the grade's; the force limit follows the total mass). The points made on the 1 kg cart keep their records; `base` and `base_plain_hold` are renamed `cart1` and `cart1_plain_hold`, and the results table names each point's cart.

`./dev python scripts/plan_all.py --n 1 2 3 --grades mid --joint-friction 0.2 --link-mass 10 --cart-mass 5`, then `./dev python scripts/stage6.py run --point base`.

**Prediction (written before the run).** This rig is the `lm_2` point of run 1c at five times the scale (links, cart, both frictions and the force limit all five times larger), and nothing in the realism model has a scale of its own in force, so the trials should repeat `lm_2` up to what the planner does differently on a second solve. 000 to 111: 58 or more of 60. 000 to 011: 55 or more. The seven pooled: 410 or more of 420, interval above 95%. Cart judged: lower than on the 1 kg cart, 75 to 90% of the pooled trials, because `lm_2` lost 13 of 60 swing-ups to the last-tick speed figure against 8 on the 1 kg cart. If 000 to 011 comes in under 50 the scaling argument is wrong somewhere and that is read first.

**What this does to runs 3, 4 and 6.** They were made on the 1 kg cart. The friction dead zone and the push size both act in the hold, where the cart matters, so both are run again from the new base before anything is concluded from them. The offset result (flat) is expected to carry over and is rerun last.

**Result (2026-12-10). Prediction held, except that the cart rule did better than predicted.**

| transition | identified, links only | cart judged | nominal plan, same trials |
|---|---|---|---|
| 000 to 111 | 60 of 60 | 45 | 26 |
| 101 to 111 | 60 | 49 | 3 |
| 111 to 000 | 60 | 60 | 54 |
| 010 to 101 | 60 | 59 | 26 |
| 110 to 001 | 60 | 60 | 10 |
| 100 to 010 | 59 | 59 | 53 |
| 011 to 100 | 60 | 60 | 49 |
| 000 to 011 | 59 | 58 | 4 |

Seven pooled: 419 of 420 (99.8%, 98.7 to 100.0). With the cart judged: 392 of 420 (93.3%, 90.5 to 95.3), above the predicted 75 to 90%, so that part is counted as wrong on the pessimistic side. 000 to 011: 59 of 60, against 19 on the 1 kg cart. No trial lost the plant: the two links-only failures are one rig not replanned inside the time limit and one hold outside the band. All 28 cart-only failures are the speed figure at the last tick, 26 of them at all-up; the median cart position at the end is 1.0 cm and the largest excursion in any hold 12 cm. The scaling argument holds: the `lm_2` point gave 60 (47) and 58 (57) on the two transitions it ran, this gives 60 (45) and 59 (58).

So on the base rig of rulings 1 and 7 the method passes all eight scored transitions on one seed of 60 rigs, 011 included. The cart-judged figure is set by one number of Claude's (0.10 m/s at the last tick), which is still the owner's to rule on.

## Run 8: push size on the 5 kg cart

`./dev python scripts/stage6.py run --point push_0.10_cm5 --set push_scale=0.10 --transitions 000_111 101_111 111_000 000_011`

**Prediction (written as the run started, before any trial of it was read).** On the 1 kg cart pushes of twice the base size dropped the two transitions that end at all-up to 36 and 34 of 60, all in the hold with the plant alive. A heavier cart with more force gives the hold more to work with but the pushes act on the links, which are the same, so a partial recovery: the three pooled between 75% and 92%, 111 to 000 at 59 or 60, and 000 to 011 under 45 of 60. If the pooled three are back above 95% the 1 kg result was about the cart and not the pushes.

**Result (2026-12-10). No recovery: counted as wrong.** 000 to 111: 32 of 60 (25 with the cart judged). 101 to 111: 31 (26). 111 to 000: 60 (60). 000 to 011: 18 (17). The three pooled: 123 of 180 (68.3%, 61.2 to 74.7), under the predicted 75 to 92% and no better than the 130 of 180 on the 1 kg cart. Of 99 failures, 97 are the links outside the band in a hold with the plant alive and two lose the plant. So the push limit is not the cart's: a cart five times heavier with two and a half times the force holds no better against pushes of twice the base size. What fails is how far a push moves the links before the hold answers, against a 5 degree band. Holds with a link up lose about half their trials; the hold at all-down loses none. The base's 419 of 420 therefore stands on the base push size, which is an invented figure, and the report has to give the curve. Next on this axis: 0.075 and 0.025 on 000 to 111 and 000 to 011, to see whether the fall between 0.05 and 0.10 is a slope or a step.

## Run 9: the friction dead zone on the 5 kg cart

`./dev python scripts/plan_all.py --n 1 2 3 --grades mid --joint-friction 0.5 --link-mass 10 --cart-mass 5`, then `./dev python scripts/stage6.py run --point jf_0.5_cm5 --joint-friction 0.5 --transitions 000_111 101_111 111_000 000_011`.

**Prediction (written before the library is planned).** The dead zone is friction against link weight and the cart does not enter it, so 5e-4 N m should cost about what it cost on the 1 kg cart (52, 52 and 60 of 60): 000 to 111 and 101 to 111 between 46 and 57, 111 to 000 at 59 or 60, 000 to 011 under 50, failures in the band and not the plant. If the two all-up transitions are back at 58 or more, the 1 kg failures were the cart's and the friction limit moves up.

**Result at 5e-4 N m (2026-12-10). Prediction held.** 000 to 111: 51 of 60 (26 with the cart judged). 101 to 111: 50 (28). 111 to 000: 60 (60). 000 to 011: 38 (38). The three pooled: 161 of 180 (89.4%, 84.1 to 93.1), against 164 on the 1 kg cart. All 41 links-only failures are the band with the plant alive. So the friction limit is the links' and not the cart's: at two and a half times the base friction the bar is lost on either cart, and holding 011 goes first. The cart-judged figures fall much further (63%) because the cart creeps in the dead zone and is still moving at the last tick. Still to do on this axis: a value between 2e-4 and 5e-4 N m (3e-4), to place the edge.

## Run 10: the values in between (2026-12-10)

`./dev python scripts/stage6.py run --point push_0.075 --set push_scale=0.075 --transitions 000_111 000_011`

`./dev python scripts/plan_all.py --n 1 2 3 --grades mid --joint-friction 0.3 --link-mass 10 --cart-mass 5`, then `./dev python scripts/stage6.py run --point jf_0.3 --joint-friction 0.3 --transitions 000_111 101_111 111_000 000_011`

**Prediction, pushes at 0.075 (one and a half times the base).** A slope and not a step: band failures in a hold grow with how often a push is large enough, so the half-way value lands between the ends. 000 to 111 between 44 and 56 of 60 (base 60, twice the base 32); 000 to 011 between 30 and 50 (base 59, twice the base 18). If the swing-up is still 58 or more the edge is sharp and sits above 0.075.

**Prediction, joint friction at 3e-4 N m (one and a half times the base).** Mostly intact: 000 to 111 and 101 to 111 at 56 or more of 60 each, 111 to 000 at 60, the three pooled 172 or more of 180, and 000 to 011 between 48 and 58. The cart-judged figures fall more than the links-only ones, as they did at 5e-4. If the two all-up transitions are already at 52 or below, the base rig sits right on the friction edge.

**Result, pushes at 0.075 (2026-12-10). Prediction held: a slope.** 000 to 111: 53 of 60. 000 to 011: 36 of 60. So along the push axis the swing-up goes 60, 53, 32 and 000 to 011 goes 59, 36, 18 at 0.05, 0.075 and 0.10: the base sits at the top of a slope, and one and a half times its pushes already loses the bar. (The swing-up's cart-judged figure is from its rerun under ruling 8, below.)

**Result, joint friction at 3e-4 N m (2026-12-10). Prediction held.** 000 to 111, 101 to 111 and 111 to 000: 60 of 60 each, so 180 of 180 pooled (97.9 to 100.0). 000 to 011: 55 of 60 (four holds outside the band, one rig not replanned in time). So the friction edge for these links is between 3e-4 and 5e-4 N m for the transitions that do not end at 011, and 011 starts to give at 3e-4. Under the cart rule of ruling 8 the two all-up transitions score 49 and 46: the cart there is not at rest over the last second either (25 cart-only failures), which is larger than at the base and is the dead zone's limit cycle, not a last-tick accident.

## Run 11: the base point under the cart rule of ruling 8

The cart rule now takes the mean speed over the last second in place of the speed at the last tick. Stored records kept only the last-tick speed, so the base point is run again (`./dev python scripts/stage6.py run --point base`); the earlier records are the point `base_lasttick`. Runs started after the change (000 to 011 at pushes of 0.075, friction at 3e-4 N m) are judged by the new rule; the swing-up at 0.075 was in progress and is run again.

**Prediction (written before the rerun).** Links only: the same trials, so 419 of 420 and 59 of 60 again, give or take one trial where a replanning time limit falls differently. Cart judged: 412 or more of 420 on the seven pooled and 58 or 59 on 000 to 011, because the cart ends a centimetre from the centre and the last-tick failures were a slow residual oscillation. If more than 15 pooled trials still fail the cart rule, the cart is not at rest in the last second and the hold's integral gain is what to look at.

**Result (2026-12-10). Prediction held.** Links only: 419 of 420 and 59 of 60, trial for trial as before (the runs are deterministic; the swing-up at pushes of 0.075 also repeated its 53). Cart judged: 413 of 420 on the seven pooled (98.3%, 96.6 to 99.2), against 392 under the last-tick rule, and 59 of 60 on 000 to 011. The six cart-only failures are three swing-ups and three 101 to 111, all on the speed and none on the position. At all-up the cart's mean speed over the last second has a median of 0.055 m/s and reaches 0.12: holding three links up keeps the cart moving a few centimetres a second, and the 0.10 m/s figure (Claude's) sits in the tail of that. At every other target the median is 0.02 m/s or less. So the base rig passes under both rules with the interval above 95%.

Under the same rule: pushes at 0.075 give 53 (45) on the swing-up and 36 (36) on 000 to 011; friction at 3e-4 N m gives 60 (49), 60 (46), 60 (60) and 55 (55).

## Run 12: the remaining axes from the 5 kg base (2026-12-11)

All on the base rig of ruling 7 under the cart rule of ruling 8. None needs a new library. In this order:

    ./dev python scripts/stage6.py run --point spread_0.10 --set spread=0.10 --transitions 000_111 101_111 111_000 000_011
    ./dev python scripts/stage6.py run --point spread_0.20 --set spread=0.20 --transitions 000_111 101_111 111_000 000_011
    ./dev python scripts/stage6.py run --point offset_0.5 --set enc_offset_deg=0.5 --transitions 000_111 101_111 111_000 000_011
    ./dev python scripts/stage6.py run --point base_seed22 --seed 22
    ./dev python scripts/stage6.py run --point push_0.025 --set push_scale=0.025 --transitions 000_111 000_011

The base on the same four transitions, seed 21: 60, 60, 60 and 59 of 60 (57, 57, 60 and 59 with the cart judged).

**Predictions (written before any of these runs).**

- *Spread.* The predictions of run 5 stand: at 10% the three pooled are within two points of the base (176 or more of 180) and 000 to 011 is 55 or more; at 20% the three pooled are 162 or more of 180. At 20% the likeliest failure is not the plan but the calibration: its cart loop is tuned on nominal masses, so some calibrations may leave the track, and the fit starts further from the rig.
- *Offset at 0.5 degrees.* The prediction of run 4 stands: within two points of the base under both rules, because the offsets are read at rest to one count. If it fails it fails in the calibration's fit, which sees offset readings before they are removed.
- *A second seed* (22, 60 new rigs; no earlier decision used it). The seven pooled: 410 or more of 420 with the interval above 95%. 000 to 011: 54 or more. Cart judged: 400 or more of 420. On the first rig a second seed cost 011 several trials and nothing else, so the same is expected here.
- *Pushes at half the base size.* Nothing to lose on the swing-up (60); 000 to 011 at 59 or 60. This only shows whether the base's single 011 failure is a push.

**Result, spread (2026-12-11). Prediction held: the axis is nearly flat.** At 10%: 60, 60, 60 of 60 and 56 on 000 to 011 (pooled 180 of 180). At 20%: 60, 59, 60 and 53 (pooled 179 of 180, 96.9 to 99.9). No calibration left the track at either value. Parts four times further from the drawing than the grade's 5% cost the three pooled transitions one trial; holding 011 gives a little, 59 then 56 then 53. The cart-judged figures are in `results.md`.

**Result, encoder offset at 0.5 degrees (2026-12-11). Prediction held: flat.** 60, 60, 60 of 60 and 58 on 000 to 011, against the base's 60, 60, 60 and 59. A fixed offset ten times the default costs nothing once the calibration reads it with the links hanging at rest. This says nothing about error that varies with angle, which the simulator does not model.

**Result, second seed (2026-12-11; seed 22, 60 new rigs). Prediction held.** The seven pooled: 418 of 420 (99.5%, 98.3 to 99.9), with 101 to 111 at 58 of 60 and the other six at 60. Cart judged: 413 of 420 (98.3%), the same count as on seed 21. 000 to 011: 54 of 60, at the bottom of the predicted range (six holds outside the band). Two trials lost the plant. Over both seeds the seven pooled transitions score 837 of 840 (99.6%) and 000 to 011 scores 113 of 120 (94.2%): on this rig, as on the first one, holding 011 is the one case that sits at the bar and not above it.

**Result, pushes at half the base size (2026-12-11). Prediction held.** 000 to 111: 60 of 60. 000 to 011: 60 of 60. All 120 also pass the cart rule, so at half-size pushes even the cart's last-second speed at all-up is under the figure. The push axis on this rig, swing-up then 000 to 011: 60 and 60 at 0.025, 60 and 59 at 0.05 (the base), 53 and 36 at 0.075, 32 and 18 at 0.10.

**Where stage 6 stands after run 12.** From the base rig of rulings 1 and 7, one seed of 60 rigs per point unless said:

| axis | holds at | gives at | what fails |
|---|---|---|---|
| parts off the drawing | 20% (179 of 180; 011: 53) | not reached | nothing but a few holds at 011 |
| fixed encoder offset | 0.5 degrees (180 of 180; 011: 58) | not reached | nothing |
| joint friction | 3e-4 N m (180 of 180; 011: 55) | 5e-4 N m (161 of 180; 011: 38) | links outside the band in the hold |
| push size | 0.05, the base (180 of 180; 011: 59) | 0.075 (swing-up 53; 011: 36) | links outside the band in the hold |
| cart against links (runs 1c and 13) | 5 kg under 1.75 kg with either motor (82.5 or 202.5 N) and either bearing friction (011: 59, 56) | 1 kg with light bearings, either motor (011: 19, 13); 2 kg with heavy bearings (011: 30) | cart to the track end holding 011; on a light cart with heavy bearings, the replan check |
| a second seed | 418 of 420; 011: 54 | | |

Not run: encoder resolution, delay, motor lag, push rate, the `lab` grade, one and two links, chains, all 56 transitions, and the learned-controller probe that waits for the GPU.

## Run 13: the cart's mass on its own (outside review, 2026-12-12)

An outside review of the repository pointed out that run 1c did not isolate the cart's mass. Its points are exact rescalings, so going from the 5 kg cart to the 1 kg one also took the cart's friction down five times and the force limit from 202.5 N to 82.5 N, and the pushes on the cart, which are a share of the force limit, with it. "The cart has to outweigh the links about three times" (README) is therefore a statement about the cart, its bearings and its motor together.

`params.nominal` now takes `cart_drive`: the cart's friction and the force limit are taken at a cart `cart_drive` times the grade's, while `cart_mass` sets the mass. `cart_drive=5` with `cart_mass=1` is the base rig with a 1 kg cart under the same motor (202.5 N) and bearings (5 N s/m, 2.5 N); everything else, the pushes on the cart included, is unchanged. Points:

| point | cart mass | cart friction and force limit of | force limit | peak acceleration of cart and links |
|---|---|---|---|---|
| `cm1_cd5` | 1 kg | the 5 kg cart | 202.5 N | 74 m/s² |
| `cm2_cd5` | 2 kg | the 5 kg cart | 202.5 N | 54 m/s² |
| `base` (run 11) | 5 kg | the 5 kg cart | 202.5 N | 30 m/s² |
| `cm5_cd1` | 5 kg | the 1 kg cart | 82.5 N | 12 m/s² |

The first two change the mass alone. The last is the opposite: the mass of the base with the friction and motor of run 1c's 1 kg cart, which tells whether the force limit alone breaks the hold. Each needs its own library; only the one- and two-link libraries (seeds for the planner) and 000 to 111 and 000 to 011 for three links are planned. Scored on those two transitions, seed 21, 60 rigs, as in run 1c.

    ./dev python scripts/plan_all.py --n 1 2 --grades mid --joint-friction 0.2 --link-mass 10 --cart-mass 1 --cart-drive 5
    ./dev python scripts/plan_all.py --n 3 --grades mid --joint-friction 0.2 --link-mass 10 --cart-mass 1 --cart-drive 5 --only 000_111 000_011
    ./dev python scripts/stage6.py run --point cm1_cd5 --cart-mass 1 --cart-drive 5 --transitions 000_011 000_111
    (the same with --cart-mass 2 --cart-drive 5, point cm2_cd5, and --cart-mass 5 --cart-drive 1, point cm5_cd1)

**Prediction (written before any library is planned).** In the hold the controller's effective input is the cart's acceleration; the cart's mass enters only through how much of the force limit the links' reaction uses up, through the cart's friction against its weight, and through how well the fit gets it. With the motor held at 202.5 N a lighter cart has more acceleration to spare, not less. So I expect run 1c's effect to be the force limit and not the mass: at `cm1_cd5` 000 to 011 scores 52 or more of 60 and at `cm2_cd5` 55 or more, and the swing-up 57 or more at both. At `cm5_cd1` 000 to 011 scores 30 or fewer, with the cart reaching the track end in the hold as in run 1c, and the swing-up may not plan at all at 12 m/s².

**What each outcome means.** If the prediction holds, the README's claim becomes one about the motor: the hold at 011 needs a force limit well above what the links' weight alone sets (about 200 N for these links, against 82.5 N), and the cart can be light. If `cm1_cd5` fails as `cart1` did (about 19 of 60), the mass ratio matters in itself, the README claim stands with the mechanism still unknown, and the fits of the cart's mass and friction are the first thing to read. Anything between means both, and the claim is reworded to name both.

**Result, `cm1_cd5` (2026-12-12): counted as wrong, but not for the reason the prediction was about.** 000 to 011: 22 of 60. 000 to 111: 23 of 60. In both, 37 of the 60 rigs fail before the trial starts: the replanned motion does not pass its check (`planner.verify.check`), so the trial is counted as failed without being tracked. Of the rigs whose motion passes, 22 of 23 hold 011 and 23 of 23 swing up. Replaying a few of them, the refused motions miss the check's window tolerances by a little (open-loop drift of 2 to 4.4 mrad against 2 mrad, cart 1.1 to 1.5 mm against 1 mm), while the force, speed and track use are the same as for the accepted ones. A light cart under the 5 kg cart's bearings (2.5 N Coulomb on 1 kg, five times the base against its mass) is where the planner's model of the cart's friction and the simulator part ways the most. So mass alone does not break the hold at 011 on this evidence; it breaks the check on the replanned motion.

Two diagnostic points follow from this, with predictions written before either runs:

    ./dev python scripts/stage6.py run --point cm1_cd5_kept --cart-mass 1 --cart-drive 5 --keep-unverified --transitions 000_011 000_111
    ./dev python scripts/stage6.py run --point cart1_f202 --rig cart1 --set f_max=202.5 --transitions 000_011 000_111

- *`cm1_cd5_kept`*: the same rigs with the refused motions tracked anyway (`--keep-unverified`, a diagnostic and not the method). A drift of a few mrad over a check window is well inside what the closed loop corrects, so 000 to 011 scores 52 or more and the swing-up 55 or more. If the refused motions fail when tracked, the check is right to refuse them and the light cart's problem is real, in the plan rather than the hold.
- *`cart1_f202`*: run 1c's 1 kg cart with its own bearings (1 N s/m, 0.5 N) but the base's force limit of 202.5 N in the plant and the tracker; the motion is still planned for 82.5 N, which only leaves the tracker more room. If the force limit is what broke `cart1` (19 of 60), 000 to 011 comes back to 50 or more. One thing moves with it: the pushes on the cart are a share of the force limit, so they grow from 4 N to 10 N. If the hold fails here by the cart reaching the track end as in `cart1`, the force limit is not the cause, or the larger pushes cancel its gain, and that is said rather than resolved.

**Results of the rest of run 13 (2026-12-12; seed 21, the same 60 rigs at every point).**

| point | cart mass | cart friction (viscous, Coulomb) | force limit | 000 to 011, of 60 | 000 to 111, of 60 | what fails |
|---|---|---|---|---|---|---|
| `cart1` (run 1c) | 1 kg | 1 N s/m, 0.5 N | 82.5 N | 19 | 60 | 40 carts to the track end in the hold |
| `cart1_f202` | 1 kg | 1 N s/m, 0.5 N | 202.5 N | 13 | 60 | 45 carts to the track end in the hold |
| `cm1_cd5` | 1 kg | 5 N s/m, 2.5 N | 202.5 N | 22 | 23 | 37 replans refused by the check, at both |
| `cm1_cd5_kept` (refused replans tracked) | 1 kg | 5 N s/m, 2.5 N | 202.5 N | 58 | 60 | 2 holds outside the band |
| `cm2_cd5` | 2 kg | 5 N s/m, 2.5 N | 202.5 N | 30 | 47 | 011: 17 replans refused, 11 carts to the track end; 111: 13 refused |
| `base` (run 11) | 5 kg | 5 N s/m, 2.5 N | 202.5 N | 59 | 60 | one hold outside the band |
| `cm5_cd1` | 5 kg | 1 N s/m, 0.5 N | 82.5 N | 56 | 60 | 3 holds outside the band, one cart to the track end |

Against the predictions:

- *`cm1_cd5`, `cm2_cd5`*: wrong. The 1 kg cart failed the check on its replanned motion rather than the hold (above); the 2 kg cart lost both ways, 11 of its 43 tracked holds at 011 running the cart to the track end.
- *`cm5_cd1`*: wrong, and the other way. With the 1 kg cart's motor (82.5 N, 12 m/s² for cart and links) and bearings, the 5 kg cart holds 011 in 56 and swings up in 60. The force limit is not what broke `cart1`.
- *`cm1_cd5_kept`*: held. The refused motions, tracked anyway, hold 011 in 36 of 37 and swing up in 37 of 37. The check refuses motions the tracker would have flown.
- *`cart1_f202`*: held in the direction that says the force limit is not the cause. Two and a half times the force on the 1 kg cart with its own bearings gives 13 of 60 at 011, no better than 19, failing the same way. (Its cart pushes are 2.5 times larger too, which may account for the drop from 19 to 13, so this point alone could not clear the force limit. `cm5_cd1` does.)

**What this says.** The review was right that run 1c did not isolate the cart's mass, and "the cart has to outweigh the links about three times" does not survive as stated. On these points:

1. **The force limit is not the cause.** 82.5 N is enough on a 5 kg cart, and 202.5 N does not rescue a 1 kg cart with light bearings.
2. **A light cart with little friction is what fails.** The hold at 011 runs the cart off the track on a 1 kg cart with 1 N s/m and 0.5 N of friction (`cart1`, `cart1_f202`). The same 1 kg cart with five times that friction holds 011 in 58 of 60 once its motions are tracked (`cm1_cd5_kept`). A 5 kg cart holds with either friction.
3. **It is not a single ratio.** The 2 kg cart under the heavy bearings does worse than the 1 kg one (11 track-end failures among 43 tracked holds against none among 60). Neither mass against the links, nor friction against mass, nor peak acceleration orders all seven points. Why the cart runs away in the hold at 011 is still not established; a linear look at the hold's slowest closed-loop mode on each of these rigs is the next thing to do.
4. **The replan check is strict for a light cart with heavy friction.** It refused 37 of 60 motions that the tracker flies. That costs trials, not safety, and is a finding about the check's tolerances (2 mrad and 1 mm of open-loop drift per window), written down here and not changed.

For a builder this reads: a cart heavy against its links (5 kg under 1.75 kg here) held 011 with every motor and bearing tried; a light cart is only safe with a lot of cart friction, and a bigger motor does not replace either.

## Run 14: all 56 transitions on the base rig (owner, 2026-12-11)

`./dev python scripts/stage6.py run --point base --transitions <all 56>`: the eight already scored are kept, the other 48 are added to the same point (seed 21, the same 60 rigs and fits). The planner's stored motions as they are: no selection by trials, no routes.

**Prediction (written before the 48 are run).** On the first rig, `mid`, 2 s calibration, 55 and 52 of 56 passed on two seeds and every failure ended at 011. Here the cart is heavier against the links and 000 to 011 already scores 59, so:

- The 49 transitions that do not end at 011: at least 47 pass (57 of 60 or more), pooled 99% or more of 2,940 trials. One or two may fail on a single bad stored motion, as 001 to 011 did on the first rig; such a failure shows as falls during the motion, not in the hold.
- The seven that end at 011: five or more pass, pooled 92% or more of 420, every failure a hold outside the band.
- So 52 or more of 56 pass. Cart judged: 96% or more of the 49's trials.
- If fewer than 50 pass, the eight chosen transitions were not representative and every sweep so far understates the rig's weak cases.

**Result (2026-12-12; seed 21, 60 rigs; the whole table is in `results.md` under "Every transition scored on the base point").**

| | predicted | scored |
|---|---|---|
| the 49 not ending at 011: passing | 47 or more | 49 |
| the 49: pooled, links-only rule | 99% or more | 2,937 of 2,940, 99.9% (99.7 to 100.0) |
| the 49: pooled, cart judged | 96% or more | 2,914 of 2,940, 99.1% (98.0 to 99.6) |
| the seven ending at 011: passing | five or more | 6 |
| the seven: pooled | 92% or more | 385 of 420, 91.7% (88.2 to 94.2) |
| all 56: passing | 52 or more | 55 |

- Right on every count but one, and that one by a single trial (385 against 386 of 420). The eight transitions of the sweeps were representative: the 48 added ones score 2,844 of 2,880, and 2,813 of 2,820 without 001 to 011.
- The one transition that does not pass is 001 to 011, at 31 of 60. It is the transition that failed on the first rig too (42 of 60 on `mid`, 39 on `lab`, probes.md), on another library, so it is the planner's stored motion for this pair on a three-link rig and not the grade or the cart. The prediction named it as the likely one but put it among the 49, and said failures at 011 would be holds outside the band. That part is wrong for this transition: 28 of its 29 failures are the cart reaching the end of the track during the motion on a replan that passed its own check, and one is a hold outside the band. The trials that succeed use a quarter of the track (median 0.24, largest 0.41), so the motion does not fail by running short of track; it diverges on about half the rigs.
- The other six into 011 score 59, 58, 59, 59, 60, 59, each loss a hold just outside the 5 degree band (5.2 to 5.6 degrees), on two rigs (0 and 48). With 001 to 011 set aside the six pool to 354 of 360, 98.3%.
- Of the three losses among the 49, one is a fall (010 to 001) and two are replans that did not pass their check (100 to 010, 110 to 010), counted as failures.
- The cart rule fails trials only at all-up: the same three rigs (11, 14, 57) on six of the seven transitions into 111, and five rigs on 110 to 111, all within 0.10 m of the centre but with the cart's mean speed over the last second just over the 0.10 m/s figure (0.10 to 0.15), as in run 11. Every other target is 100% under the cart rule wherever the links pass.
- Not done here: a fix for 001 to 011. The candidates are the ones probes.md names (the motion selected by trials, or the route through 000: 001 to 000 scores 60 and 000 to 011 scores 59 here, so the route would be expected to pass at about 59).

## Run 15: 001 to 011 as a route through 000 (2026-12-12)

`./dev python scripts/score_calibrated.py --n 3 --grade mid --joint-friction 0.2 --link-mass 10 --cart-mass 5 --route 001 000 011 --trials 60 --seed 21 --identify 2 --integral --use-offsets --fits-from out/stage6/base/000_111.jsonl --out out/stage6_routes/001_000_011.jsonl`: the same 60 rigs and fits as the base point, the two stored motions joined into one reference and replanned per rig as any other.

**Prediction (written before the run).** Its two legs score 60 (001 to 000) and 59 (000 to 011) on their own in run 14, and the hold at 011 after 000 to 011 loses rig 0 to the band. So the route scores 57 or more of 60, with at most one or two holds just outside the band and no cart at the track end; the cart rule fails no trial the links pass. With it, all 56 are reachable at 95% on the base rig, 55 directly and one as a route, as on `lab` in probes.md. Under 57 would mean the joined motion is harder to replan than its legs.

**Result (2026-12-12).** 59 of 60 under both rules, as predicted. The one loss is rig 48, a hold at 011 of 5.2 degrees against the 5 degree band; no cart reaches the track end (largest track use 0.58) and every replan passes its check. The direct motion scored 31 on the same rigs, so on the base rig all 56 transitions are reachable at 95%: 55 directly and 001 to 011 through 000. The seven ways into 011 then pool to 413 of 420 (98.3%), every loss a hold just outside the band on rig 0 or rig 48. Why the planner's direct motion for this pair diverges on about half the rigs is not looked into.

## Run 16: encoder resolution, command delay and motor lag

`./dev python scripts/stage6.py run --point NAME --set k=v --transitions 000_111 101_111 111_000 000_011` for `enc_bits` 14, 12 and 10 (points `bits_14`, `bits_12`, `bits_10`), `delay_s` 0.004, 0.006 and 0.008 (`delay_4ms`, `delay_6ms`, `delay_8ms`) and `motor_lag_s` 0.005 and 0.010 (`lag_5ms`, `lag_10ms`). Seed 21, the same 60 rigs. The base has 16 bits, 2 ms and 2 ms. The controller is designed for the changed figure (it knows its delay, its lag and its resolution); the calibration run is made with it too, so the fit sees it.

**Prediction (written before any of these runs).** Counts are for 000 to 111, 101 to 111, 111 to 000 and 000 to 011; the base scores 60, 60, 60 and 59.

- Encoders. 14 bits: no change (57 or more on all four). 12 bits (0.09 degrees a count, the `hobby` figure): the first three still 57 or more, 000 to 011 under 57, because the fit and the hold at 011 are the parts with the least margin. 10 bits (0.35 degrees a count): the bar is lost on the two transitions into all-up (under 57), the swing-down still passes.
- Delay. 4 ms: no change. 6 ms: the first three 57 or more, 000 to 011 loses a few (50 to 58). 8 ms: the bar is lost on at least one of the two into all-up.
- Motor lag. 5 ms: no change. 10 ms: the first three 57 or more, 000 to 011 under 57.
- Failures along all three axes are holds outside the band or falls in a hold with a link up, not carts at the track end and not calibrations that leave the track.
- If 10 bits or 8 ms still pass everything, the method's margin on sensing and timing is wider than the `hobby` grade's figures and those are not what stops `hobby`.

## Run 16b: delay and motor lag past the planned values, encoders at 13 bits

Written while run 16 was still running, with its counts so far in view: 6 ms and 8 ms of delay and 10 ms of motor lag had lost nothing on the first three transitions, and 12 bit encoders had lost the bar. So the planned values do not bracket the delay or the lag, and the encoder axis is bracketed between 12 and 16 bits. Points `delay_16ms` (`delay_s=0.016`), `lag_30ms` (`motor_lag_s=0.030`) and `bits_13`, on the same four transitions. `bits_10`, `delay_4ms` and `lag_5ms` of run 16 are not run: each lies on the far side of a value that already settles it.

**Prediction (written before these three runs).** 16 ms of delay: the swing-down still 57 or more, both transitions into all-up under 57, 000 to 011 under 50. 30 ms of lag: the same pattern. 13 bits: between the two neighbours, the first three 57 or more except 101 to 111, which is under 57. If 16 ms or 30 ms still pass the first three, a controller that is told its delay and lag is not limited by them at any figure a real drive has.

**Change before `bits_13` was run (2026-12-12).** With 14 bits scored on the swing-up (60 of 60) and part of 101 to 111 (25 of 32), 14 bits already loses 101 to 111, so 13 bits lies between two values that fail and is not run. The point that brackets the edge is `bits_15` (`enc_bits=15`), on the same four transitions, in its place.

**Prediction for 15 bits (written before its run).** The swing-up and the swing-down 57 or more; 101 to 111 between the base's 60 and 14 bits' count, and under 57; 000 to 011 under 57. If 15 bits passes all four, the edge is between 14 and 15 bits and the base's 16 has one bit of margin; if it fails as predicted, the base rig's encoders are the tightest figure of the grade.

**16 ms cannot be run (2026-12-12).** The simulator refused `delay_s=0.016` before any trial: its delay line holds 63 physics steps and 16 ms with the jitter step needs 65. No trial was scored at `delay_16ms`. The largest whole number of control ticks that fits is 15 ms, so the point is `delay_15ms` (`delay_s=0.015`), under the prediction written above for 16 ms, unchanged.

**Result of runs 16 and 16b (2026-12-12; seed 21, the same 60 rigs; counts of 60 for 000 to 111, 101 to 111, 111 to 000, 000 to 011; in brackets the trials the links pass and the cart rule fails).**

| point | 000 to 111 | 101 to 111 | 111 to 000 | 000 to 011 | what the failures are |
|---|---|---|---|---|---|
| base: 16 bits, 2 ms, 2 ms | 60 (3) | 60 (3) | 60 | 59 | one hold outside the band |
| 15 bits | 60 (3) | 59 (2) | 60 | 56 | cart at the track end (4), band (1) |
| 14 bits | 60 (2) | 48 (1) | 60 | 45 (1) | cart at the track end (26), band (1) |
| 12 bits | 58 (16) | 19 (9) | 54 | 13 (2) | cart at the track end (93), band (2), one replan refused |
| delay 6 ms | 60 (3) | 60 (4) | 60 | 58 | band (2) |
| delay 8 ms | 60 (5) | 60 (5) | 60 | 56 | band (3), cart at the track end (1) |
| delay 15 ms | 60 (5) | 60 (5) | 60 | 53 | band (7) |
| lag 10 ms | 60 (5) | 60 (6) | 60 | 58 | band (2) |
| lag 30 ms | 60 (8) | 60 (11) | 60 | 49 | band (11) |

Against the predictions:

- **Encoders: wrong, on the optimistic side, and wrong about the kind of failure.** 14 bits was predicted to change nothing and loses the bar on 101 to 111 (48) and on 000 to 011 (45). 12 bits was predicted to keep the first three and keeps only the swing-up (58), with 101 to 111 at 19 and the swing-down at 54. 15 bits was predicted to fail 101 to 111 and passes it at 59; its 000 to 011 is 56, under 57 as predicted, by one trial. The failures were predicted to be holds outside the band; 123 of 128 are the cart reaching the end of the track. So the edge is between 15 and 14 bits, the base's 16 bit encoders have about one bit to spare, and encoder resolution is the tightest hardware figure found on this rig. A coarser encoder also makes the cart at all-up restless: 16 and 9 trials fail the cart rule alone at 12 bits against 3 at the base.
- **Delay: wrong, on the pessimistic side, twice.** 6 ms was as predicted. 8 ms was predicted to lose a transition into all-up and loses nothing there; neither does 15 ms, the longest delay the simulator can hold. What wears down is the hold at 011: 58, 56 and 53, every loss but one a hold outside the band.
- **Motor lag: wrong, on the pessimistic side.** 10 ms keeps all four (011 predicted under 57, scored 58). 30 ms was predicted to lose both transitions into all-up and keeps them at 60; 000 to 011 falls to 49 (predicted under 50), all holds outside the band. The cart rule fails more trials at all-up as the lag grows (3, then 5 and 6, then 8 and 11).
- **What follows.** A controller that is told its delay and its motor lag is not limited by either at any value a real drive has: fifteen times the base's delay and fifteen times its lag cost nothing on the swing-up. The same controller is limited by what it reads. The `hobby` grade's 12 bit encoders alone would stop three links on this rig; its 4 ms delay and 5 ms lag would not.
- **Not established.** Why a coarser encoder sends the cart to the track end. The calibration fit, the replanned motion and the tracker's velocity estimate all read the same quantized angles, and these runs do not separate them: every failed trial but one had a replan that passed its own check. The run to separate them gives the tracker the true angles and the fit the quantized ones, and the reverse.

| axis | holds at | gives at | what fails |
|---|---|---|---|
| encoder resolution | 15 bits (179 of 180; 011: 56) | 14 bits (168 of 180; 011: 45) | cart to the track end |
| command delay, known to the controller | 15 ms (180 of 180; 011: 53) | not reached | only holds at 011 |
| motor lag, known to the controller | 30 ms (180 of 180; 011: 49) | not reached | only holds at 011 |

## Run 17: one and two links on the base rig

Libraries for one and two links on the base rig exist on `mid` and are planned first on `lab` and `hobby` (`plan_all.py --n 1 2 --grades lab hobby --joint-friction 0.2 --link-mass 10 --cart-mass 5`; the cart is five times each grade's own: 10 kg on `lab`, 2.5 kg on `hobby`). Then `stage6.py run --n 1 --transitions 0_1 1_0` and `--n 2` with all twelve, on each grade (points `links1_mid`, `links2_mid`, and the same with `lab` and `hobby`), seed 21, 60 rigs, 2 s calibration.

**Prediction (written before the libraries or the runs).** `mid` and `lab`: all 14 transitions pass on each, pooled 99% or more, and the cart rule fails under 3% of the trials the links pass. `hobby` (12 bit encoders, 500 Hz, 4 ms delay, parts within 10%): both one-link transitions pass; of the twelve two-link ones eight or more pass, and the ones that do not end with the upper link up over a hanging lower one (01), the two-link form of 011. If `hobby` passes all 14, three links on `hobby` is worth a library; if one link fails there, the calibration or the hold does not survive the grade at all.

**Result on `mid` (2026-12-12).** All 14 pass, as predicted. One link: 59 and 60 of 60. Two links: nine transitions at 60, 11 to 00 at 57, 11 to 01 at 59, 716 of 720 in all (99.4%, 98.6 to 99.8). The cart rule fails no trial the links pass (predicted under 3%). All five losses are replans that did not pass their own check and were counted as failures; no trial that was run fell or left the band. The same trials with the nominal plan and tracker, no identification, score 95 to 100% on every one of the 14, so with one and two links on this rig the calibration buys nothing that shows at 60 trials; it is three links that need it.

**Result on `lab` and `hobby` (2026-12-13).**

| grade | one link (0 to 1, 1 to 0) | two links, of 12 passing | two links, trials | cart rule fails, links passing | what the failures are |
|---|---|---|---|---|---|
| `lab` | 60, 60 | 12 | 720 of 720 | 0 | none |
| `mid` | 59, 60 | 12 | 716 of 720 | 0 | 5 replans refused by their check |
| `hobby` | 46, 43 | 1 | 601 of 720 (83.5%) | 28 of 89 and 73 of 601 | 149 replans refused by their check, one cart at the track end |

- **`lab`: as predicted**, and cleaner: 840 of 840 under both rules.
- **`hobby`: wrong.** One link was predicted to pass and scores 46 and 43 of 60. Two links were predicted to pass eight or more of twelve, with the failures ending at 01; one of twelve passes (00 to 01, 59), the others score 39 to 56, and where they end makes no difference. By the prediction's own reading, the method does not survive the grade at all: one link is enough to fail it.
- **What fails on `hobby` is not the motion or the hold.** Of 150 failed trials, 149 never ran: the motion planned for the fitted rig did not pass its check against that fitted rig and the trial was counted as failed. Of the 691 trials that did run, 690 passed. So with `hobby`'s parts (12 bit encoders, 500 Hz, 4 ms delay, parts within 10%) a 2 s calibration gives a fit the planner cannot plan for on a fifth of the rigs, and when it can, the tracker carries it out. The refusals fall on the same rigs from one transition to the next (design effect 3.7 over the twelve), so it is a property of a rig's fit and not of a motion.
- **The uncalibrated controller is not a way round it.** On the same `hobby` trials the nominal plan and tracker score 55 and 60 of 60 with one link, better than the calibrated ones, but 18% to 100% across the twelve two-link transitions, under 60% on eight of them.
- **The cart rule fails a third of the one-link trials that pass on `hobby`** (28 of 89) and an eighth of the two-link ones: the cart is not at rest near the centre at the end. Run 16 showed the same from encoder resolution alone (16 of 58 at 12 bits on the swing-up).
- **Not established.** Which of `hobby`'s figures makes the fit unusable. Run 16 points at the 12 bit encoders, which on `mid` send the cart to the track end; here the same resolution with a 500 Hz loop shows up one step earlier, as a refused replan. A longer calibration and the encoder alone at `hobby`'s other figures are the runs that would separate them. Three links on `hobby` is not worth a library until one link passes.

## Run 18: the base rig on `lab`

`plan_all.py --n 3 --grades lab --joint-friction 0.2 --link-mass 10 --cart-mass 5`, then `stage6.py run --point lab --grade lab` on the eight transitions. The rig is `BASE_RIG` as the code defines it on a grade: the base links and joint friction on a cart five times the grade's own, so 10 kg here with `lab`'s 50 m/s² (587.5 N), 20 bit encoders, 2 kHz, 0.5 ms delay, parts within 2%.

**Prediction (written before the library).** All eight pass, 000 to 011 at 58 or more; pooled over the seven 99.5% or more; the cart rule passes 98% or more, because the tighter parts leave the hold at all-up quieter than on `mid`.

**Result (2026-12-13). Prediction held.** All eight pass: the seven pooled are 420 of 420 (99.1 to 100.0), 000 to 011 is 59 of 60 (predicted 58 or more), and the cart rule fails no trial at all (predicted 98% or more). The one loss is a hold at 011 of 5.3 degrees. All 56 three-link motions planned for the rig on the first pass. So the base rig's links on `lab`'s hardware are at least as good as on `mid`'s, and the restless cart at all-up on `mid` (3 trials of 60 over the cart rule's speed) is gone with `lab`'s tighter parts and finer encoders. Only the eight are scored on `lab`, on one seed.

## Run 19: chains of 20 transitions on the base rig

`score_calibrated_chains.py --n 3 --grade mid --joint-friction 0.2 --link-mass 10 --cart-mass 5 --integral --use-offsets --trials 60 --seed 21 --identify 2 --fits-from out/stage6/base/000_111.jsonl --length 20 --via 001_011=000 --out out/stage6_chains/base.jsonl`: each of the 60 rigs does a random walk of 20 transitions from all-down, each starting from the plant state the last one ended in, 001 to 011 through 000. The script gains the base rig's options for this (`--link-mass`, `--cart-mass`, `--integral`, `--use-offsets`).

**Prediction (written before the run).** From rest the transitions pool to 99.4% with the route (run 14 and 15), which alone would let 89% of chains finish. A chained start is not from rest: the cart is up to a few centimetres off the centre and, after all-up, moving at about 0.05 m/s. So: 45 to 55 of 60 rigs finish all 20; per step 98.5% or more of about 1,150 steps; half or more of the failed steps end at 011 or start from 111. Under 40 rigs finishing would mean the end state of a hold is a worse start than rest by more than the single-transition figures show.

**Result (2026-12-13). Prediction held on all three counts.** 52 of 60 rigs finished all 20 (predicted 45 to 55). 1,107 of 1,115 chained transitions succeeded, 99.3% (98.6 to 99.6), against 98.5% or more. Seven of the eight failed steps end at 011 (predicted half or more) and one is 010 to 111; none starts from 111 and fails for that reason: 125 of the 126 steps that start from all-up succeed.

- Every failure is a hold just outside the band (5.0 to 5.8 degrees against 5), on a replan that passed its check. No cart reaches the track end and no replan is refused in 1,115 steps.
- Into 011: 136 of 143 steps, 95.1%. Everything else: 971 of 972.
- The start of a chained step is close to rest: the cart is a median 0.7 cm from the centre (7 cm at most) and moving at a median 0.011 m/s (0.30 m/s at most, after all-up). A chained transition is no harder than one from rest: the rate from rest with the route is 99.4%.
- So what stops a chain on the base rig is the same thing that costs single transitions: the hold at 011 sits close to the 5 degree band on some rigs.

## Run 20: all 56 transitions on a second seed

`stage6.py run --point base_seed22 --seed 22 --transitions <all 56>`: the eight already scored there are kept. Other rigs, other pushes, the same libraries.

**Prediction (written before the 48 are run).** On seed 22 the eight scored 418 of 420 and 54 for 000 to 011, so 011 is weaker on these rigs than on seed 21's. The 49 not ending at 011: 48 or more pass, pooled 99.5% or more. Into 011: 001 to 011 fails again by the cart reaching the track end (under 45 of 60); of the other six, three to five pass, each loss a hold just outside the band, pooled 90 to 95%. So 51 to 54 of 56 pass directly. With both seeds pooled, every transition but those into 011 has an interval above 95% for the 49 as a group.

**Added before run 20 finished (2026-12-13, 51 of 56 scored): the route on the second seed.** `score_calibrated.py ... --route 001 000 011 --seed 22 --fits-from out/stage6/base_seed22/000_111.jsonl --out out/stage6_routes/001_000_011_seed22.jsonl`, as run 15 on seed 21. On seed 22, 001 to 011 scores 36 directly, and the route's two legs score 60 (001 to 000) and 54 (000 to 011).

**Prediction (written before this run).** The route scores what its second leg scores: 52 to 57 of 60, every loss a hold at 011 outside the band, no cart at the track end. So the route repairs the direct motion's failure on this seed as on the first, but it is more likely than not under 57, because on these rigs the hold at 011 itself is under the bar.

**Result (2026-12-13; seed 22, 60 rigs; the whole table is in `results.md` under "Every transition scored on the base point's second seed (22)", and the two seeds side by side under "Both seeds of the base point").**

| | predicted | scored |
|---|---|---|
| the 49 not ending at 011: passing | 48 or more | 49 |
| the 49: pooled | 99.5% or more | 2,932 of 2,940, 99.7% (99.4 to 99.9) |
| 001 to 011 | under 45, the cart at the track end | 36; the cart at the track end in 22 of 24 failures |
| the other six into 011: passing | three to five | 1 (101 to 011 at 57; the rest 54, 55, 55, 53, 56) |
| the other six: pooled | 90 to 95% | 330 of 360, 91.7% (83.5 to 96.0) |
| all 56: passing directly | 51 to 54 | 50 |
| the route 001 > 000 > 011 | 52 to 57, every loss a hold outside the band | 55; three holds outside the band, two with the cart at the track end |

- **The 49 are confirmed.** Every transition that does not end at 011 passes on the second seed as on the first: 5,869 of 5,880 on the two together (99.8%, 99.7 to 99.9), none under 57 of 60 on either. The eight losses on seed 22 are three on 010 to 001 with the cart at the track end, two replans that did not pass their check, two holds at all-up just outside the band and one cart at the track end on 101 to 111.
- **Into 011 the prediction was too kind, and so was seed 21.** The pooled rate is as predicted, but it is spread evenly, so five of the six sit just under the bar and only one passes. The losses are the same rigs every time: of the 30, 22 are four rigs (9, 30, 50, 55), each failing five or six of the six transitions with the hold 5.2 to 6.4 degrees out. One loss is not a hold: on rig 4 the cart reaches the track end in 000 to 011. So whether a transition into 011 passes on a seed is decided by how many of its 60 rigs hold 011 badly: two on seed 21, four or five on seed 22.
- **Both seeds together** (120 rigs): the six pool to 684 of 720, 95.0% (90.5 to 97.4). Three of them reach 95% of 120 (100 to 011, 101 to 011, 111 to 011) and three do not (000 to 011, 010 to 011 and 110 to 011, each at 113).
- **001 to 011 fails directly again** (36; 31 on seed 21), by the cart reaching the track end during the motion. **The route repairs it only as far as the hold at 011 allows:** 55 of 60 on this seed, 114 of 120 on the two (95.0%, 89.5 to 97.7). The prediction said no cart at the track end; two of the five losses are that (rigs 4 and 6, of which rig 4 does the same on 000 to 011 from rest), so the second leg carries its own rare runaway.
- **The claim of run 15 has to be narrowed.** "All 56 reach 95%" was true of seed 21's 60 rigs. On 120 rigs, the 49 pass without exception and the seven into 011 succeed 95.0% of the time as a group once 001 to 011 is done as a route (798 of 840, 90.7 to 97.4), with the single transitions scattered either side of the bar. A rig either holds 011 inside the band or sits just outside it for every start.
- The cart rule fails trials only at all-up again: 18, on rigs 2, 33 and 31 for 15 of them.

## Written, waiting for the GPU: a learned controller on an identified model (ruling 4)

Not run in the cloud: it needs hours of GPU training.

Fit one `mid` rig of the base set from its 2 s calibration. Train TQC (`scripts/train_tqc.py`) on the fitted model with no parameter spread, on 000 to 111, as a correction to the replanned reference and, separately, from scratch. Score each on that one rig (200 trials of pushes and jitter) and on the 59 other rigs' true parameters.

**Prediction.** On its own rig the trained controller reaches 95% within 12 plant hours, as TQC did on `lab` with nominal parts. On the other rigs it scores under 50%. If so, the recipe that works on hardware (Koo et al., 2026) works here too, and the README's "30 hours got nothing" describes training against unknown parts, not learning as such. `train_tqc.py` takes the grade's nominal parameters today; it needs a way to be given a fitted rig before this can run.
