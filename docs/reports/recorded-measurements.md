# Measurements that used to be tests

Moved out of the test suite on 2026-12-10 (ruling of that date in `rulings.md`). Each was a measured rate or a measured failure asserted as a test, so the suite failed if the controller got better. They are figures of the uncalibrated tracker on the starting rig (links of 20 to 80 g), which is no longer the result. Nothing here was re-measured when it was moved; the figures are the ones the tests carried.

All use the committed controller constants of the time and the rule "every link within 5 degrees for 10 s, cart not judged".

## The starting joint friction (1e-3 N m) with the starting links

| Case | Measured | Was in |
|---|---|---|
| Two links, `mid`, 00 to 11, nominal plant (one deterministic run) | hold error 11.98 degrees, outside the band, plant not failed (7.01 degrees with the original constants) | `test_default_joint_friction_defeats_two_links` |
| Three links, `lab`, 000 to 111, nominal plant | the links fall, or end more than 20 degrees from the target | `test_three_links_fall_at_default_joint_friction` |

## Low joint friction (2e-5 N m), three links on `lab`, classical tracker, nominal plan

200 `full` trials.

| Transition | Seed 0 | Seed 1 | What breaks it (seed 0) | Was in |
|---|---|---|---|---|
| 000 to 111 | 0.875 | 0.845 | parameter spread alone gives 0.895; friction spread alone 1.000 | strict expected failure of the 0.95 target, floor 0.80 |
| 010 to 101 | 0.325 | 0.37 | parameter spread alone 0.725; friction spread alone 0.380 | strict expected failure of the 0.95 target, floor 0.30 |

With the original constants these were 0.600 and 0.190. Thirteen candidate tunings were tried and none reached 0.95; the cause was not established at the time. Probes 4 and 14 later showed it is the plan not fitting the rig.

## Design B (joint friction 3e-4 N m, 0.3 kg on the end of the last link), three links on `lab`

200 `full` trials, classical tracker, nominal plan.

| Transition | Seed 1 | Seed 7 | Was in |
|---|---|---|---|
| 000 to 111 | 0.185 | 0.170 | `test_design_b_swing_up_mostly_fails_under_full_realism` (asserted below 0.5) |
| 111 to 000 | 0.965 | 0.985 | floor 0.91 |
| 010 to 101 | 0.995 | 0.995 | floor 0.94 |

On seed 1 the swing-up reaches 0.375 with parameter spread alone and 0.540 with pushes alone.

## The trial-selected library with the damping-estimating tracker, three links on `lab`

200 `full` trials on seed 1. "Before" is the stored motion with the classical tracker and the hold scale of the time (200 trials, seed 3).

| Motion or route | Measured | Floor that was asserted | Before |
|---|---|---|---|
| 000 to 011 | 0.970 | 0.92 | 0.005 |
| 010 to 001 | 1.000 | 0.95 | 0.120 |
| 010 to 101 | 1.000 | 0.95 | 0.380 |
| 101 to 000 to 111 | 0.985 | 0.935 | 0.180 (the best direct motion reaches 0.19) |

## What the tests still check

That two links and the three-link swing-down are reliable at low joint friction (0.95 of 200), that design B's three motions succeed on the nominal plant, that every stored motion verifies against its model, and the mechanics of the trial code. These guard the code, not a result.
