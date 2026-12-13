# Stage 3a: raw measurements

The measurement record behind the stage 3a figures in [docs/reference/tracker.md](../../reference/tracker.md): the measured numbers, ladder lines and raw output of the stage's working reports, copied with their text unchanged (a few headings and file references reworded). The implementation notes, test-run logs and file lists of those reports are left out. "Task 3" to "Task 6" and "the final fix wave" are the steps of stage 3a in the order they were done. Scripts named here without a path were throwaway and are not in the repository. "README" in this file means the README of the time; that text is now in `docs/reference/tracker.md`.

## Task 3: the tracking policy and the hold

### Measured numbers (quiet plant, nominal parameters, key 0)

"Along" means the largest error over ticks 0..K. "Final" means the largest error over the last 1000 ticks.

| run | K, delay | failed | max cart err along | max angle err along | final angle err | final cart | peak \|cmd\|/f_max | rollout |
|---|---|---|---|---|---|---|---|---|
| 1-link mid 0->1 | 1500, 2 | no | 2.3e-4 m (tick 964) | 5.3e-4 rad (tick 401) | 1.5e-5 rad (0.0009 deg) | 1.4e-4 m | 0.345 | 1.4 s |
| 1-link mid 1->0 | 1500, 2 | no | 2.5e-4 m (tick 1479) | 8.7e-4 rad (tick 967) | 1.3e-4 rad (0.0076 deg) | 2.3e-4 m | 0.243 | 1.0 s |
| feedforward only (K_fb = 0), mid 0->1 | | test passes (feedback is needed) | | | | | | |
| 1-link lab 0->1, delay 0 (test) | 3000, 0 | no | 3.5e-4 m (tick 1997) | 5.7e-4 rad (tick 1616) | 0.0308 rad (1.77 deg); 0.0199 rad at the last tick | 0.0221 m | 0.196 | 1.0 s |
| 1-link lab 0->1, nominal delay (not a test) | 3000, 1 | no | 3.5e-4 m | 5.7e-4 rad | 0.0308 rad (1.77 deg) | 0.0221 m | 0.196 | 1.2 s |
| 3-link lab 000->111 (slow test) | 5000, 1 | **yes, tick 7910** | 8.0e-3 m (tick 5000 = K) | 0.0262 rad (tick 5000 = K) | diverged (cart off the track) | 0.998 m | 1.0 (saturated) | 1.7 s (pytest call 5.75 s with compile) |
| 2-link mid 00->11 (estimate test; tracking not asserted) | 2000, 2 | no | 0.042 m (tick 1875) | 0.166 rad (tick 1893) | 0.123 rad (7.1 deg) | 0.044 m | 0.786 | 1.7 s |

Estimate test (2-link mid): passes, so the estimate stays within 5e-3 of the true positions and 0.3 of the true velocities.

#### Lab one-link hold: a limit cycle, not an offset

The estimate error stays tiny throughout: cart 7e-7 m, angle 6e-6 rad, velocities 5e-4 and 8e-3. Tracking along the reference is fine. After the hand-over, the hold settles into a sustained oscillation with period about 1.5 s, angle ±0.03 rad and cart ±0.022 m. Its amplitude is the same over a 3 s hold and a 6 s hold. The angle error during the hold, every 500 ticks (0.25 s): +0.0001, -0.0004, -0.018, -0.027, 0.000, +0.025, +0.031, -0.006, -0.026, -0.026, +0.011, +0.028, +0.020. The test samples the last tick, which happens to land at 0.0199 rad.

Isolation runs (the plant, and the policy's model via patched `nominal`, both edited):

| change | final angle err (last 1000) |
|---|---|
| none | 0.0308 rad |
| no Coulomb at all | 8.3e-5 rad |
| no cart Coulomb, joint Coulomb kept | 0.0305 rad |
| no joint Coulomb, cart Coulomb kept | 4.6e-4 rad |

The joint Coulomb term causes it.

#### Three-link lab: the control diverges first, the estimate stays good

Time series (0.5 ms ticks, K = 5000):

| t | track ang err | est ang err | cmd/f_max |
|---|---|---|---|
| 4000 | 5.6e-4 | 2.7e-6 | +0.02 |
| 4500 | 2.1e-4 | 4.3e-6 | -0.04 |
| 4750 | 1.4e-3 | 5.3e-6 | -0.07 |
| 5000 (K) | 2.7e-2 | 3.4e-6 | -0.18 |
| 5500 | 0.20 | 2.6e-6 | 0.00 |
| 6000 | 0.63 | 4.0e-6 | -1.00 |

The cart fails at tick 7910. The estimate error stays at about 5e-6 rad until the final tick, so the controller, not the estimate, diverges first. Divergence starts about 0.2 s before the end of the reference, which is when joint speeds there fall toward zero.

#### Linear check

Per tick, the largest |eig(A - B K_T)| at the all-upright equilibrium. `A` is either `linearize_tick`'s (Coulomb zeroed) or the Jacobian of `tick_free` with the smoothed Coulomb slopes kept:

| n, grade | Coulomb zeroed (design) | both slopes | cart only | joint only |
|---|---|---|---|---|
| 1 mid | 0.99759 | 1.00033 | 1.00466 | 1.04123 |
| 1 lab | 0.99879 | 1.00089 | 1.00058 | 1.02910 |
| 1 hobby | 0.99519 | 1.00042 | 1.01229 | 1.05709 |
| 2 mid | 0.99795 | 1.00388 | 1.00571 | 1.16087 |
| 2 lab | 0.99897 | 1.04811 | 1.00165 | 1.11835 |
| 3 mid | 0.99813 | 1.00129 | 1.00917 | 1.07324 |
| 3 lab | 0.99907 | 1.01972 | 1.00300 | 1.05758 |

For three-link lab, 1.0197 per 0.5 ms tick is a growth rate of about 39 /s, consistent with the divergence above. For one-link lab, 1.0009 is about 1.8 /s, a slow instability that saturates once joint speeds exceed `eps = 1e-2 rad/s`, where Coulomb friction becomes a bounded torque. That is the limit cycle. One-link mid is also slightly unstable (1.0003) but saturates at a negligible amplitude, so it passes.

### What was ruled out

1. **Feedback sign.** Tracking along the reference is within 1e-3 rad for every one-link run, and `K_fb = 0` fails as expected.
2. **Index `j = min(t + delay, K)` for `u_ff`, `K_fb` and `z_ref`.** All three use `j`. Delays of 0, 1 and 2 give the same tracking quality, and the lab results with delay 0 and delay 1 are identical to 3 digits.
3. **Command used to advance the estimate.** The estimate error is at most 6e-6 rad in angle and 1e-6 m on the cart over every run, delays 0, 1 and 2.
4. **Feedforward reproduces the planned applied force.** Open loop with zero delay, `u_ff` alone: max |f_applied - fa_ref| is 3.6e-15 N (lab, n=1) and 1.8e-15 N (mid, n=1), and no `u_ff` entry is clipped.

### What would fix it (a design decision)

- Design the hold gain (and the gains near the end of the reference) so it stabilizes both the Coulomb-zeroed linearization and the one with the stick-regime slopes, for example by including the joint Coulomb slopes in `linearize_tick` where joint speeds are below `eps`.
- Or change the cost weights, which are Tunables.

Either changes Task 1 or Task 2 conventions or Tunables, which this task forbids.


### Friction and the hold (Steps A to C)

**Outcome: none of the gain-design families meets Step B criterion (1).** With three links at friction scale 1, every family on both grades fails (the cart leaves the track) after a 0.02 rad nudge. D0, the current design, is the best or tied for best in every row that matters. So I adopted no new family and the code is unchanged. Step C therefore stays as it was: the three-link slow test fails by growth and track failure, not by a bounded offset.

Scripts (all throwaway, all gitignored): `step_a_friction.py`, `step_a_sweep.py`, `step_a_extra.py` and `step_a_weights.py`. Raw output is in `step_a_out.txt` and `step_a_sweep_out.txt`.

How the families were built:
- **D0:** Coulomb zeroed in the linearization (the current design).
- **D1c:** the tanh terms of `tick_free` kept at the simulator widths, cart and joints.
- **D1z:** joint tanh kept, cart Coulomb zeroed.
- **D2:** joint tanh replaced by a total viscous joint damping `b_eq` on a log grid of 13 points from 1e-4 to 0.1, with cart Coulomb zeroed. `b_eq` is chosen to minimise the worst closed-loop radius over plant joint dampings on the same grid, with the plant's cart slope both on and off.

Each family's hold row (`K_T`, `L_T`) runs through the unchanged `make_policy`. The plant is the quiet nominal one, with the grade's delay, lag and quantization; only `p.mu_joint` is scaled in the plant, and the controller is always nominal.

#### Linear check: per-tick spectral radius of A − B K_T at all-up

"Fric" is the plant linearized with the tanh slopes (cart and joints). "Free" is the plant with Coulomb zeroed. "Worst" is over plant joint damping from 1e-4 to 0.2 (covering scale 2), with the cart slope on and off.

| case | D0 fric / free / worst | D1c fric / free | D1z fric / free | D2: pick b_eq, worst over grid |
|---|---|---|---|---|
| 1 mid | 1.0004 / 0.9976 / 1.052 | 0.9996 / 1.129 | 1.0000 / 1.064 | 1e-4 (= D0), 1.040 |
| 1 lab | 1.0011 / 0.9988 / 1.040 | 0.9998 / 1.045 | 0.9998 / 1.026 | 0.1, 1.025 |
| 2 mid | 1.0037 / 0.9980 / 1.169 | 0.9997 / 2.43 | 1.0010 / 2.13 | 1e-4 (= D0), 1.154 |
| 2 lab | 1.0475 / 0.9990 / 1.137 | 0.9999 / 1.86 | 1.0002 / 1.79 | 1e-4 (= D0), 1.116 |
| 3 mid | 1.0011 / 0.9981 / 1.066 | 1.0001 / 1.75 | 1.0017 / 3.53 | 1e-4 (= D0), 1.065 |
| 3 lab | 1.0170 / 0.9991 / 1.058 | 1.0002 / 3.27 | 1.0003 / 1.98 | 1e-4 (= D0), 1.054 |

**No `b_eq` gives a worst-case radius below 1 in any case.** The best worst case ranges from 1.025 to 1.154. Designs that see the stuck joint (D1) are strongly unstable against the slipping, frictionless plant, and designs that see free joints are unstable against the stuck ones. The minimax pick equals D0 in five of the six cases.

#### Simulation, 10 s, target all-up

The "hold" scenario starts exactly at equilibrium with an exact estimate. Nothing excites it: every family and scale gives 0.000 rad and no failure, so it is uninformative. The table shows "nudge": every link +0.02 rad, estimate at the true state.

Each cell is the max |θ| over links in the last 2 s (rad), or FAIL if the cart left the track. The dead zone is the largest `mu/(m g c)` at scale 1: 0.023 rad (n=1), 0.033 (n=2), 0.051 (n=3).

| case | family | scale 0 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| 1 mid | D0 = D2 | 0.002 | 0.016 | 0.032 | 0.065 |
| | D1c / D1z | 0.076 / 0.065 | 0.074 / 0.063 | 0.073 / 0.061 | 0.069 / 0.057 |
| 1 lab | D0 | 0.001 | 0.015 | 0.031 | 0.063 |
| | D1c / D1z / D2 (b_eq 0.1) | 0.071 / 0.050 / 0.050 | 0.068 / 0.049 / 0.049 | 0.067 / 0.047 / 0.047 | 0.063 / 0.044 / 0.044 |
| 2 mid | D0 = D2 | 0.002 | 0.069 | 0.139 | FAIL |
| | D1c, D1z | FAIL | FAIL | FAIL | FAIL |
| 2 lab | D0 = D2 | 0.000 | 0.060 | 0.121 | 0.235 |
| | D1c, D1z | FAIL | FAIL | FAIL | FAIL |
| 3 mid | D0 = D2 | 0.038 | FAIL | FAIL | FAIL |
| | D1c, D1z | FAIL | FAIL | FAIL | FAIL |
| 3 lab | D0 = D2 | 0.010 | FAIL | FAIL | FAIL |
| | D1c, D1z | FAIL | FAIL | FAIL | FAIL |

D0's one-link hold limit cycle scales with friction: about 1.4x the dead zone at every scale. That is within the 2x criterion, and at scale 1 it is 1.8 deg, inside the spec's 5 deg band. D0's two-link cycle is about 4x the dead zone at scale 1 (0.12 to 0.14 rad, 7 to 8 deg).

#### Extra checks on the three-link failure

These used the D0 hold at friction scale 1.

- **It is not a large-nudge effect.** A nudge of 0.002 rad also fails: 3 lab fails at 0.002, 0.005, 0.01 and 0.02 rad, and so does 3 mid.
- **It is not the cart Coulomb term.** Removing it from the plant still fails.
- **It is not the delay or predictor.** Zero delay in both plant and policy still fails.
- **A simulation sweep of D2 over all 13 `b_eq` values** (`step_a_sweep_out.txt`) finds no value that holds three links at scale 1 on either grade. At `b_eq` = 1e-2 the three-link angles stay small (0.03 to 0.06 rad), but the cart walks off the track. For two links on mid, `b_eq` = 1e-2 gives 0.050 to 0.055 rad at scales 0 to 1 but fails at 2. That is no better overall than D0, which fails only at scale 2 on mid.
- **Softer gains do not fix it either** (diagnostic only; the code's Tunables are unchanged). R x10, x100 and x1000 on D0 still fail three links at scales 0.5, 1 and 2 on both grades, and make the two-link cycle larger.

#### Choice and why

No family meets (1), so I kept **D0** (the existing `linearize_tick`, Coulomb zeroed) along the reference and for the hold.
- D0 is the only family that never fails at scale 0 and the only one that bounds two-link lab at every scale.
- On one link, D0's limit cycle is the smallest at scales 0 and 0.5 and scales with friction (1.4x the dead zone).
- D2's minimax pick equals D0 in five of the six cases. In the sixth (1 lab, `b_eq` = 0.1) it is worse: 0.047 rad at scale 1 against D0's 0.031, and a 0.050 rad cycle even at scale 0.
- D1 fails every two- and three-link nudge.

**No code changed.** `linearize_tick`, its tests, and `tracker.py` are as in the first report.

#### Step C, the planned tests (unchanged code)

- `test_zero_delay_grade_works` fails on a bounded, friction-sized limit cycle, not growth. The last-2-s amplitude is 0.031 rad (1.77 deg), against a dead zone of 0.023 rad (2x = 0.046). The assertion samples the last tick, which reads 0.0199 rad against the 0.01745 rad limit. **This needs a threshold ruling.**
- `test_three_links_track_on_a_quiet_lab_plant` (slow) fails by growth and track failure. At the hand-over (t = K = 5000) the error is 0.0266 rad and 8.0e-3 m. The cart leaves the track at tick 7910, so the final error has no meaning (23.8 rad, wound up). Rollout time was 1.7 s. The Step A table shows this is not specific to the tracker: three links cannot be held under joint stiction by any of the linear hold designs tried.
- The other five default tests pass. The full suite gives 1 failed (the zero-delay test) and 297 passed.

Nothing is committed.

### Friction threshold (Step D, Step E partial)

**Outcome: BLOCKED under rule 4.** No joint-friction scale passes both (a) and (b) for three links on `lab`. Scale 0 fails as well, so I did not write the two three-link tests, and nothing is committed.

The scripts are gitignored: `step_d_threshold.py` (raw output in `step_d_out.txt`) and `step_d_detail.py`. Setup:
- D0 design, quiet plant.
- `s` scales `mu_joint` in both the plant and the controller's model.
- (a) is a 0.02 rad nudge held for 10 s; the value is the largest |θ| over links in the last 2 s.
- (b) tracks the committed all-down to all-up reference, which was planned at s = 1, then holds 10 s; the value is the worst link error over that 10 s hold.

| case | s = 0 | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 1 |
|---|---|---|---|---|---|---|---|---|
| 2 lab (a) | 0.001 | 0.002 | 0.006 | 0.011 | 0.022 | 0.033 | 0.055 | 0.109 |
| 2 lab (b) | 0.134 | 0.133 | 0.133 | 0.133 | 0.130 | 0.125 | 0.111 | 0.129 |
| 2 mid (a) | 0.002 | 0.004 | 0.008 | 0.014 | 0.026 | 0.038 | 0.062 | 0.122 |
| 2 mid (b) | 0.120 | 0.118 | 0.116 | 0.112 | 0.100 | 0.089 | 0.108 | 0.182 |
| 3 lab (a) | 0.001 | 0.015 | 0.042 | 0.086 | 0.169 | 0.248 | FAIL | FAIL |
| 3 lab (b) | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |
| 3 mid (a) | 0.001 | 0.016 | 0.044 | 0.090 | 0.177 | 0.257 | FAIL | FAIL |
| 3 mid (b) | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |

(c) Stiffer weights, n = 3, s = 0.1 / 0.3. Here k means the angle and cart error scales are divided by k:

| case | (a) s = 0.1 / 0.3 | (b) s = 0.1 / 0.3 |
|---|---|---|
| lab, k = 3 | 0.077 / 0.219 | FAIL / FAIL |
| lab, k = 10 | 0.072 / FAIL | FAIL / FAIL |
| mid, k = 3 | 0.083 / FAIL | FAIL / FAIL |
| mid, k = 10 | FAIL / FAIL | FAIL / FAIL |

#### Why (b) fails at every scale (`step_d_detail.py`)

The two failure modes are different.

**s = 1:** tracking along the reference is excellent. The error stays below 0.01 rad until 2.48 s of 2.50 s, and is 0.026 rad at the hand-over. The hold then fails to joint stiction (as in Step A), with the cart leaving the track at 3.96 s.

**s < 1:** the committed reference was planned with s = 1 joint friction, so it is not a trajectory of the lower-friction plant. The tracker leaves the reference at about 0.13 s: the error exceeds 0.01 rad at 0.134 s on lab and 0.150 s on mid. Three links then fail mid-swing:

| case | fails at |
|---|---|
| lab s = 0 | 1.744 s |
| lab s = 0.02 | 1.746 s |
| lab s = 0.1 | 1.750 s |
| lab s = 0.3 | 1.768 s |
| mid s = 0 | 2.30 s |
| mid s = 0.1 | 2.20 s |

The time-varying LQR does not reject the swing-time friction-torque mismatch, even though the mismatch is at most 1e-3 N m per joint.

**Two links survive the same mismatch.** On lab they arrive with a 0.133 rad error at the hand-over and then settle: the last 2 s show 0.0007 rad at s = 0 and 0.011 at s = 0.1. Their (b) numbers above are therefore dominated by the arrival error, not the hold. At s = 1 they arrive at 0.0007 rad, and the hold then has a 0.109 rad stiction limit cycle.

**Consequence.** Three links pass the hold (a) for s ≤ 0.3, but no scale gives a working transition with references planned at s = 1. A demonstration at low friction would need references replanned with the same `mu_joint` scale; the planner's fingerprint already ties a library to its model. The alternative is a tracker that rejects the mismatch, and the stiffer weights in (c) do not help.


## Task 4: randomized trials

### Measured numbers

#### `summarize` of every `run_trials` call the tests make (GPU, same seeds as the tests)

| test call | summarize |
|---|---|
| 1-link mid (0,)->(1,), 200, full | rate 1.0, n 200, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 4.035, max_track_use 0.2151 |
| 1-link mid (1,)->(0,), 200, full | rate 1.0, n 200, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 0.483, max_track_use 0.2267 |
| 1-link hobby (0,)->(1,), 64, seed 3, full | rate 1.0, n 64, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 4.487, max_track_use 0.4661 |
| weak feedback (K_fb = 0), 1-link mid, 64, full | rate 0.0, n 64, median_settle_s nan, failed_track 0, failed_band 64, worst_hold_deg 301.26, max_track_use 0.2295 |
| shove (u_ff[-1] = 1e9, K_fb[-1] = 0), 1-link mid (1,)->(0,), 16, nominal | rate 0.0, n 16, median_settle_s nan, failed_track 16, failed_band 0, worst_hold_deg nan, max_track_use 0.9982 |
| band check, 1-link mid (0,)->(1,), 16, nominal | rate 1.0, n 16, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 0.0524, max_track_use 0.2026 |
| 2-link mid (0,0)->(1,1), 32, ideal, jf 0.02 | rate 1.0, n 32, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 0.229, max_track_use 0.3284 |
| 2-link mid (0,0)->(1,1), 32, nominal, jf 1.0 | rate 0.0, n 32, median_settle_s nan, failed_track 0, failed_band 32, worst_hold_deg 7.055, max_track_use 0.3698 |

`test_one_link_is_reliable_on_mid` passes, so Step 4's fallback was not needed. For reference, here are both one-link transitions at all three realism levels (200 trials):

| transition | realism | rate | worst_hold_deg | max_track_use |
|---|---|---|---|---|
| (0,)->(1,) | ideal | 1.0 | 1.873 | 0.2025 |
| (0,)->(1,) | nominal | 1.0 | 0.0524 | 0.2026 |
| (0,)->(1,) | full | 1.0 | 4.035 | 0.2151 |
| (1,)->(0,) | ideal | 1.0 | 0.0082 | 0.2023 |
| (1,)->(0,) | nominal | 1.0 | 0.0076 | 0.2022 |
| (1,)->(0,) | full | 1.0 | 0.483 | 0.2267 |

All of these had median_settle_s 0.0 and no failures. "Ideal" holds upright worse than "nominal" (1.87° vs 0.05°). This matches the about 1.8° default-friction limit cycle noted in the measured context. Removing quantization and delay does not remove that cycle on this plant.

Every successful trial in this report has `median_settle_s` 0.0: in the median trial, no link left the 5° band after the reference ended. The one-link full-realism worst hold of 4.0° to 4.5° (mid and hobby) is close to the 5° band.

#### Timing, 200-trial one-link call (1-link mid (0,)->(1,), full realism, `cuda:0`)

- First call (compile + run): 76.2 s. Second call (cached, run only): 71.7 s. Third call with seed 1: 72.9 s. Compile time is about 4.5 s; run time is about 72 s.
- For comparison (not required): 1000 trials on the GPU took 81.8 s, then 81.1 s. The same 200 trials on the CPU (`JAX_PLATFORMS=cpu`) took 33.0 s, then 29.8 s.

#### Extra: 3-link lab (0,0,0)->(1,1,1), 200 trials, `joint_friction = LOW_JOINT_FRICTION`

| realism | summarize | wall time |
|---|---|---|
| ideal | rate 1.0, n 200, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 0.855, max_track_use 0.7001 | 71.4 s |
| nominal | rate 1.0, n 200, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 0.862, max_track_use 0.7001 | 73.5 s |
| full | rate 0.6, n 200, median_settle_s 0.0, failed_track 80, failed_band 0, worst_hold_deg 4.828, max_track_use 0.99998 | 78.3 s |

Wall times include compile time and were measured while the full suite was also using the GPU. With full realism, three links succeed in 60% of trials. Every failure is the cart leaving the track; none is a band failure. The quiet plant already uses 70% of the track.


## Task 5: two and three links, tuning

### Step 2: the ladder before tuning (seed 0, 200 trials, joint friction 0.02)

Three links, `lab`, 000 to 111:

| level | rate | plant failures (ref / settle / hold) | band failures | worst hold | max track use |
|---|---|---|---|---|---|
| ideal | 1.000 | 0 | 0 | 0.86 deg | 0.70 |
| nominal | 1.000 | 0 | 0 | 0.86 deg | 0.70 |
| nominal+pushes | 1.000 | 0 | 0 | 4.62 deg | 0.70 |
| nominal+spread | 0.705 | 59 (5 / 54 / 0) | 0 | 0.99 deg | 1.00 |
| nominal+friction | 0.855 | 29 (23 / 6 / 0) | 0 | 2.06 deg | 1.00 |
| nominal+offsets | 1.000 | 0 | 0 | 0.86 deg | 0.70 |
| nominal+jitter | 1.000 | 0 | 0 | 0.86 deg | 0.70 (lab has no jitter: equals nominal) |
| full | 0.600 | 80 (34 / 46 / 0) | 0 | 4.83 deg | 1.00 |

`full` at seed 0 reproduces Task 4's 0.60. All five cases at `full` before tuning: 2 mid 00 to 11 0.945, 2 mid 11 to 00 1.000, 3 lab 000 to 111 0.600, 3 lab 111 to 000 0.965, 3 lab 010 to 101 0.190. Every line is in the appendix.

#### When and why the failures happen

The phase split alone is misleading: most `nominal+spread` failures are counted in the settle window, but they are decided during the reference. A diagnostic rollout of 32 `nominal+spread` trials (seed 0, case 000 to 111) with stored trajectories showed, for every failing trial:

- the cart was not near the end during the reference (peak 0.70, the same as nominal);
- the link angles followed the reference to within 0.02 to 0.04 rad until about 1.4 to 1.6 s (reference length 2.5 s), then one link (link 1 or 2) left it: more than 0.1 rad at 1.49 to 1.64 s, more than 0.5 rad within another 0.1 to 0.5 s;
- at the end of the reference the angle error was 5 to 30 rad (a link had gone round a different way), and the cart then ran off the track within about 0.3 s as the hold controller tried to unwind whole turns.

The friction failures look the same, starting at 1.42 s on link 1; in case 010 to 101 they start at about 1.1 s. A time series of one failing trial shows how: the tracking errors are small, then within 0.1 s the command goes from the feedforward level to the force limit in alternate directions (+0.43, -0.50, -1.0, +1.0 f_max), the cart velocity error jumps to 1 to 3 m/s, and the links diverge. The estimator is not the cause: its angle error stays under 0.02 rad and its rate error under 0.1 rad/s until the divergence.

The feedback force asked for by a 0.01 rad link-angle error, from the designed gains (fraction of f_max, worst single link), with the original Tunables:

| reference | hold | typical during reference | spikes |
|---|---|---|---|
| 3 lab 000 to 111 | 1.35 | 0.1 to 0.4 | 3.31 at 1.43 s, 2.07 at 1.82 s |
| 3 lab 111 to 000 | 0.13 | 0.1 to 1.2 | 4.15 at 0.88 s |
| 3 lab 010 to 101 | 1.11 | 0.2 to 0.8 | 3.37 at 1.15 s, 4.05 at 1.65 s |

The spikes coincide with the failure onsets (1.4 to 1.6 s for 000 to 111; 1.1 and 1.65 s for 010 to 101). 111 to 000 survives its spike because it ends hanging down.

#### Hypothesis (stated before changing anything)

The 2 % parameter spread and the friction draw (cart and joint friction times 0.5 to 2) leave a few hundredths of a radian of tracking error. Along these three-link references the time-varying LQR passes through short phases where it asks for 3 to 4 f_max per 0.01 rad (where a link whips over the top and the cart has little leverage on some direction of the state). There the error saturates the motor, the linearization stops holding, and a link goes round a different way. The track margin (the reference uses 0.70 of the track) is not the limit. Tunables that make the feedback gentler and leave the cart freer should help somewhat, but scaling Q and R moves the whole gain profile, spikes included (measured: the peak-to-hold ratio stays about 2.5 for R_FORCE from 0.03 to 3.0), so I did not expect them to reach 0.95.

### Step 3: tuning (one bounded pass)

All candidates: `full`, 200 trials, seed 0, three links `lab` 000 to 111 (a) and 010 to 101 (c). Values are error scales (larger = weaker weight). R_FORCE is a scale too: smaller R_FORCE = more expensive force = gentler feedback.

| # | change from the original Tunables | a | c | notes |
|---|---|---|---|---|
| 0 | none (Q_CART 0.05, Q_CART_RATE 0.5, R_FORCE 0.3) | 0.600 | 0.190 | 80 / 162 plant failures |
| 1 | R_FORCE 0.1 | 0.660 | 0.210 | a: 3 band failures |
| 2 | Q_ANGLE 0.02, Q_ANGLE_RATE 0.5 | 0.595 | 0.210 | |
| 3 | W_CART_RATE 0.05, W_ANGLE_RATE 0.25, W_FORCE 0.1 (observer noise x5) | 0.600 | 0.190 | no effect |
| 4 | R_FORCE 0.03 | 0.680 | 0.180 | 16 band failures each, worst hold 6.9 / 29.5 deg |
| 5 | Q_CART 0.2, Q_CART_RATE 2.0 | 0.750 | 0.235 | |
| 6 | Q_CART 0.2, Q_CART_RATE 2.0, R_FORCE 0.1 | 0.820 | 0.260 | |
| 7 | R_FORCE 0.03, Q_ANGLE 0.01, Q_ANGLE_RATE 0.2 | 0.815 | 0.255 | |
| 8 | R_FORCE 1.0 (stiffer) | 0.555 | 0.200 | worse |
| 9 | R_FORCE 3.0 (stiffer) | 0.550 | 0.185 | worse |
| 10 | Q_ANGLE 0.15, Q_ANGLE_RATE 3.0 | 0.445 | 0.140 | worse |
| 11 | Q_CART 0.5, Q_CART_RATE 5.0, R_FORCE 0.1 | 0.875 | 0.330 | rejected, see below |
| 12 | Q_CART 0.2, Q_CART_RATE 2.0, R_FORCE 0.1, Q_ANGLE 0.02, Q_ANGLE_RATE 0.5 | 0.800 | 0.285 | |
| 13 | **Q_CART 0.2, Q_CART_RATE 2.0, R_FORCE 0.05** | **0.875** | **0.325** | chosen |

Candidate 11 was as good on (a), slightly better on (c), and its re-check on the other cases was fine (seed 0: 111 to 000 1.000, 2 mid 0.975 / 1.000, one link 1.000 / 1.000; seed 1: a 0.845, 111 to 000 1.000, c 0.375, 2 mid 0.975 / 1.000). I rejected it because it slows the hold's slowest closed-loop mode from 0.49 s to 1.67 s (two links, `mid`, all up), and the existing `test_control_lqg.py::test_along_a_constant_system_converges_to_steady` then fails (the 10,000-tick Riccati recursion is off by 4.4e-5 relative; the test needs 1e-6). Candidate 13 gives 1.05 s and passes it. I did not change that test.

Changed Tunables (each within a factor of 10):

| Tunable | before | after | factor |
|---|---|---|---|
| Q_CART | 0.05 m | 0.2 m | 4 |
| Q_CART_RATE | 0.5 m/s | 2.0 m/s | 4 |
| R_FORCE | 0.3 f_max | 0.05 f_max | 1/6 |

Everything else (Q_ANGLE, Q_ANGLE_RATE, Q_FORCE, all W and V_FLOOR) is unchanged; no per-grade noise values (the observer candidate had no effect).

Re-check of the chosen values on the other cases, seed 0: 3 lab 111 to 000 1.000; 2 mid 00 to 11 0.960; 2 mid 11 to 00 1.000; one link `mid` (default joint friction, the one-link test's case) 0 to 1 0.975 (5 band failures, worst hold 5.68 deg; before tuning 1.000, worst 4.04 deg), 1 to 0 1.000. The tracker and LQG tests of Tasks 2 to 4 pass (54 tests including the slow ones, after updating `test_cost_and_noise_values`).

After tuning, the ladder for 000 to 111 (seed 0): `nominal+friction` went from 0.855 to 1.000; `nominal+spread` from 0.705 to 0.895, and its 21 remaining failures have the same signature (a link leaves the reference at 1.50 to 1.55 s, angle error at the end of the reference 6.4 to 7.4 rad, plant failure in the settle window). For 010 to 101: `nominal+spread` 0.415 to 0.725, `nominal+friction` 0.265 to 0.380, nearly all failures during the reference.

The price: the hold is softer. `nominal+pushes` worst hold on 000 to 111 went from 4.62 to 4.87 deg (the band is 5), and the one-link `mid` case now has a few band failures.

### Step 4: final rates at `full`, confirmation seed 1 (tuned on seed 0)

| case | before tuning (seed 1) | after tuning (seed 1) | plant failures ref / settle / hold | band failures | worst hold |
|---|---|---|---|---|---|
| 2 mid 00 to 11 | 0.930 | 0.970 | 6 / 0 / 0 | 0 | 3.19 deg |
| 2 mid 11 to 00 | not run | 1.000 | 0 | 0 | 1.27 deg |
| 3 lab 000 to 111 | 0.590 | 0.845 | 0 / 25 / 0 | 6 | 6.36 deg |
| 3 lab 111 to 000 | 0.995 | 1.000 | 0 | 0 | 0.82 deg |
| 3 lab 010 to 101 | 0.210 | 0.370 | 125 / 1 / 0 | 0 | 4.73 deg |
| 1 mid 0 to 1 (one-link test case) | 1.000 | 0.985 | 0 | 3 | 5.20 deg |
| 1 mid 1 to 0 | 1.000 | 1.000 | 0 | 0 | 1.20 deg |

On seed 0 (what the slow test runs): 0.960, 1.000, 0.875, 1.000, 0.325.

For the two cases below 0.95, the three ladder lines (after tuning, seed 0) and the failure split:

- 3 lab 000 to 111: nominal 1.000; nominal+spread 0.895 (21 plant failures: 0 ref / 21 settle / 0 hold); full 0.875 (24 plant failures: 1 / 23 / 0, plus 1 band failure). The settle-window failures are links that left the reference at about 1.5 s.
- 3 lab 010 to 101: nominal 1.000; nominal+spread 0.725 (54: 54 / 0 / 0); nominal+friction 0.380 (124: 122 / 2 / 0); full 0.325 (135: 131 / 4 / 0).

### Step 5: wider look (after tuning, seed 0, 200 trials, three links 000 to 111)

| grade | joint friction (references from) | ideal | nominal | full | notes |
|---|---|---|---|---|---|
| lab | 0.02 (0.02) | 1.000 | 1.000 | 0.875 | |
| mid | 0.02 (0.02) | 1.000 | 1.000 | 0.200 | nominal+spread 0.235, nominal+pushes 0.980 |
| hobby | 0.02 (0.02) | 1.000 | 1.000 | 0.000 | nominal+spread 0.000, nominal+friction 0.375, nominal+pushes 0.855 |
| lab | 0.05 (0.02, nearest planned) | 1.000 | 1.000 | 0.455 | 85 band failures at full; nominal+friction 0.750, nominal+pushes 0.855 |
| lab | 0.1 (0.02, nearest planned) | 0.000 | 0.000 | 0.135 | every nominal trial holds 6.0 deg off (band failure, no plant failure) |
| lab | 1.0 (default library) | 0.000 | 0.000 | 0.000 | all plant failures; at nominal all 200 in the settle window |

All lines are in the appendix.

### Step 6: demonstrations (`full`, seed 0, joint friction 0.02)

| command | outcome | file |
|---|---|---|
| `--n 3 --grade lab --start 000 --target 111` | success, worst hold 3.80 deg, peak track use 0.70 | out/tracker/n3_lab_000_111_seed0.mp4 |
| `--n 3 --grade lab --start 111 --target 000` | success, worst hold 0.20 deg, peak track use 0.74 | out/tracker/n3_lab_111_000_seed0.mp4 |
| `--n 3 --grade mid --start 000 --target 111` | failure: plant failed at 2.295 s, during the reference (ends 2.50 s) | out/tracker/n3_mid_000_111_seed0.mp4 |
| `--n 3 --grade hobby --start 000 --target 111` | failure: plant failed at 1.366 s, during the reference (ends 3.00 s) | out/tracker/n3_hobby_000_111_seed0.mp4 |

`out/` is git-ignored; the videos are not committed.


### Appendix: every ladder line (200 trials each; timings removed)

"pre" = original Tunables, "post" = after tuning. Failure split in brackets: during the reference, within SETTLE_S after it, later.

n3_lab_000_111_pre:
```
n=3 lab 000->111 joint_friction=0.02 references=0.02 trials=200 seed=0
ideal             rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.86 deg  max_track_use 0.70
nominal           rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.86 deg  max_track_use 0.70
nominal+pushes    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 4.62 deg  max_track_use 0.70
nominal+spread    rate 0.705 of 200  median_settle 0.00 s  failed_track 59 (ref 5, settle 54, hold 0)  failed_band 0  worst_hold 0.99 deg  max_track_use 1.00
nominal+friction  rate 0.855 of 200  median_settle 0.00 s  failed_track 29 (ref 23, settle 6, hold 0)  failed_band 0  worst_hold 2.06 deg  max_track_use 1.00
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.86 deg  max_track_use 0.70
nominal+jitter    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.86 deg  max_track_use 0.70
full              rate 0.600 of 200  median_settle 0.00 s  failed_track 80 (ref 34, settle 46, hold 0)  failed_band 0  worst_hold 4.83 deg  max_track_use 1.00
```

n3_lab_111_000_pre:
```
n=3 lab 111->000 joint_friction=0.02 references=0.02 trials=200 seed=0
ideal             rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.70
nominal           rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.70
nominal+pushes    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.51 deg  max_track_use 0.71
nominal+spread    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.06 deg  max_track_use 0.74
nominal+friction  rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.04 deg  max_track_use 0.72
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.01 deg  max_track_use 0.71
nominal+jitter    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.70
full              rate 0.965 of 200  median_settle 0.00 s  failed_track 7 (ref 7, settle 0, hold 0)  failed_band 0  worst_hold 0.53 deg  max_track_use 1.00
```

n3_lab_010_101_pre:
```
n=3 lab 010->101 joint_friction=0.02 references=0.02 trials=200 seed=0
ideal             rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.65 deg  max_track_use 0.30
nominal           rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.65 deg  max_track_use 0.30
nominal+pushes    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 3.30 deg  max_track_use 0.32
nominal+spread    rate 0.415 of 200  median_settle 0.00 s  failed_track 117 (ref 114, settle 3, hold 0)  failed_band 0  worst_hold 1.73 deg  max_track_use 1.00
nominal+friction  rate 0.265 of 200  median_settle 0.00 s  failed_track 147 (ref 141, settle 6, hold 0)  failed_band 0  worst_hold 1.35 deg  max_track_use 1.00
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.66 deg  max_track_use 0.31
nominal+jitter    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.65 deg  max_track_use 0.30
full              rate 0.190 of 200  median_settle 0.00 s  failed_track 162 (ref 158, settle 4, hold 0)  failed_band 0  worst_hold 2.95 deg  max_track_use 1.00
```

n2_mid_00_11_pre:
```
n=2 mid 00->11 joint_friction=0.02 references=0.02 trials=200 seed=0
ideal             rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.23 deg  max_track_use 0.33
nominal           rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.25 deg  max_track_use 0.33
nominal+pushes    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.36 deg  max_track_use 0.33
nominal+spread    rate 0.905 of 200  median_settle 0.00 s  failed_track 19 (ref 16, settle 3, hold 0)  failed_band 0  worst_hold 0.37 deg  max_track_use 1.00
nominal+friction  rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.62 deg  max_track_use 0.34
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.26 deg  max_track_use 0.33
nominal+jitter    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.34 deg  max_track_use 0.33
full              rate 0.945 of 200  median_settle 0.00 s  failed_track 11 (ref 8, settle 3, hold 0)  failed_band 0  worst_hold 1.70 deg  max_track_use 1.00
```

n2_mid_11_00_pre:
```
n=2 mid 11->00 joint_friction=0.02 references=0.02 trials=200 seed=0
ideal             rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.29
nominal           rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.29
nominal+pushes    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.43 deg  max_track_use 0.30
nominal+spread    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.07 deg  max_track_use 0.31
nominal+friction  rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.17 deg  max_track_use 0.32
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.02 deg  max_track_use 0.30
nominal+jitter    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.01 deg  max_track_use 0.29
full              rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.50 deg  max_track_use 0.33
```

n3_lab_000_111_post:
```
n=3 lab 000->111 joint_friction=0.02 references=0.02 trials=200 seed=0
ideal             rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.96 deg  max_track_use 0.70
nominal           rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.96 deg  max_track_use 0.70
nominal+pushes    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 4.87 deg  max_track_use 0.70
nominal+spread    rate 0.895 of 200  median_settle 0.00 s  failed_track 21 (ref 0, settle 21, hold 0)  failed_band 0  worst_hold 1.64 deg  max_track_use 1.00
nominal+friction  rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 2.48 deg  max_track_use 0.70
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.04 deg  max_track_use 0.70
nominal+jitter    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.96 deg  max_track_use 0.70
full              rate 0.875 of 200  median_settle 0.00 s  failed_track 24 (ref 1, settle 23, hold 0)  failed_band 1  worst_hold 5.18 deg  max_track_use 1.00
```

n3_lab_111_000_post:
```
n=3 lab 111->000 joint_friction=0.02 references=0.02 trials=200 seed=0
ideal             rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.70
nominal           rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.70
nominal+pushes    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.63 deg  max_track_use 0.74
nominal+spread    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.17 deg  max_track_use 0.75
nominal+friction  rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.33 deg  max_track_use 0.78
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.09 deg  max_track_use 0.73
nominal+jitter    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.70
full              rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.62 deg  max_track_use 0.83
```

n3_lab_010_101_post:
```
n=3 lab 010->101 joint_friction=0.02 references=0.02 trials=200 seed=0
ideal             rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.98 deg  max_track_use 0.30
nominal           rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.98 deg  max_track_use 0.30
nominal+pushes    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 3.94 deg  max_track_use 0.31
nominal+spread    rate 0.725 of 200  median_settle 0.00 s  failed_track 54 (ref 54, settle 0, hold 0)  failed_band 1  worst_hold 6.43 deg  max_track_use 1.00
nominal+friction  rate 0.380 of 200  median_settle 0.00 s  failed_track 124 (ref 122, settle 2, hold 0)  failed_band 0  worst_hold 2.02 deg  max_track_use 1.00
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.04 deg  max_track_use 0.31
nominal+jitter    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.98 deg  max_track_use 0.30
full              rate 0.325 of 200  median_settle 0.01 s  failed_track 135 (ref 131, settle 4, hold 0)  failed_band 0  worst_hold 4.09 deg  max_track_use 1.00
```

n3_mid_000_111_post:
```
n=3 mid 000->111 joint_friction=0.02 references=0.02 trials=200 seed=0
ideal             rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.06 deg  max_track_use 0.70
nominal           rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.06 deg  max_track_use 0.70
nominal+pushes    rate 0.980 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 4  worst_hold 5.96 deg  max_track_use 0.70
nominal+spread    rate 0.235 of 200  median_settle 0.00 s  failed_track 153 (ref 89, settle 64, hold 0)  failed_band 0  worst_hold 3.66 deg  max_track_use 1.00
nominal+friction  rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 3.07 deg  max_track_use 0.71
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.40 deg  max_track_use 0.70
nominal+jitter    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.29 deg  max_track_use 0.70
full              rate 0.200 of 200  median_settle 0.00 s  failed_track 155 (ref 84, settle 71, hold 0)  failed_band 5  worst_hold 7.87 deg  max_track_use 1.00
```

n3_hobby_000_111_post:
```
n=3 hobby 000->111 joint_friction=0.02 references=0.02 trials=200 seed=0
ideal             rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 2.11 deg  max_track_use 0.70
nominal           rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 2.64 deg  max_track_use 0.70
nominal+pushes    rate 0.855 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 29  worst_hold 6.53 deg  max_track_use 0.70
nominal+spread    rate 0.000 of 200  median_settle nan s  failed_track 200 (ref 158, settle 42, hold 0)  failed_band 0  worst_hold nan deg  max_track_use 1.00
nominal+friction  rate 0.375 of 200  median_settle 0.00 s  failed_track 118 (ref 60, settle 47, hold 11)  failed_band 7  worst_hold 5.88 deg  max_track_use 1.00
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 3.32 deg  max_track_use 0.82
nominal+jitter    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 3.21 deg  max_track_use 0.70
full              rate 0.000 of 200  median_settle nan s  failed_track 200 (ref 162, settle 38, hold 0)  failed_band 0  worst_hold nan deg  max_track_use 1.00
```

n3_lab_000_111_jf0.05_post:
```
n=3 lab 000->111 joint_friction=0.05 references=0.02 trials=200 seed=0
ideal             rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 2.87 deg  max_track_use 0.70
nominal           rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 2.88 deg  max_track_use 0.70
nominal+pushes    rate 0.855 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 29  worst_hold 6.35 deg  max_track_use 0.70
nominal+spread    rate 0.910 of 200  median_settle 0.00 s  failed_track 18 (ref 0, settle 18, hold 0)  failed_band 0  worst_hold 3.39 deg  max_track_use 1.00
nominal+friction  rate 0.750 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 50  worst_hold 6.56 deg  max_track_use 0.70
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 2.94 deg  max_track_use 0.70
nominal+jitter    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 2.88 deg  max_track_use 0.70
full              rate 0.455 of 200  median_settle 0.00 s  failed_track 24 (ref 1, settle 23, hold 0)  failed_band 85  worst_hold 8.43 deg  max_track_use 1.00
```

n3_lab_000_111_jf0.1_post:
```
n=3 lab 000->111 joint_friction=0.1 references=0.02 trials=200 seed=0
ideal             rate 0.000 of 200  median_settle nan s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 200  worst_hold 5.97 deg  max_track_use 0.70
nominal           rate 0.000 of 200  median_settle nan s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 200  worst_hold 6.01 deg  max_track_use 0.70
nominal+pushes    rate 0.000 of 200  median_settle nan s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 200  worst_hold 9.27 deg  max_track_use 0.70
nominal+spread    rate 0.000 of 200  median_settle nan s  failed_track 15 (ref 0, settle 15, hold 0)  failed_band 185  worst_hold 6.74 deg  max_track_use 1.00
nominal+friction  rate 0.250 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 150  worst_hold 13.14 deg  max_track_use 0.70
nominal+offsets   rate 0.000 of 200  median_settle nan s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 200  worst_hold 6.07 deg  max_track_use 0.70
nominal+jitter    rate 0.000 of 200  median_settle nan s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 200  worst_hold 6.01 deg  max_track_use 0.70
full              rate 0.135 of 200  median_settle 0.00 s  failed_track 26 (ref 2, settle 23, hold 1)  failed_band 147  worst_hold 14.87 deg  max_track_use 1.00
```

n3_lab_000_111_jf1_post:
```
n=3 lab 000->111 joint_friction=1 references=1 trials=200 seed=0
ideal             rate 0.000 of 200  median_settle nan s  failed_track 200 (ref 0, settle 200, hold 0)  failed_band 0  worst_hold nan deg  max_track_use 1.00
nominal           rate 0.000 of 200  median_settle nan s  failed_track 200 (ref 0, settle 200, hold 0)  failed_band 0  worst_hold nan deg  max_track_use 1.00
nominal+pushes    rate 0.000 of 200  median_settle nan s  failed_track 200 (ref 0, settle 181, hold 19)  failed_band 0  worst_hold nan deg  max_track_use 1.00
nominal+spread    rate 0.000 of 200  median_settle nan s  failed_track 200 (ref 64, settle 135, hold 1)  failed_band 0  worst_hold nan deg  max_track_use 1.00
nominal+friction  rate 0.000 of 200  median_settle nan s  failed_track 200 (ref 121, settle 79, hold 0)  failed_band 0  worst_hold nan deg  max_track_use 1.00
nominal+offsets   rate 0.000 of 200  median_settle nan s  failed_track 200 (ref 0, settle 176, hold 24)  failed_band 0  worst_hold nan deg  max_track_use 1.00
nominal+jitter    rate 0.000 of 200  median_settle nan s  failed_track 200 (ref 0, settle 200, hold 0)  failed_band 0  worst_hold nan deg  max_track_use 1.00
full              rate 0.000 of 200  median_settle nan s  failed_track 200 (ref 129, settle 71, hold 0)  failed_band 0  worst_hold nan deg  max_track_use 1.00
```


### Fix round 1

Review findings F1 to F6 (claims beyond what was measured). Only README text, test comments and xfail reason strings, the two scripts' options and printed line, and this report changed. No Tunable, threshold, trial condition, reference or assertion changed.

#### F1: spike numbers recomputed (README "Limits", `tests/test_control_evaluate.py` comment and xfail reasons)

Throwaway script `spike_check.py` (git-ignored): `trial_setup(3, "lab", start, target, 0.02, "full", 0.02)`, then `max_k |K_fb[k, 1+i]| * 0.01 / f_max` over all rows, link i = 1..3. The original Tunables were set by assigning `lqg.Q_CART, lqg.Q_CART_RATE, lqg.R_FORCE = 0.05, 0.5, 0.3` in the script (lqg.py untouched). Command: `./dev python spike_check.py`.

| transition | Tunables | largest demand (fraction of f_max per 0.01 rad) | link | time | hold row |
|---|---|---|---|---|---|
| 000 to 111 | committed (0.2, 2.0, 0.05) | 0.793 | 2 | 1.463 s | 0.327 |
| 000 to 111 | original (0.05, 0.5, 0.3) | 3.660 | 2 | 1.437 s | 1.350 |
| 010 to 101 | committed | 0.948 | 3 | 1.621 s | 0.225 |
| 010 to 101 | original | 4.151 | 3 | 1.646 s | 1.112 |

Raw output:
```
committed 000->111: max 0.793 f_max per 0.01 rad, link 2, t=1.463 s (tick 2925 of 5000); max over reference rows excluding hold row 0.793; hold row 0.327
committed 010->101: max 0.948 f_max per 0.01 rad, link 3, t=1.621 s (tick 3241 of 5000); max over reference rows excluding hold row 0.948; hold row 0.225
original  000->111: max 3.660 f_max per 0.01 rad, link 2, t=1.437 s (tick 2873 of 5000); max over reference rows excluding hold row 3.660; hold row 1.350
original  010->101: max 4.151 f_max per 0.01 rad, link 3, t=1.646 s (tick 3292 of 5000); max over reference rows excluding hold row 4.151; hold row 1.112
```
The original-Tunables peaks (3.66, 4.15) differ from the table in Step 2 above (3.31, 4.05 spikes quoted per time window, worst single link read by eye); the script's maxima are the authoritative figures.

The committed controller's largest demand is below the force limit (0.79 and 0.95 of f_max per 0.01 rad; a 0.011 to 0.013 rad error in one link would reach it). So the saturation explanation was established only on stored trajectories with the original Tunables; for the committed controller it is not established, and the README and tests now say the cause is unknown. The README also says what was tried: 13 candidates (table rows 1 to 13) varying R_FORCE, Q_CART, Q_CART_RATE, Q_ANGLE, Q_ANGLE_RATE and the observer noise, none reaching 0.95; the "scaling moves spikes together" statement is limited to the R_FORCE sweep (peak-to-hold ratio about 2.5 for R_FORCE 0.03 to 3.0) and was dropped as a general claim.

#### F2: joint friction 1.0 per level (README, after the wider-look table)

Replaced "fails within 2 s of the hand-over in every trial" with the per-level split from the `n3_lab_000_111_jf1_post` lines: ideal, nominal, jitter 200 in the settle window; pushes 181 / 19 later; offsets 176 / 24 later; spread 64 during the reference / 135 / 1 later; friction 121 / 79; full 129 during the reference / 71 in the window.

#### F3: seed-1 `full` lines (README headline table)

Command, one case at a time (new option `--levels` in `scripts/tracker_ladder.py`; `--seed` already existed; timings removed below):
`./dev python scripts/tracker_ladder.py --n N --grade G --start S --target T --seed 1 --levels full`
```
n=2 mid 00->11 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 0.970 of 200  median_settle 0.00 s  failed_track 6 (ref 6, settle 0, hold 0)  failed_band 0  worst_hold 3.19 deg  max_track_use 1.00
n=2 mid 11->00 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.27 deg  max_track_use 0.38
n=3 lab 000->111 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 0.845 of 200  median_settle 0.00 s  failed_track 25 (ref 0, settle 25, hold 0)  failed_band 6  worst_hold 6.36 deg  max_track_use 1.00
n=3 lab 111->000 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.82 deg  max_track_use 0.84
n=3 lab 010->101 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 0.370 of 200  median_settle 0.01 s  failed_track 126 (ref 125, settle 1, hold 0)  failed_band 0  worst_hold 4.73 deg  max_track_use 1.00
```
All five rates equal what the README had. One value differs: the median settle of 3 links 010 to 101 is 0.01 s, not 0.00 s; the README table now says 0.01 s and the sentence below it says four cases are 0.00 s and the last 0.01 s. The README table now cites this section as the source of the seed-1 figures.

#### F4: attribution per case (README, test comment, xfail reasons)

After-tuning single-effect lines (appendix, seed 0): 000 to 111 `nominal+spread` 0.895, `nominal+friction` 1.000 (only spread breaks it); 010 to 101 `nominal+spread` 0.725, `nominal+friction` 0.380 (both). No new run was needed. The xfail reasons now read, e.g. "only nominal+spread (0.895) still breaks it, nominal+friction is 1.000" and "nominal+spread (0.725) and nominal+friction (0.380) both break it".

#### F5: two-link cycle (README Limits)

The README now separates: (measured) three links at default joint friction fail in all 200 `nominal` trials (jf1 ladder line above), and two links hold a 0.11 to 0.14 rad (6 to 8 degree) cycle at default joint friction (Task 3 report, Step D, the Task 3 section above, a hold measurement outside `run_trials`); (pinned) `test_three_links_fall_at_default_joint_friction` pins failure or more than 20 degrees off, and `test_default_joint_friction_defeats_two_links` pins only `rate < 0.5` at `nominal` (32 trials).

#### F6: `scripts/demo_tracker.py`

Printed line now includes `references=<nearest_planned(jf)>`. Smoke run: `n=3 lab 000->111 joint_friction=0.02 references=0.02 seed=0: success, worst hold error 3.80 deg, peak track use 0.70`.


## Task 6: the low-friction variant

### Step 4: planning run (`plan_all.py --n 1 2 3 --joint-friction 0.02`, log in `out/plan_jf0.02.log`)

```
n=1 lab: planned 2, hold 2, 0 min
n=1 mid: planned 2, hold 2, 0 min
n=1 hobby: planned 2, hold 2, 0 min
n=2 lab: planned 12, hold 4, 0 min
n=2 mid: planned 12, hold 4, 0 min
n=2 hobby: planned 12, hold 4, 0 min
n=3 lab: planned 56, hold 8, 3 min
n=3 mid: planned 56, hold 8, 4 min
n=3 hobby: planned 56, hold 8, 8 min
Every three-link transition on lab is planned or a hold.
```
Every transition was planned or held in pass 1. No pass 2 or 3 ran, and there were no errors, `not_found` results or warnings. The run took about 15 minutes in total, faster than the 29 minutes of the default run. `n=3 lab 000_111` was planned with T 2.5 s (68.2 s of solve time). After the run, `git status` showed only `data/references_jf0.02/` as new; `data/references/` is unchanged.

### Measured numbers

All runs use the quiet plant, all-down to all-up, and plant and controller share the variant's nominal parameters. Errors are absolute differences from the reference; hold errors are measured from the reference's final state.

**Three links, lab, low joint friction (the goal test).** T = 2.5 s (K = 5000 ticks), then a 10 s hold.
- Largest tracking error along the reference: angle 3.4e-4 rad (0.020 deg), cart 1.6e-4 m.
- Error at the hand-over (tick K): links [1.43e-4, 9.1e-5, 5.5e-5] rad, cart 1.2e-4 m.
- Last 10 s (`tr.x[-20000:]`): worst link error per link [0.0150, 0.0080, 0.0046] rad. The maximum is 0.86 deg against the 2 deg threshold. Cart excursion is 7.6 mm against the 0.1 m threshold. The plant never failed.
- The hold settles within about 2 s into a steady limit cycle. Amplitude over the last 2 s is [0.0150, 0.0080, 0.0046] rad. That matches Task 3's measured 0.015 rad at friction scale 0.02. The peak error is flat at 0.0150 rad from second 2 to second 9.
- Peak command: 27.99 N, which is 0.257 of `f_max` (108.75 N).

**Two links, mid, low joint friction.** T = 2.0 s, then a 5 s hold.
- Along the reference: angle 2.9e-4 rad, cart 1.1e-4 m. At the hand-over: links [1.3e-4, 1.8e-5] rad, cart 8e-5 m.
- Last 2 s: worst link error [0.0044, 0.0016] rad, a maximum of 0.25 deg against the 1 deg threshold. Cart excursion is 1.75 mm. The plant never failed.
- Peak command: 28.41 N, which is 0.857 of `f_max` (33.15 N).

**Three links, lab, default joint friction (the test that pins the finding).**
- Along the reference: angle 0.026 rad (1.5 deg), cart 8.0 mm. Both reach their maximum at the hand-over, where the link errors are [0.0262, 5.5e-4, 4.9e-4] rad.
- The links fall within the first second of the hold: peak link error is 6.76 rad in that second.
- The plant fails at t = 3.955 s, 1.455 s after the hand-over. The cart excursion is about 0.998 m, so the cart reached the end of the track.
- Peak command: saturated at 1.0 `f_max`.
- The test passes.


## Final fix wave

### Rounding growth (found while testing I4)
A first version of `test_trials_record_the_cart_in_the_hold_and_at_the_end` compared `run_trials` with a stored `rollout` of the same trial (one link mid, full, seed 4). The hold-window peak matched, but the end position differed by 2.3 mm. `fix_enddiff.py` shows the two rollouts agree exactly for the first 10 samples (every 500 ticks), then differ by 4e-17, growing to 1e-12 by sample 21 and 2.3e-3 m at the end: rounding differences between `rollout` and `rollout_reduce` (different XLA programs) grow in the hunting hold. `rollout_reduce` unbatched and batched both reproduce `run_trials` exactly. The test now records the cart after every tick through `rollout_reduce` itself. Consequence: `demo_tracker.py`'s stored rollout can differ slightly from `run_trials` for the same seed; its docstring now says so.


### Appendix: raw measurement lines

#### Width check (`fix_width.py <eps> full`, one process per width, run in parallel)
```
eps_joint 0.001: xdot defaults (0.001, 0.001)
eps_joint 0.001: n=3 lab jf=0.02 PHYS_DT*stiffness at nominal 0.062
eps_joint 0.001: n=3 lab jf=1: nominal raised ValueError: friction too stiff for RK4: PHYS_DT * stiffness = 3.307 at the worst sample (friction x2, masses x0.98) exceeds STIFFNESS_LIMIT = 2.5 with PHYS_DT = 0.00025; li
eps_joint 0.001: n=3 lab jf=0.02 nominal (1 deterministic run): failed False fail_s inf (ref 2.50) hold_err 1.22 deg
eps_joint 0.001: n=3 lab jf=0.1 nominal (1 deterministic run): failed False fail_s inf (ref 2.50) hold_err 6.14 deg
eps_joint 0.001: n=2 mid jf=1 nominal (1 deterministic run): failed False fail_s inf (ref 2.00) hold_err 11.94 deg
eps_joint 0.001: n=3 lab jf=1: ValueError: friction too stiff for RK4: PHYS_DT * stiffness = 3.307 at the worst sample (friction x2, masses x0.98) exceeds STIFFNESS_LIMIT = 2.5 with PHYS_DT = 0.00025; links this short or light would give integ
eps_joint 0.001: n=3 lab 000->111 jf=0.02 full 200 trials seed 7: {'rate': 0.86, 'n': 200, 'median_settle_s': 0.0, 'failed_track': 23, 'failed_band': 5, 'worst_hold_deg': 7.252504015769277, 'max_track_use': 0.9998299640603407, 'fail_ref': 1, 'fail_settle': 22, 'fail_hold': 0}
eps_joint 0.01: xdot defaults (0.01, 0.001)
eps_joint 0.01: n=3 lab jf=0.02 PHYS_DT*stiffness at nominal 0.062
eps_joint 0.01: n=3 lab jf=1 PHYS_DT*stiffness at nominal 0.162
eps_joint 0.01: n=3 lab jf=0.02 nominal (1 deterministic run): failed False fail_s inf (ref 2.50) hold_err 0.96 deg
eps_joint 0.01: n=3 lab jf=0.1 nominal (1 deterministic run): failed False fail_s inf (ref 2.50) hold_err 6.02 deg
eps_joint 0.01: n=2 mid jf=1 nominal (1 deterministic run): failed False fail_s inf (ref 2.00) hold_err 11.98 deg
eps_joint 0.01: n=3 lab jf=1 nominal (1 deterministic run): failed True fail_s 4.24 (ref 2.50) hold_err 102.21 deg
eps_joint 0.01: n=3 lab 000->111 jf=0.02 full 200 trials seed 7: {'rate': 0.88, 'n': 200, 'median_settle_s': 0.0, 'failed_track': 23, 'failed_band': 1, 'worst_hold_deg': 7.304783143918685, 'max_track_use': 0.9998469255316584, 'fail_ref': 1, 'fail_settle': 22, 'fail_hold': 0}
eps_joint 0.1: xdot defaults (0.1, 0.001)
eps_joint 0.1: n=3 lab jf=0.02 PHYS_DT*stiffness at nominal 0.062
eps_joint 0.1: n=3 lab jf=1 PHYS_DT*stiffness at nominal 0.062
eps_joint 0.1: n=3 lab jf=0.02 nominal (1 deterministic run): failed False fail_s inf (ref 2.50) hold_err 0.25 deg
eps_joint 0.1: n=3 lab jf=0.1 nominal (1 deterministic run): failed False fail_s inf (ref 2.50) hold_err 1.78 deg
eps_joint 0.1: n=2 mid jf=1 nominal (1 deterministic run): failed False fail_s inf (ref 2.00) hold_err 12.05 deg
eps_joint 0.1: n=3 lab jf=1 nominal (1 deterministic run): failed True fail_s 3.63 (ref 2.50) hold_err 52.83 deg
eps_joint 0.1: n=3 lab 000->111 jf=0.02 full 200 trials seed 7: {'rate': 0.88, 'n': 200, 'median_settle_s': 0.0, 'failed_track': 23, 'failed_band': 1, 'worst_hold_deg': 6.014213874175531, 'max_track_use': 0.9997652614252047, 'fail_ref': 1, 'fail_settle': 22, 'fail_hold': 0}
```

#### Damping check and dead zones (`fix_checks.py bcrit`)
```
bcrit n=3 lab: nominal b_joint 0.0001; radius by b_joint: 1.0e-04:0.9996 1.6e-04:0.9996 2.5e-04:0.9996 4.0e-04:0.9996 6.3e-04:0.9996 1.0e-03:0.9998 1.6e-03:1.0004 2.5e-03:1.0009 4.0e-03:1.0015 6.3e-03:1.0019 1.0e-02:1.0032 1.6e-02:1.0050 2.5e-02:1.0062 4.0e-02:1.0063 6.3e-02:1.0044 1.0e-01:1.0007
   radius crosses 1 at b_joint = 1.183e-03 N m s/rad
   jf 0.02: mu_joint 2.0e-05 N m, slope at rest mu/0.01 = 2.0e-03 N m s/rad; per-link dead zone mu/(m g c) rad: 1.05e-04 1.30e-04 1.02e-03 (deg: 0.006 0.007 0.058)
   jf 1: mu_joint 1.0e-03 N m, slope at rest mu/0.01 = 1.0e-01 N m s/rad; per-link dead zone mu/(m g c) rad: 5.23e-03 6.52e-03 5.10e-02 (deg: 0.300 0.374 2.920)
bcrit n=3 mid: nominal b_joint 0.0001; radius by b_joint: 1.0e-04:0.9991 1.6e-04:0.9991 2.5e-04:0.9991 4.0e-04:0.9991 6.3e-04:0.9991 1.0e-03:0.9997 1.6e-03:1.0006 2.5e-03:1.0016 4.0e-03:1.0026 6.3e-03:1.0033 1.0e-02:1.0050 1.6e-02:1.0053 2.5e-02:1.0058 4.0e-02:1.0044 6.3e-02:1.0024 1.0e-01:1.0016
   radius crosses 1 at b_joint = 1.174e-03 N m s/rad
   jf 0.02: mu_joint 2.0e-05 N m, slope at rest mu/0.01 = 2.0e-03 N m s/rad; per-link dead zone mu/(m g c) rad: 1.05e-04 1.30e-04 1.02e-03 (deg: 0.006 0.007 0.058)
   jf 1: mu_joint 1.0e-03 N m, slope at rest mu/0.01 = 1.0e-01 N m s/rad; per-link dead zone mu/(m g c) rad: 5.23e-03 6.52e-03 5.10e-02 (deg: 0.300 0.374 2.920)
bcrit n=2 mid: nominal b_joint 0.0001; radius by b_joint: 1.0e-04:0.9990 1.6e-04:0.9990 2.5e-04:0.9990 4.0e-04:0.9991 6.3e-04:0.9991 1.0e-03:0.9991 1.6e-03:1.0005 2.5e-03:1.0026 4.0e-03:1.0051 6.3e-03:1.0103 1.0e-02:1.0192 1.6e-02:1.0263 2.5e-02:1.0327 4.0e-02:1.0380 6.3e-02:1.0416 1.0e-01:1.0428
   radius crosses 1 at b_joint = 1.427e-03 N m s/rad
   jf 0.02: mu_joint 2.0e-05 N m, slope at rest mu/0.01 = 2.0e-03 N m s/rad; per-link dead zone mu/(m g c) rad: 1.05e-04 6.52e-04 (deg: 0.006 0.037)
   jf 1: mu_joint 1.0e-03 N m, slope at rest mu/0.01 = 1.0e-01 N m s/rad; per-link dead zone mu/(m g c) rad: 5.23e-03 3.26e-02 (deg: 0.300 1.869)
bcrit n=1 mid: nominal b_joint 0.0001; radius by b_joint: 1.0e-04:0.9989 1.6e-04:0.9989 2.5e-04:0.9989 4.0e-04:0.9989 6.3e-04:0.9989 1.0e-03:0.9988 1.6e-03:0.9988 2.5e-03:0.9987 4.0e-03:0.9986 6.3e-03:0.9985 1.0e-02:0.9992 1.6e-02:1.0000 2.5e-02:1.0008 4.0e-02:1.0016 6.3e-02:1.0036 1.0e-01:1.0052
   radius crosses 1 at b_joint = 1.590e-02 N m s/rad
   jf 0.02: mu_joint 2.0e-05 N m, slope at rest mu/0.01 = 2.0e-03 N m s/rad; per-link dead zone mu/(m g c) rad: 4.53e-04 (deg: 0.026)
   jf 1: mu_joint 1.0e-03 N m, slope at rest mu/0.01 = 1.0e-01 N m s/rad; per-link dead zone mu/(m g c) rad: 2.27e-02 (deg: 1.298)
```

#### Determinism (`fix_checks.py determ`) and two-link default-friction hold (`fix_checks.py hold2`)
```
determ n=1 mid jf=1 nominal, 8 trials: unique hold_err 1 unique track_use 1
determ n=1 mid jf=1 ideal, 8 trials: unique hold_err 1 unique track_use 1
determ n=3 lab jf=0.02 nominal+jitter, 8 trials: unique hold_err 1 unique track_use 1
determ n=1 mid jf=1 nominal+jitter, 8 trials: unique hold_err 8 unique track_use 8
determ n=1 mid jf=1 nominal+pushes, 8 trials: unique hold_err 8 unique track_use 8
hold2 [Q_CART 0.2, Q_CART_RATE 2, R_FORCE 0.05] n=2 mid 00->11 jf=1 nominal (1 deterministic run): failed False hold_err 11.98 deg
hold2 [Q_CART 0.05, Q_CART_RATE 0.5, R_FORCE 0.3] n=2 mid 00->11 jf=1 nominal (1 deterministic run): failed False hold_err 7.01 deg
```

#### I6 push choice (`fix_walk.py`)
```
mid one link: track_half 0.75 band deg 5.0
walk 0.6 N: failed True fail_s 10.030 ref_s 1.500 hold window opens 3.500 hold_err 0.138 deg track_use 0.9999 success False
walk 0.7 N: failed True fail_s 6.274 ref_s 1.500 hold window opens 3.500 hold_err 0.279 deg track_use 1.0000 success False
walk 0.8 N: failed True fail_s 4.999 ref_s 1.500 hold window opens 3.500 hold_err 0.505 deg track_use 0.9996 success False
walk 1.0 N: failed True fail_s 3.937 ref_s 1.500 hold window opens 3.500 hold_err 1.377 deg track_use 0.9997 success False
walk 1.2 N: failed True fail_s 3.450 ref_s 1.500 hold window opens 3.500 hold_err 1.734 deg track_use 0.9999 success False
walk 1.5 N: failed True fail_s 3.055 ref_s 1.500 hold window opens 3.500 hold_err 1.942 deg track_use 0.9991 success False
```

#### Rollout vs reduced rollout (`fix_enddiff.py full`)
```
full run_trials end -0.019088824270956296 -0.20565723132658298 hold_cart 0.14146163031780118
full rollout     end -0.016789786937238527 -0.20639494101624464 s_end -0.016789786937238527 hold_cart 0.14146163031780118 argmax tick 4223
unbatched reduce vs rollout: max diff 0.002299037333717769 first > 1e-12 at sample 21 end -0.019088824270956296
batched   reduce vs rollout: max diff 0.002299037333717769 first > 1e-12 at sample 21 end -0.019088824270956296
batched diffs every 500 ticks: 0.0e+00 0.0e+00 0.0e+00 0.0e+00 0.0e+00 0.0e+00 0.0e+00 0.0e+00 0.0e+00 0.0e+00 3.5e-17 4.2e-17 4.2e-17 4.2e-17 1.6e-16 3.6e-16 4.2e-16 2.8e-16 3.8e-15 1.2e-14 4.0e-14 1.1e-12 4.0e-11 2.9e-06 1.2e-05 2.0e-03 2.3e-03
```

#### Stream A: floors RED with the original Tunables, cart and hunt statistics, one link at default friction
```
+ L=scratch
+ bash dev python -u fix_floor_red.py
original Tunables (0, 0, 0)->(1, 1, 1) floor 0.8: AssertionError: {'rate': 0.6, 'n': 200, 'median_settle_s': 0.0, 'failed_track': 80, 'failed_band': 0, 'worst_hold_deg': 4.828022502041773, 'max_track_use': 0.9999625861733432, 'fail_ref': 34, 'fail_settle': 46, 'fail_hold': 0, 'hold_err_median_deg': 2.4569585117758086, 'hold_err_p90_deg': 3.8735019461988864, 'hold_cart_median_m': 0.03400647012763563, 'hold_cart_max_m': 0.07561712729621954, 'end_cart_median_m': 0.009983450825803441, 'end_cart_max_m': 0.04906958669062451, 'end_speed_median_mps': 0.05147673602429509, 'end_speed_max_mps': 0.31316123185621747}
original Tunables (0, 1, 0)->(1, 0, 1) floor 0.3: AssertionError: {'rate': 0.19, 'n': 200, 'median_settle_s': 0.0, 'failed_track': 162, 'failed_band': 0, 'worst_hold_deg': 2.9518240094470674, 'max_track_use': 0.999994708482702, 'fail_ref': 158, 'fail_settle': 4, 'fail_hold': 0, 'hold_err_median_deg': 1.449270312321412, 'hold_err_p90_deg': 2.4524842592373592, 'hold_cart_median_m': 0.02049695654800274, 'hold_cart_max_m': 0.040417896221082626, 'end_cart_median_m': 0.008291714876453766, 'end_cart_max_m': 0.021288043407281555, 'end_speed_median_mps': 0.009127641776035339, 'end_speed_max_mps': 0.04467887231281679}
+ bash dev python -u fix_checks.py cart
cart [Q_CART 0.2, Q_CART_RATE 2, R_FORCE 0.05] n=3 lab 000->111 jf=0.02 full 64 seed 7: n 64 rate 0.8438 median_settle_s 0 failed_track 10 failed_band 0 worst_hold_deg 4.646 max_track_use 0.9996 fail_ref 1 fail_settle 9 fail_hold 0 hold_err_median_deg 2.879 hold_err_p90_deg 3.923 hold_cart_median_m 0.1041 hold_cart_max_m 0.2037 end_cart_median_m 0.05274 end_cart_max_m 0.1089 end_speed_median_mps 0.05202 end_speed_max_mps 0.2179
+ bash dev python -u fix_checks.py cart_orig
cart_orig [Q_CART 0.05, Q_CART_RATE 0.5, R_FORCE 0.3] n=3 lab 000->111 jf=0.02 full 64 seed 7: n 64 rate 0.625 median_settle_s 0 failed_track 24 failed_band 0 worst_hold_deg 4.63 max_track_use 0.9999 fail_ref 6 fail_settle 18 fail_hold 0 hold_err_median_deg 2.373 hold_err_p90_deg 3.925 hold_cart_median_m 0.03625 hold_cart_max_m 0.06261 end_cart_median_m 0.01005 end_cart_max_m 0.04543 end_speed_median_mps 0.04358 end_speed_max_mps 0.3469
+ bash dev python -u final_review_checks.py cart
6. [cart] 3 lab 000->111 full, 64 trials seed 7: successes 54, track_half 1.0, ref end cart -0.0000
   successes, hold window: peak |cart| m: median 0.1041 p90 0.1498 max 0.2037
   successes, hold window: peak |cart speed| m/s: median 0.2351 p90 0.3339 max 0.4772
   successes, end of trial: |cart| m: median 0.0527 p90 0.0938 max 0.1089  |cart speed| m/s: median 0.0520 p90 0.1714 max 0.2179
   successes: worst hold err deg: median 2.8791 p90 3.9225 max 4.6463
+ bash dev python -u final_review_checks.py cart_orig
6. [cart_orig] 3 lab 000->111 full, 64 trials seed 7: successes 40, track_half 1.0, ref end cart -0.0000
   successes, hold window: peak |cart| m: median 0.0363 p90 0.0500 max 0.0626
   successes, hold window: peak |cart speed| m/s: median 0.3387 p90 0.4767 max 0.8144
   successes, end of trial: |cart| m: median 0.0100 p90 0.0272 max 0.0454  |cart speed| m/s: median 0.0436 p90 0.1253 max 0.3469
   successes: worst hold err deg: median 2.3734 p90 3.9254 max 4.6304
+ bash dev python -u fix_checks.py one
one [Q_CART 0.2, Q_CART_RATE 2, R_FORCE 0.05] n=1 mid 0->1 jf=1 full 200 seed 0: n 200 rate 0.975 median_settle_s 0 failed_track 0 failed_band 5 worst_hold_deg 5.677 max_track_use 0.6135 fail_ref 0 fail_settle 0 fail_hold 0 hold_err_median_deg 2.972 hold_err_p90_deg 4.262 hold_cart_median_m 0.2202 hold_cart_max_m 0.3715 end_cart_median_m 0.1227 end_cart_max_m 0.3631 end_speed_median_mps 0.2369 end_speed_max_mps 0.5614
one [Q_CART 0.05, Q_CART_RATE 0.5, R_FORCE 0.3] n=1 mid 0->1 jf=1 full 200 seed 0: n 200 rate 1 median_settle_s 0 failed_track 0 failed_band 0 worst_hold_deg 4.035 max_track_use 0.2151 fail_ref 0 fail_settle 0 fail_hold 0 hold_err_median_deg 2.268 hold_err_p90_deg 3.445 hold_cart_median_m 0.03369 hold_cart_max_m 0.06434 end_cart_median_m 0.01714 end_cart_max_m 0.04527 end_speed_median_mps 0.08651 end_speed_max_mps 0.1939
```

#### Stream B: ladder smoke run (deterministic levels), seed-1 headline cases with the new columns, seeds 0 and 7
```
+ L=scratch
+ bash dev python -u scripts/tracker_ladder.py --n 1 --grade lab --start 0 --target 1 --trials 16 --joint-friction 1
n=1 lab 0->1 joint_friction=1 references=1 trials=16 seed=0
ideal             rate 1.000 of 1  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.96 deg  max_track_use 0.16  |  successes: hold_err median 1.96 p90 1.96 deg  cart in hold median 0.108 max 0.108 m  cart at end median 0.072 max 0.072 m, speed median 0.140 max 0.140 m/s  (deterministic, 1 run)  (6 s)
nominal           rate 1.000 of 1  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.64 deg  max_track_use 0.16  |  successes: hold_err median 1.64 p90 1.64 deg  cart in hold median 0.109 max 0.109 m  cart at end median 0.096 max 0.096 m, speed median 0.116 max 0.116 m/s  (deterministic, 1 run)  (3 s)
nominal+pushes    rate 1.000 of 16  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 2.30 deg  max_track_use 0.16  |  successes: hold_err median 2.00 p90 2.17 deg  cart in hold median 0.109 max 0.110 m  cart at end median 0.075 max 0.100 m, speed median 0.132 max 0.184 m/s  (5 s)
nominal+spread    rate 1.000 of 16  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 2.03 deg  max_track_use 0.16  |  successes: hold_err median 1.99 p90 2.02 deg  cart in hold median 0.108 max 0.110 m  cart at end median 0.066 max 0.095 m, speed median 0.146 max 0.184 m/s  (4 s)
nominal+friction  rate 1.000 of 16  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 4.03 deg  max_track_use 0.24  |  successes: hold_err median 2.19 p90 3.97 deg  cart in hold median 0.122 max 0.219 m  cart at end median 0.082 max 0.197 m, speed median 0.155 max 0.367 m/s  (4 s)
nominal+offsets   rate 1.000 of 16  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 2.00 deg  max_track_use 0.16  |  successes: hold_err median 1.99 p90 2.00 deg  cart in hold median 0.112 max 0.114 m  cart at end median 0.078 max 0.108 m, speed median 0.121 max 0.180 m/s  (4 s)
nominal+jitter    rate 1.000 of 1  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.64 deg  max_track_use 0.16  |  successes: hold_err median 1.64 p90 1.64 deg  cart in hold median 0.109 max 0.109 m  cart at end median 0.096 max 0.096 m, speed median 0.116 max 0.116 m/s  (deterministic, 1 run)  (3 s)
full              rate 1.000 of 16  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 4.05 deg  max_track_use 0.23  |  successes: hold_err median 2.18 p90 3.97 deg  cart in hold median 0.120 max 0.220 m  cart at end median 0.050 max 0.116 m, speed median 0.189 max 0.360 m/s  (5 s)
+ for c in "2 mid 00 11" "2 mid 11 00" "3 lab 000 111" "3 lab 111 000" "3 lab 010 101"
+ set -- 2 mid 00 11
+ bash dev python -u scripts/tracker_ladder.py --n 2 --grade mid --start 00 --target 11 --seed 1 --levels full
n=2 mid 00->11 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 0.970 of 200  median_settle 0.00 s  failed_track 6 (ref 6, settle 0, hold 0)  failed_band 0  worst_hold 3.19 deg  max_track_use 1.00  |  successes: hold_err median 1.75 p90 2.40 deg  cart in hold median 0.065 max 0.193 m  cart at end median 0.018 max 0.054 m, speed median 0.044 max 0.151 m/s  (62 s)
+ for c in "2 mid 00 11" "2 mid 11 00" "3 lab 000 111" "3 lab 111 000" "3 lab 010 101"
+ set -- 2 mid 11 00
+ bash dev python -u scripts/tracker_ladder.py --n 2 --grade mid --start 11 --target 00 --seed 1 --levels full
n=2 mid 11->00 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.27 deg  max_track_use 0.38  |  successes: hold_err median 0.43 p90 0.88 deg  cart in hold median 0.044 max 0.104 m  cart at end median 0.034 max 0.090 m, speed median 0.001 max 0.002 m/s  (63 s)
+ for c in "2 mid 00 11" "2 mid 11 00" "3 lab 000 111" "3 lab 111 000" "3 lab 010 101"
+ set -- 3 lab 000 111
+ bash dev python -u scripts/tracker_ladder.py --n 3 --grade lab --start 000 --target 111 --seed 1 --levels full
n=3 lab 000->111 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 0.845 of 200  median_settle 0.00 s  failed_track 25 (ref 0, settle 25, hold 0)  failed_band 6  worst_hold 6.36 deg  max_track_use 1.00  |  successes: hold_err median 2.94 p90 4.18 deg  cart in hold median 0.102 max 0.227 m  cart at end median 0.059 max 0.142 m, speed median 0.054 max 0.310 m/s  (63 s)
+ for c in "2 mid 00 11" "2 mid 11 00" "3 lab 000 111" "3 lab 111 000" "3 lab 010 101"
+ set -- 3 lab 111 000
+ bash dev python -u scripts/tracker_ladder.py --n 3 --grade lab --start 111 --target 000 --seed 1 --levels full
n=3 lab 111->000 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.82 deg  max_track_use 0.84  |  successes: hold_err median 0.29 p90 0.44 deg  cart in hold median 0.013 max 0.045 m  cart at end median 0.008 max 0.032 m, speed median 0.000 max 0.002 m/s  (59 s)
+ for c in "2 mid 00 11" "2 mid 11 00" "3 lab 000 111" "3 lab 111 000" "3 lab 010 101"
+ set -- 3 lab 010 101
+ bash dev python -u scripts/tracker_ladder.py --n 3 --grade lab --start 010 --target 101 --seed 1 --levels full
n=3 lab 010->101 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 0.370 of 200  median_settle 0.01 s  failed_track 126 (ref 125, settle 1, hold 0)  failed_band 0  worst_hold 4.73 deg  max_track_use 1.00  |  successes: hold_err median 2.07 p90 2.85 deg  cart in hold median 0.073 max 0.160 m  cart at end median 0.038 max 0.114 m, speed median 0.015 max 0.054 m/s  (55 s)
+ bash dev python -u fix_checks.py headline
headline [Q_CART 0.2, Q_CART_RATE 2, R_FORCE 0.05] n=3 lab 000->111 jf=0.02 full 200 seed 0: n 200 rate 0.875 median_settle_s 0 failed_track 24 failed_band 1 worst_hold_deg 5.184 max_track_use 1 fail_ref 1 fail_settle 23 fail_hold 0 hold_err_median_deg 2.696 hold_err_p90_deg 4.125 hold_cart_median_m 0.1006 hold_cart_max_m 0.2224 end_cart_median_m 0.046 end_cart_max_m 0.1558 end_speed_median_mps 0.05562 end_speed_max_mps 0.2592
headline [Q_CART 0.2, Q_CART_RATE 2, R_FORCE 0.05] n=3 lab 000->111 jf=0.02 full 200 seed 7: n 200 rate 0.88 median_settle_s 0 failed_track 23 failed_band 1 worst_hold_deg 7.305 max_track_use 0.9998 fail_ref 1 fail_settle 22 fail_hold 0 hold_err_median_deg 2.949 hold_err_p90_deg 4.048 hold_cart_median_m 0.1025 hold_cart_max_m 0.2073 end_cart_median_m 0.05235 end_cart_max_m 0.1372 end_speed_median_mps 0.05408 end_speed_max_mps 0.2284
```

### Numbers now in the README headline area
- Seed-1 rates (unchanged): 2 mid 00->11 0.970, 11->00 1.000; 3 lab 000->111 0.845, 111->000 1.000, 010->101 0.370 (all re-run, identical).
- Three links 000->111 other seeds: seed 0 0.875, seed 7 0.880.
- Sensitivity (Task 5, seed 0): 0.875 / 0.455 / 0.135 / 0.000 at joint friction 0.02 / 0.05 / 0.1 / 1.0.
- 000->111 seed 1, successful trials: hold error median 2.94, p90 4.18 deg; cart in hold median 0.102, max 0.227 m; at end max 0.142 m, 0.310 m/s. Original vs committed Tunables (64 trials seed 7): cart in hold median 0.036 / max 0.063 m against 0.104 / 0.204 m.
- Width check: 0.860 / 0.880 / 0.880 at 1e-3 / 1e-2 / 1e-1 rad/s (seed 7), 23 plant failures each.

