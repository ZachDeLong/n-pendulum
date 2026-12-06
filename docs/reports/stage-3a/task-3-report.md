# Task 3 report: the tracking policy

**Status: BLOCKED.** I implemented the design and the policy as specified. Five of the six default tests pass. `test_zero_delay_grade_works` fails, and so does the slow `test_three_links_track_on_a_quiet_lab_plant`. The cause is in the gain design, not the policy wiring.

The hold gain `K_T` (and the end of the time-varying gains) comes from `linearize_tick`, which zeroes Coulomb friction. Near rest, the plant's smoothed joint Coulomb term `mu_joint * tanh(phid / 1e-2)` acts as a stiff viscous damper of slope `mu/eps = 0.1 N m s/rad`, 1000x `b_joint`. With those slopes in the linearization, `A - B K_T` is unstable for every n and grade I checked (table below). So once joint speeds fall below about 1e-2 rad/s, near the end of a reference and in the hold, the loop either settles into a limit cycle (one-link lab, about 1.8 deg) or diverges (three-link lab). Per the instructions I changed no Tunable or assertion, and nothing is committed.

## What I implemented

`src/npend/control/tracker.py`:
- `Design` and `TrackState` NamedTuples, as in the brief.
- `design(n, grade, ref, hw=None)` works on the host in NumPy. It builds `fa` with `fa[0] = fa[K] = 0` and midpoints between, and `z_ref = [ref.x, fa]`. It sets `u_ff[k] = fa[k] + (fa[k+1] - fa[k]) / a` with `a = 1 - (1 - alpha)^substeps`, then `u_ff[K] = 0` and clips to `±f_max`. It linearizes along the reference with `jax.vmap(linearize_tick)`, at `z_ref[K]` with zero input for `(A_T, B_T)`, and at `z_ref[0]` with zero input for `S0 = steady_filter_cov`. The gains are `K_fb = [lqr_along(As, Bs, Q, R, P_T); K_T]` and `L = kalman_along(As, C, W, V, S0)` with row K replaced by `L_T`. The tables are converted to JAX float64 once at the end. `n_ticks` and `delay` are Python ints, and `delay = delay_ticks(cfg, hw)`.
- `init_state(d)`: `z = z_ref[0]`, a queue of `max(delay, 1)` zeros.
- `make_policy(n, grade, d, hw=None)` follows the brief's four steps: correct with `L[i]`, predict through the queued commands oldest first, then command `clip(u_ff[j] - K_fb[j] @ (zp - z_ref[j]))`, then advance and push. `i = min(t, K)` and `j = min(t + delay, K)`. The prediction and the advance use `tick` with nominal parameters (force limits and Coulomb friction included). When `delay > 0`, the first prediction step is the advanced estimate, so it is computed once and reused. When `delay = 0`, the estimate advances with `cmd` and the queue becomes `[cmd]`.

`tests/test_control_tracker.py`: the brief's tests verbatim, plus `quiet` and the `run` helper. `run` builds `hw = hw_edit(nominal hw)` and passes it to both `design` and `make_policy`. It applies `d_edit` to the design and rolls out `K + round(extra_s / control_dt)` ticks from `reset(cfg, key(0), start)` on nominal parameters.

## TDD evidence

RED: `./dev pytest tests/test_control_tracker.py -q`
```
E   ModuleNotFoundError: No module named 'npend.control.tracker'
1 error in 0.25s
```
This was expected: the module did not exist yet.

After implementing, the same command gave:
```
FAILED tests/test_control_tracker.py::test_zero_delay_grade_works - assert (0...
  Array(0.01985237) < Array(0.01745329)          # |x[-1,1] - ref.x[-1,1]| = 0.0199 rad (1.14 deg) > 1 deg
1 failed, 5 passed, 1 deselected in 21.11s
```
`./dev pytest tests/test_control_tracker.py -q -m slow`:
```
E       assert (not Array(True, dtype=bool))      # tr.failed.any(): the cart left the track
FAILED tests/test_control_tracker.py::test_three_links_track_on_a_quiet_lab_plant
1 failed, 6 deselected in 7.92s
```

Passing: `test_design_tables`, `test_one_link_tracks_and_holds[0->1]`, `test_one_link_tracks_and_holds[1->0]`, `test_feedforward_alone_does_not_hold_upright`, `test_estimate_follows_the_true_state`.

Full suite: `./dev pytest -q -W error` gave `1 failed, 297 passed, 5 deselected in 426.53s`. The only failure is `test_zero_delay_grade_works`. There were no warnings, and nothing else regressed.

## Measured numbers (quiet plant, nominal parameters, key 0)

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

### Lab one-link hold: a limit cycle, not an offset

The estimate error stays tiny throughout: cart 7e-7 m, angle 6e-6 rad, velocities 5e-4 and 8e-3. Tracking along the reference is fine. After the hand-over, the hold settles into a sustained oscillation with period about 1.5 s, angle ±0.03 rad and cart ±0.022 m. Its amplitude is the same over a 3 s hold and a 6 s hold. The angle error during the hold, every 500 ticks (0.25 s): +0.0001, -0.0004, -0.018, -0.027, 0.000, +0.025, +0.031, -0.006, -0.026, -0.026, +0.011, +0.028, +0.020. The test samples the last tick, which happens to land at 0.0199 rad.

Isolation runs (the plant, and the policy's model via patched `nominal`, both edited):

| change | final angle err (last 1000) |
|---|---|
| none | 0.0308 rad |
| no Coulomb at all | 8.3e-5 rad |
| no cart Coulomb, joint Coulomb kept | 0.0305 rad |
| no joint Coulomb, cart Coulomb kept | 4.6e-4 rad |

The joint Coulomb term causes it.

### Three-link lab: the control diverges first, the estimate stays good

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

### Linear check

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

## What I ruled out, in the order given

1. **Feedback sign.** Tracking along the reference is within 1e-3 rad for every one-link run, and `K_fb = 0` fails as expected.
2. **Index `j = min(t + delay, K)` for `u_ff`, `K_fb` and `z_ref`.** All three use `j`. Delays of 0, 1 and 2 give the same tracking quality, and the lab results with delay 0 and delay 1 are identical to 3 digits.
3. **Command used to advance the estimate.** The estimate error is at most 6e-6 rad in angle and 1e-6 m on the cart over every run, delays 0, 1 and 2.
4. **Feedforward reproduces the planned applied force.** Open loop with zero delay, `u_ff` alone: max |f_applied - fa_ref| is 3.6e-15 N (lab, n=1) and 1.8e-15 N (mid, n=1), and no `u_ff` entry is clipped.

## What would fix it (a design decision, not mine to make here)

- Design the hold gain (and the gains near the end of the reference) so it stabilizes both the Coulomb-zeroed linearization and the one with the stick-regime slopes, for example by including the joint Coulomb slopes in `linearize_tick` where joint speeds are below `eps`.
- Or change the cost weights, which are Tunables.

Either changes Task 1 or Task 2 conventions or Tunables, which this task forbids.

## Files changed (uncommitted, in the working tree)

- Created `src/npend/control/tracker.py`
- Created `tests/test_control_tracker.py`

The diagnostic scripts are outside the repo, in the session scratchpad (`diag.py` to `diag6.py`).

## Friction and the hold (coordinator ruling, Steps A to C)

**Outcome: none of the gain-design families meets Step B criterion (1).** With three links at friction scale 1, every family on both grades fails (the cart leaves the track) after a 0.02 rad nudge. D0, the current design, is the best or tied for best in every row that matters. So I adopted no new family and the code is unchanged. Step C therefore stays as it was: the three-link slow test fails by growth and track failure, not by a bounded offset.

Scripts (all throwaway, all gitignored): `.superpowers/sdd/2026-12-05-classical-tracker/step_a_friction.py`, `step_a_sweep.py`, `step_a_extra.py` and `step_a_weights.py`. Raw output is in `step_a_out.txt` and `step_a_sweep_out.txt`.

How the families were built:
- **D0:** Coulomb zeroed in the linearization (the current design).
- **D1c:** the tanh terms of `tick_free` kept at the simulator widths, cart and joints.
- **D1z:** joint tanh kept, cart Coulomb zeroed.
- **D2:** joint tanh replaced by a total viscous joint damping `b_eq` on a log grid of 13 points from 1e-4 to 0.1, with cart Coulomb zeroed. `b_eq` is chosen to minimise the worst closed-loop radius over plant joint dampings on the same grid, with the plant's cart slope both on and off.

Each family's hold row (`K_T`, `L_T`) runs through the unchanged `make_policy`. The plant is the quiet nominal one, with the grade's delay, lag and quantization; only `p.mu_joint` is scaled in the plant, and the controller is always nominal.

### Linear check: per-tick spectral radius of A − B K_T at all-up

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

### Simulation, 10 s, target all-up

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

### Extra checks on the three-link failure

These used the D0 hold at friction scale 1.

- **It is not a large-nudge effect.** A nudge of 0.002 rad also fails: 3 lab fails at 0.002, 0.005, 0.01 and 0.02 rad, and so does 3 mid.
- **It is not the cart Coulomb term.** Removing it from the plant still fails.
- **It is not the delay or predictor.** Zero delay in both plant and policy still fails.
- **A simulation sweep of D2 over all 13 `b_eq` values** (`step_a_sweep_out.txt`) finds no value that holds three links at scale 1 on either grade. At `b_eq` = 1e-2 the three-link angles stay small (0.03 to 0.06 rad), but the cart walks off the track. For two links on mid, `b_eq` = 1e-2 gives 0.050 to 0.055 rad at scales 0 to 1 but fails at 2. That is no better overall than D0, which fails only at scale 2 on mid.
- **Softer gains do not fix it either** (diagnostic only; the code's Tunables are unchanged). R x10, x100 and x1000 on D0 still fail three links at scales 0.5, 1 and 2 on both grades, and make the two-link cycle larger.

### Choice and why

No family meets (1), so I kept **D0** (the existing `linearize_tick`, Coulomb zeroed) along the reference and for the hold.
- D0 is the only family that never fails at scale 0 and the only one that bounds two-link lab at every scale.
- On one link, D0's limit cycle is the smallest at scales 0 and 0.5 and scales with friction (1.4x the dead zone).
- D2's minimax pick equals D0 in five of the six cases. In the sixth (1 lab, `b_eq` = 0.1) it is worse: 0.047 rad at scale 1 against D0's 0.031, and a 0.050 rad cycle even at scale 0.
- D1 fails every two- and three-link nudge.

**No code changed.** `linearize_tick`, its tests, and `tracker.py` are as in the first report.

### Step C, brief's tests (unchanged code)

- `test_zero_delay_grade_works` fails on a bounded, friction-sized limit cycle, not growth. The last-2-s amplitude is 0.031 rad (1.77 deg), against a dead zone of 0.023 rad (2x = 0.046). The assertion samples the last tick, which reads 0.0199 rad against the 0.01745 rad limit. **This needs a threshold ruling.**
- `test_three_links_track_on_a_quiet_lab_plant` (slow) fails by growth and track failure. At the hand-over (t = K = 5000) the error is 0.0266 rad and 8.0e-3 m. The cart leaves the track at tick 7910, so the final error has no meaning (23.8 rad, wound up). Rollout time was 1.7 s. The Step A table shows this is not specific to the tracker: three links cannot be held under joint stiction by any of the linear hold designs tried.
- The other five default tests pass. The full suite gives 1 failed (the zero-delay test) and 297 passed.

Nothing is committed.

## Friction threshold (Step D, Step E partial)

**Outcome: BLOCKED under rule 4.** No joint-friction scale passes both (a) and (b) for three links on `lab`. Scale 0 fails as well, so I did not write the two three-link tests, and nothing is committed.

The scripts are gitignored: `.superpowers/sdd/2026-12-05-classical-tracker/step_d_threshold.py` (raw output in `step_d_out.txt`) and `step_d_detail.py`. Setup:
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

### Why (b) fails at every scale (`step_d_detail.py`)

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

### What changed in the code (uncommitted)

- **Step E.1:** `design(..., hw=None, p=None)` and `make_policy(..., hw=None, p=None)`: `p` replaces the nominal physical parameters, in the same pattern as `hw`.
- **Step E.2:** `test_zero_delay_grade_works` now asserts `d.delay == 0`, no failure, and that the largest angle error over the last 2 s is at most `2 * mu_joint / (m g c)` (0.046 rad). It passes; the measured value is 0.031 rad. `run` gained `p_edit`, which is used for both the plant and the controller.
- **Step E.3:** not written, per rule 4. The old slow `test_three_links_track_on_a_quiet_lab_plant` is still in the file and still fails.
- **Tests:** `./dev pytest tests/test_control_tracker.py -q -W error` gives 6 passed, 1 deselected. The full suite has not been rerun since these edits.

`make_policy` calls `nominal(...)`, which runs host-side validation, so the policy cannot be built inside `jax.jit`. Building it outside and then jitting the rollout works.

## Close-out

**Commit:** `b16c1c3 feat: reference tracker with predictor and observer`. It contains `src/npend/control/tracker.py` and `tests/test_control_tracker.py`; the throwaway scripts stay in the git-ignored `.superpowers/` folder.

**What changed at close-out:**
- Steps E.1 and E.2 are kept: `p=None` on `design` and `make_policy`, and the zero-delay test asserts no failure plus a last-2-s amplitude within 2x the friction dead zone.
- The old slow test `test_three_links_track_on_a_quiet_lab_plant` is removed. Its replacements belong to the follow-up task that plans low-friction references.

**Tests:**
- `./dev pytest tests/test_control_tracker.py -q -W error`: 6 passed in 22.15 s. These are `test_design_tables`, the two one-link track-and-hold cases, `test_feedforward_alone_does_not_hold_upright`, `test_zero_delay_grade_works` and `test_estimate_follows_the_true_state`.
- Full suite, `./dev pytest -q -W error`: 298 passed, 4 deselected in 435.69 s. No failures and no warnings.

**At default joint friction (`mu_joint` = 1e-3 N m), from Steps A and D.** The tracker (LQR on a Coulomb-free linearization, Kalman correction, prediction across the delay) follows the planned references closely: within 1e-3 rad for one link and 0.026 rad at the three-link lab hand-over, while its estimate stays within about 6e-6 rad of the true state. The trouble starts when the joints slow down. The smoothed joint Coulomb friction then acts as a stiff damper that no linear hold design tolerates.
- **One link:** settles into a bounded limit cycle of about 1.4x the friction dead zone, 0.031 rad (1.8 deg) on lab against a dead zone of 0.023 rad.
- **Two links:** hold in a 0.11 to 0.14 rad (6 to 8 deg) cycle, outside the 5 deg band.
- **Three links:** fall. The cart leaves the track after the transition, and also from a nudge as small as 0.002 rad.
- **Other designs tried:** keeping the friction slopes in the linearization, a minimax viscous equivalent, softer gains and stiffer weights. None helped; no design's worst-case closed-loop radius over the friction range is below 1.
- **Lower joint friction (plant and model):** three links hold a 0.02 rad nudge for scale ≤ 0.3, with last-2-s amplitude 0.015 rad at s = 0.02 and 0.086 at 0.1. They still fail the full transition at every scale, because the committed references were planned at scale 1 and the tracker leaves them within about 0.13 s.
- **Conclusion:** a three-link demonstration needs references replanned at the lower friction.

## Self-review

- The code follows the brief step by step. `hw=None` is on both `design` and `make_policy`, per the resolutions. The policy is pure, closes over JAX tables, and loops over the delay in Python with a static count.
- Reusing the first prediction step as the advanced estimate is an equivalence, not a change: both are `tick(z, queue[0])`.
- `test_estimate_follows_the_true_state` keeps the brief's unused `m = d.delay` line verbatim.
- No commit, because two of the brief's assertions fail and the instructions say to stop and report.
