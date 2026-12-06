# Task 5 report: two and three links, tuning, and the demonstration

**Status: DONE_WITH_CONCERNS.** Two of the five asserted cases stay below 0.95 at `full` after the bounded tuning: three links on `lab`, 000 to 111 (0.875 on seed 0, 0.845 on the confirmation seed 1) and 010 to 101 (0.325 / 0.37). Their slow tests keep the assertion and are marked `xfail(strict=False)` with the measured rates. The cause, measured below, is not something the Tunables can reach: the time-varying LQR gains along those references spike where a link whips over the top, and there a few hundredths of a radian of tracking error (from the 2 % parameter spread or the friction draw) saturates the motor and the links leave the reference.

## What I implemented

- `src/npend/control/evaluate.py`
  - Five single-effect realism levels `nominal+pushes`, `+spread`, `+friction`, `+offsets`, `+jitter` (`EFFECTS`, `REALISM`). `_conditions` gives pushes (grade's `push_rate`, `push_scale`) and jitter (grade's `jitter_steps`) back to the `nominal` hardware; the new pure `trial_params(realism, key, p, hw, frac)` takes, for spread / friction / offsets, only the named fields of the same `sample` draw that `full` uses (same key), and the whole draw for `full`. The design is unchanged (built on the level's nominal parameters).
  - The reducer records the tick the plant failed in; `TrialStats` gains `fail_s` (s from trial start to the end of that tick, `inf` if never) and `ref_s` (reference duration, one entry per trial). `summarize` adds `fail_ref` (fail_s <= ref_s), `fail_settle` (within SETTLE_S after) and `fail_hold` (later). Existing fields unchanged.
  - `trial_setup(...)` (cfg, p, hw, ref, design; shared by `run_trials` and the demo) and `run_trials(..., ref_joint_friction=None)` so a plant variant without its own library can use another variant's references; `nearest_planned(jf)` picks the nearest planned variant (`PLANNED_JOINT_FRICTION = (1.0, LOW_JOINT_FRICTION)`).
- `src/npend/control/lqg.py`: Tunables changed (see Tuning).
- `scripts/tracker_ladder.py`: one `summarize` line per level (ideal, nominal, the five single-effect levels, full), with the failure split; `--joint-friction` (default 0.02) with references from `nearest_planned`, named in the header line; sets `JAX_PLATFORMS=cpu` only if unset.
- `scripts/demo_tracker.py`: runs trial 0 of `run_trials(..., trials=1, seed=seed)` (same key, same draw) with a stored trajectory, prints success or the failure time and phase, worst hold, peak track use, and renders with the reference extended by the hold as the ghost to `out/tracker/n3_lab_000_111_seed0.mp4` (`_jf<value>` added for a non-default joint friction). Checked against `run_trials(trials=1, seed=0)`: lab 000 to 111 success with hold 3.80 deg in both; mid 000 to 111 plant failure at 2.295 s in both.
- `tests/test_control_evaluate.py`: module on the CPU (`on_cpu`); the brief's slow test verbatim (two cases wrapped in `pytest.param(..., marks=xfail(strict=False, reason=...))`); new fast tests: `test_single_effect_level_changes_only_its_effect[5 effects]` (n=3 `mid`, so jitter is non-zero: every PhysParams and HardwareParams field equals nominal except exactly the effect's fields, which equal the grade's hardware or the `full` draw), `test_unknown_realism_level_raises`, `test_failure_time_is_recorded`, `test_summary_splits_failures_by_phase`, `test_nearest_planned_variant`. No test needed a `slow` mark: on the CPU the slowest is `test_one_link_is_reliable_on_mid` at 61 s (kept in the default run as instructed); every other test is under 12 s. The module went from about 10 min to 2 min, the fast suite from about 30 min to 9 min.
- `tests/test_control_lqg.py::test_cost_and_noise_values` updated to the new numbers (`Q` diag `[25, 400, 0.25, 1, 1e-8]`, `R = 4`).
- `README.md`: "Classical tracker" section, and stage 3a mentioned in the introduction.

## TDD evidence

RED: with the new tests in place and `evaluate.py` restored to HEAD (`git show HEAD:... > file`, my version kept aside and put back afterwards):

    ./dev pytest -q -W error tests/test_control_evaluate.py
    E   ImportError: cannot import name 'EFFECTS' from 'npend.control.evaluate'
    1 error in 0.90s

Expected: the levels, `trial_params` and the failure-time fields did not exist.

GREEN (before tuning; everything in the module except the new slow test):

    ./dev pytest -q -W error tests/test_control_evaluate.py -m 'slow or not slow' --deselect tests/test_control_evaluate.py::test_multi_link_transitions_are_reliable --durations=0
    15 passed, 5 deselected in 122.15s

## Test results (final code)

    ./dev pytest -q -W error
    320 passed, 11 deselected in 549.46s (0:09:09)

    ./dev pytest -q -W error -m slow -rxX tests/test_control_evaluate.py tests/test_control_tracker.py tests/test_control_lqg.py tests/test_control_model.py
    XFAIL ...test_multi_link_transitions_are_reliable[3-lab-start2-target2] - rate 0.875 (seed 0), 0.845 (seed 1) at full (Task 5): links leave the reference at the gain spikes under parameter spread and friction
    XFAIL ...test_multi_link_transitions_are_reliable[3-lab-start4-target4] - rate 0.325 (seed 0), 0.37 (seed 1) at full (Task 5): links leave the reference at the gain spikes under parameter spread and friction
    5 passed, 84 deselected, 2 xfailed in 290.77s

The 5 passed are the three other multi-link cases and the two slow tracker tests (three links hold at low joint friction; three links fall at default joint friction). The slow planner tests were not run; nothing they cover changed.

## Step 2: the ladder before tuning (seed 0, 200 trials, joint friction 0.02)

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

### When and why the failures happen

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

### Hypothesis (stated before changing anything)

The 2 % parameter spread and the friction draw (cart and joint friction times 0.5 to 2) leave a few hundredths of a radian of tracking error. Along these three-link references the time-varying LQR passes through short phases where it asks for 3 to 4 f_max per 0.01 rad (where a link whips over the top and the cart has little leverage on some direction of the state). There the error saturates the motor, the linearization stops holding, and a link goes round a different way. The track margin (the reference uses 0.70 of the track) is not the limit. Tunables that make the feedback gentler and leave the cart freer should help somewhat, but scaling Q and R moves the whole gain profile, spikes included (measured: the peak-to-hold ratio stays about 2.5 for R_FORCE from 0.03 to 3.0), so I did not expect them to reach 0.95.

## Step 3: tuning (one bounded pass)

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

## Step 4: final rates at `full`, confirmation seed 1 (tuned on seed 0)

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

## Step 5: wider look (after tuning, seed 0, 200 trials, three links 000 to 111)

| grade | joint friction (references from) | ideal | nominal | full | notes |
|---|---|---|---|---|---|
| lab | 0.02 (0.02) | 1.000 | 1.000 | 0.875 | |
| mid | 0.02 (0.02) | 1.000 | 1.000 | 0.200 | nominal+spread 0.235, nominal+pushes 0.980 |
| hobby | 0.02 (0.02) | 1.000 | 1.000 | 0.000 | nominal+spread 0.000, nominal+friction 0.375, nominal+pushes 0.855 |
| lab | 0.05 (0.02, nearest planned) | 1.000 | 1.000 | 0.455 | 85 band failures at full; nominal+friction 0.750, nominal+pushes 0.855 |
| lab | 0.1 (0.02, nearest planned) | 0.000 | 0.000 | 0.135 | every nominal trial holds 6.0 deg off (band failure, no plant failure) |
| lab | 1.0 (default library) | 0.000 | 0.000 | 0.000 | all plant failures; at nominal all 200 in the settle window |

All lines are in the appendix.

## Step 6: demonstrations (`full`, seed 0, joint friction 0.02)

| command | outcome | file |
|---|---|---|
| `--n 3 --grade lab --start 000 --target 111` | success, worst hold 3.80 deg, peak track use 0.70 | out/tracker/n3_lab_000_111_seed0.mp4 |
| `--n 3 --grade lab --start 111 --target 000` | success, worst hold 0.20 deg, peak track use 0.74 | out/tracker/n3_lab_111_000_seed0.mp4 |
| `--n 3 --grade mid --start 000 --target 111` | failure: plant failed at 2.295 s, during the reference (ends 2.50 s) | out/tracker/n3_mid_000_111_seed0.mp4 |
| `--n 3 --grade hobby --start 000 --target 111` | failure: plant failed at 1.366 s, during the reference (ends 3.00 s) | out/tracker/n3_hobby_000_111_seed0.mp4 |

`out/` is git-ignored; the videos are not committed.

## Files changed

- src/npend/control/evaluate.py
- src/npend/control/lqg.py
- scripts/tracker_ladder.py (new)
- scripts/demo_tracker.py (new)
- tests/test_control_evaluate.py
- tests/test_control_lqg.py (test_cost_and_noise_values numbers only)
- README.md

## Self-review and concerns

1. Two of the five asserted cases are below 0.95 (xfail, strict=False). The limit is the gain spikes along these references, not a Tunable; candidates that soften feedback raise the rates (0.60 to 0.875, 0.19 to 0.33) but none removes the spikes. Ways past it are outside this task: references planned for robustness (lower sensitivity, or force margin through the whip-over), a saturation-aware controller (MPC), or re-planning from the current state.
2. The tuning made the hold softer. The one-link `mid` 0 to 1 case keeps 0.975 to 0.985 but now has band failures (worst hold 5.2 to 5.7 deg, was about 4 deg); `nominal+pushes` on three links `lab` is at 4.87 deg against the 5 deg band. One set of Tunables serves both the reference and the hold, which is the trade-off.
3. `ref_s` is a per-trial array of identical values so `TrialStats` stays "one entry per trial"; `fail_s` is the end of the failing tick.
4. `trial_setup`, `nearest_planned` and `run_trials(ref_joint_friction=...)` are additions beyond the brief's interface list; they exist so the demo uses exactly `run_trials`' setup and so the joint friction 0.05 and 0.1 ladders can run at all (no library is planned for them).
5. `median_settle` is 0.00 s in every case with successes: successful trials are already inside the band when the reference ends.
6. The candidate runs used a scratch script that sets the Tunables as module attributes before `design`; the chosen values were then written into `lqg.py` and every reported "after tuning" figure was measured from the committed code.

## Appendix: every ladder line (200 trials each; timings removed)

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


## Fix round 1

Review findings F1 to F6 (claims beyond what was measured). Only README text, test comments and xfail reason strings, the two scripts' options and printed line, and this report changed. No Tunable, threshold, trial condition, reference or assertion changed.

### F1: spike numbers recomputed (README "Limits", `tests/test_control_evaluate.py` comment and xfail reasons)

Throwaway script `.superpowers/sdd/2026-12-05-classical-tracker/spike_check.py` (git-ignored): `trial_setup(3, "lab", start, target, 0.02, "full", 0.02)`, then `max_k |K_fb[k, 1+i]| * 0.01 / f_max` over all rows, link i = 1..3. The original Tunables were set by assigning `lqg.Q_CART, lqg.Q_CART_RATE, lqg.R_FORCE = 0.05, 0.5, 0.3` in the script (lqg.py untouched). Command: `./dev python .superpowers/sdd/2026-12-05-classical-tracker/spike_check.py`.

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

### F2: joint friction 1.0 per level (README, after the wider-look table)

Replaced "fails within 2 s of the hand-over in every trial" with the per-level split from the `n3_lab_000_111_jf1_post` lines: ideal, nominal, jitter 200 in the settle window; pushes 181 / 19 later; offsets 176 / 24 later; spread 64 during the reference / 135 / 1 later; friction 121 / 79; full 129 during the reference / 71 in the window.

### F3: seed-1 `full` lines (README headline table)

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

### F4: attribution per case (README, test comment, xfail reasons)

After-tuning single-effect lines (appendix, seed 0): 000 to 111 `nominal+spread` 0.895, `nominal+friction` 1.000 (only spread breaks it); 010 to 101 `nominal+spread` 0.725, `nominal+friction` 0.380 (both). No new run was needed. The xfail reasons now read, e.g. "only nominal+spread (0.895) still breaks it, nominal+friction is 1.000" and "nominal+spread (0.725) and nominal+friction (0.380) both break it".

### F5: two-link cycle (README Limits)

The README now separates: (measured) three links at default joint friction fail in all 200 `nominal` trials (jf1 ladder line above), and two links hold a 0.11 to 0.14 rad (6 to 8 degree) cycle at default joint friction (Task 3 report, Step D, `task-3-report.md` lines 176 and 255, a hold measurement outside `run_trials`); (pinned) `test_three_links_fall_at_default_joint_friction` pins failure or more than 20 degrees off, and `test_default_joint_friction_defeats_two_links` pins only `rate < 0.5` at `nominal` (32 trials).

### F6: `scripts/demo_tracker.py`

Printed line now includes `references=<nearest_planned(jf)>`. Smoke run: `n=3 lab 000->111 joint_friction=0.02 references=0.02 seed=0: success, worst hold error 3.80 deg, peak track use 0.70`.

### Tests

`./dev pytest tests/test_control_evaluate.py -q -W error`: 16 passed, 5 deselected in 119.26s.

`./dev pytest -q -W error`: 320 passed, 11 deselected in 540.46s (0:09:00).
