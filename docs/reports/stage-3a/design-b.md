# Design B: a heavier last link (joint friction 0.3, 0.3 kg tip)

Task 7 of stage 3a, measured 2026-12-06 with the committed controller (no Tunable changed). Background: `mass-study.md` in this folder, a hold-only study that found the hold's hunting depends on joint friction divided by link weight and proposed design B. This report covers the references planned for design B and the measured reliability of the full transitions under realism, compared with the low-friction variant (joint friction 0.02, no tip mass) that every other figure in the README's tracker section is for.

The tip mass and the friction value are design choices from a simulation study, not measured hardware.

## The design

Design B is ordinary joints, 0.3 times the default joint Coulomb friction (3e-4 N m per joint), with a 0.3 kg point mass at the far end of the last link. Everything else (lengths, links 1 and 2, the cart, the grades) is the default model. In code: `DESIGN_B = dict(joint_friction=0.3, last_tip_mass=0.3)` in `src/npend/params.py`; references in `data/references_jf0.3_tip0.3/`. Values from `nominal(3, grade, joint_friction=0.3, last_tip_mass=0.3)` (three links):

| | design B | low-friction variant |
|---|---|---|
| link masses | 0.08 / 0.075 / 0.32 kg | 0.08 / 0.075 / 0.02 kg |
| total link mass | 0.475 kg | 0.175 kg |
| link 3: joint to centre of mass, inertia about it | 0.194 m, 2.54e-4 kg m^2 | 0.100 m, 6.67e-5 kg m^2 |
| joint Coulomb friction | 3e-4 N m | 2e-5 N m |
| motor force limit `f_max`, lab / mid / hobby | 123.75 / 44.25 / 19.5 N | 108.75 / 35.25 / 13.5 N |
| friction dead zone per link | 0.0016 / 0.0020 / 0.0005 rad | 0.00010 / 0.00013 / 0.0010 rad |

The force limit is each grade's peak acceleration times the total moving mass (cart plus links), so it follows the heavier link. The dead zone is `mu_joint / (m g c)` with each link's own mass `m` and centre-of-mass distance `c`: the angle at which that link's own gravity torque equals its joint friction (the definition `mass-study.md` uses; these values reproduce its table). Design B's dead zones on links 1 and 2 are 15 times the low-friction variant's (same links, 15 times the friction); on link 3 about half of it.

## Planning result: partial

Design B's planning is not complete. What is planned, from the planning logs (`out/plan_design_b*.log`) and the libraries in `data/references_jf0.3_tip0.3/`:

| group | planned | not planned |
|---|---|---|
| one link, lab / mid / hobby | every transition (2 planned, 2 holds each) | none |
| two links, lab / mid / hobby | every transition (12 planned, 4 holds each) | none |
| three links, lab | 51 planned, 8 holds | 5 transitions never finished: 000→001, 000→010, 001→000, 001→111, 100→101 |
| three links, mid | 000→111 only (3.0 s; one solve of 17 minutes) | the other 55 transitions and the 8 holds |
| three links, hobby | nothing | every transition and hold |

Three links on `hobby`: one attempt at 000→111 (`plan_all.py --n 3 --grades hobby --only 000_111 --joint-friction 0.3 --last-tip-mass 0.3 --workers 6`, log `out/plan_design_b.hobby.log`) reached "pass 1: unverified, T 3.0 s, 1972.7 s" (the optimizer found a 3.0 s motion that the simulator's replay did not confirm) and was stopped by the controller during pass 2. No library was saved for three links on `hobby` (the batch writes a group's library only when the group finishes), so there is no reference and no measurement there; the pass-1 run file stays in `out/plan_runs_jf0.3_tip0.3/n3_hobby/000_111.pkl`, which is not committed. That `unverified` is a pass-1 status, not a final one: the later passes (a second attempt and a limit probe) never ran, so it says nothing about whether the transition can be planned.

The five missing three-link `lab` transitions have no status: their planning runs were stopped before they finished (with 12 workers WSL failed once on these long solves; single solves took up to 21 minutes, against 7 minutes on 12 workers for the whole three-link `lab` group of the default model (README, Trajectory planner)), so they are neither `not_found` nor any other result. Every three-link `lab` transition that did finish is `planned` or a hold; none came back `not_found`, `unverified` or `full_limits_only`. Three-link `lab` durations range from 2.0 to 4.0 s (2.5 s for every low-friction three-link `lab` transition).

Durations of the motions measured below, design B against the low-friction variant (`data/references_jf0.02/feasibility.md`), with the net half-turns of each link (`net`):

| transition | grade | design B: T, net | low-friction: T, net |
|---|---|---|---|
| 000→111 | lab | 2.5 s, (1, 1, 1) | 2.5 s, (1, -1, -1) |
| 111→000 | lab | 2.0 s, (1, 1, -1) | 2.5 s, (1, -1, -1) |
| 010→101 | lab | 2.5 s, (1, 1, 1) | 2.5 s, (1, 1, -1) |
| 000→111 | mid | 3.0 s, (1, 1, 1) | 2.5 s, (1, -1, -1) |

What the feasibility files say. `data/references_jf0.3_tip0.3/feasibility.md` and `feasibility.json` were written by the planning run that saved the three-link `lab` library, before the `mid` library existed; they were regenerated for this report from the libraries on disk (`write_feasibility` with the design B values; no planning), so they now include three links on `mid`. The file's stop-point sentence reads: "5 three-link lab transitions are not planned: 000_001 (not planned); 000_010 (not planned); 001_000 (not planned); 001_111 (not planned); 100_101 (not planned)." That is accurate, and it covers only `lab`. The file does not claim completeness, but it does not state incompleteness for the other grades either: the three-link `mid` section reads "planned 1" over a grid with one filled cell (000→111, 3.0 s) and 63 blank ones, with no note that the blanks were never planned (rather than failed), and there is no three-link `hobby` section at all. Read the blanks and the missing section as "not planned", not as "not found".

The rest of design B's three-link planning (`plan_all.py --n 3 --joint-friction 0.3 --last-tip-mass 0.3 --workers 6`, resumable from the run files in `out/plan_runs_jf0.3_tip0.3/`) has not been run; the three-link tables are partial.

## Measured: three links on lab

200 trials per randomized level, CPU, `scripts/tracker_ladder.py --n 3 --grade lab --joint-friction 0.3 --last-tip-mass 0.3`. At `ideal`, `nominal` and `nominal+jitter` (lab has no jitter) every trial is the same run, so those levels are one deterministic run. The low-friction figures are from earlier task reports in this folder: `full` on seed 1 from `measurements.md` (Final fix wave), `full` on seed 7 (000→111 only) from the same report, and the single-effect levels from the seed-0 ladders of `measurements.md` (Task 5) (after the tuning, the committed Tunables). The low-friction single-effect levels were therefore measured on seed 0, design B's on seed 1; at 200 trials, seed-to-seed differences of a few points are usual (the low-friction 000→111 `full` rate is 0.875, 0.845 and 0.880 on seeds 0, 1 and 7).

### Rates

| level | 000→111 B | 000→111 low-friction | 111→000 B | 111→000 low-friction | 010→101 B | 010→101 low-friction |
|---|---|---|---|---|---|---|
| ideal (1 run) | success | success | success | success | success | success |
| nominal (1 run) | success | success | success | success | success | success |
| nominal+pushes | 0.540 | 1.000 | 0.975 | 1.000 | 0.995 | 1.000 |
| nominal+spread | 0.375 | 0.895 | 1.000 | 1.000 | 1.000 | 0.725 |
| nominal+friction | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.380 |
| nominal+offsets | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| nominal+jitter (1 run) | success | success | success | success | success | success |
| full, seed 1 | **0.185** | 0.845 | **0.965** | 1.000 | **0.995** | 0.370 |
| full, seed 7 | **0.170** | 0.880 | **0.985** | not measured | **0.995** | not measured |
| full, seed 0 | not measured | 0.875 | not measured | 1.000 | not measured | 0.325 |

Single-effect levels: design B seed 1, low-friction seed 0.

How each transition fails (design B, seed 1):

- 000→111. `nominal+spread` (0.375): all 125 failures are plant failures, 70 during the reference and 55 within 2 s after it. `nominal+pushes` (0.540): 87 band failures (the links stay up but leave the 5° band in the hold window, worst 14.14°) and 5 plant failures. `full` (0.185): 134 plant failures (70 during the reference, 64 within 2 s after it) and 29 band failures. Seed 7 is similar: 139 plant failures (64, 74, 1 later) and 27 band failures. The low-friction variant fails this transition only through the spread (21 plant failures, all within 2 s after the reference, seed 0), and keeps every pushed trial inside the band.
- 111→000. `nominal+pushes` (0.975): 5 plant failures during the reference. `full`: 7 plant failures (5 during the reference, 2 after) on seed 1, 3 on seed 7. The low-friction variant has none at any level.
- 010→101. One band failure at `nominal+pushes` (worst 5.75°) and one at `full` on each of seeds 1 and 7 (worst 6.13° and 6.00°); no plant failure. The low-friction variant fails this transition through the spread (0.725) and the friction spread (0.380), nearly all during the reference.

### What the success rule does not judge (successful trials only)

Hold error is each trial's worst link-angle error in the 10 s hold window; "cart in hold" its peak distance from the track centre in that window; "cart at end" its distance from the centre and its speed when the trial ends. `full`, seed 1:

| case | rate | hold error, median / 90th pct | cart in hold, median / max | cart at end, max distance / max speed |
|---|---|---|---|---|
| 000→111 design B | 0.185 | 2.55 / 4.55 deg | 0.168 / 0.352 m | 0.290 m / 0.341 m/s |
| 000→111 low-friction | 0.845 | 2.94 / 4.18 deg | 0.102 / 0.227 m | 0.142 m / 0.310 m/s |
| 111→000 design B | 0.965 | 0.32 / 0.65 deg | 0.030 / 0.156 m | 0.027 m / 0.025 m/s |
| 111→000 low-friction | 1.000 | 0.29 / 0.44 deg | 0.013 / 0.045 m | 0.032 m / 0.002 m/s |
| 010→101 design B | 0.995 | 1.84 / 3.52 deg | 0.057 / 0.147 m | 0.131 m / 0.117 m/s |
| 010→101 low-friction | 0.370 | 2.07 / 2.85 deg | 0.073 / 0.160 m | 0.114 m / 0.054 m/s |

On the nominal plant (one run) design B holds 0.76°, 0.00° and 0.37° off the three targets; the low-friction variant 0.96°, 0.00° and 0.98° (seed-0 ladders). At `nominal+offsets` design B's cart drifts in the hold of 000→111 (median peak 0.148 m, max 0.324 m, against 0.036 m on the nominal plant) while the links stay within 1.18°; no cart statistics were recorded for the low-friction single-effect levels.

## Measured: 000→111 on mid

`full`, 200 trials, seed 1: **0.095**. 164 plant failures (66 during the reference, 98 within 2 s after it) and 17 band failures. The 19 successful trials hold with a median worst link error of 3.50° (90th percentile 4.28°), and their cart peaks at a median 0.259 m and at most 0.496 m from the centre in the hold window (of a 0.75 m half-track) and ends up to 0.381 m off centre, moving at up to 0.308 m/s. The low-friction variant reaches 0.200 on the same transition and grade (`full`, 200 trials, seed 0, `measurements.md` (Task 5)); no seed-1 figure exists for it. Only `full` was measured on `mid`; no single-effect levels.

Not measured on `hobby`: design B has no three-link `hobby` reference (above). The low-friction variant reaches 0.000 there (seed 0; the `hobby` `full` success rate for three links 000 to 111, in `docs/reports/stage-3a/measurements.md` (Task 5) and the README's "Wider look" table).

## Demonstrations

`scripts/demo_tracker.py --n 3 --grade lab --joint-friction 0.3 --last-tip-mass 0.3 --seed 0` (the trial `run_trials(..., trials=1, seed=0)` runs, at `full`), videos in `out/tracker/` (git-ignored). Printed outcomes:

```
n=3 lab 000->111 joint_friction=0.3 last_tip_mass=0.3 references=0.3 seed=0: FAILURE, plant failed at 2.345 s (reference; reference ends at 2.50 s), peak track use 1.00, cart in hold window peak 0.999 m, at end +0.999 m and +4.184 m/s
wrote out/tracker/n3_lab_000_111_jf0.3_tip0.3_seed0.mp4
n=3 lab 010->101 joint_friction=0.3 last_tip_mass=0.3 references=0.3 seed=0: success, worst hold error 0.95 deg, peak track use 0.27, cart in hold window peak 0.100 m, at end -0.091 m and -0.025 m/s
wrote out/tracker/n3_lab_010_101_jf0.3_tip0.3_seed0.mp4
```

000→111 fails on seed 0 (the cart reaches the track end 0.15 s before the reference ends), as about four in five trials do at `full`; 010→101 succeeds.

## What the comparison shows, and what it does not

Neither rig is simply better. With the same controller, design B is far worse than the low-friction variant on 000→111 (0.185 against 0.845 at `full`, seed 1) and far better on 010→101 (0.995 against 0.370); on 111→000 both are near 1 (0.965 against 1.000). Both succeed on the nominal plant for all three transitions. On `mid`, 000→111 is worse for design B too (0.095, seed 1, against 0.200, seed 0).

The single-effect lines say which effects break which transition. For design B, 000→111 is broken by the parameter spread (0.375) and the pushes (0.540, mostly as band failures), not by the friction spread or the encoder offsets (1.000 each); 111→000 loses a few trials to pushes; 010→101 is not broken by any single effect. For the low-friction variant (seed 0), 000→111 is broken by the spread alone (0.895), and 010→101 by the spread (0.725) and the friction spread (0.380).

Nothing here says why. No trajectories were stored or analysed for design B, and no mechanism is established for either variant's failures (the README's tracker section records that the cause of the low-friction failures is not known either).

One observation, not an explanation: the references for the two variants are different motions. They were planned separately for each rig, and for these transitions the links turn different ways (the net half-turns in the table above differ for every one of the three `lab` transitions), and 111→000 is 2.0 s for design B against 2.5 s. So this comparison mixes the rig and the particular planned motion; it does not separate the effect of the heavier link and higher friction from the effect of swinging the links a different way.

## Not established

- No tuning for design B. Every Tunable (weights, noise levels) is the committed one, tuned on the low-friction variant's cases. Whether a controller tuned for design B does better on 000→111 was not tested.
- One design point. One tip mass (0.3 kg) and one friction value (0.3, 3e-4 N m) were measured; neither is measured hardware. The hold-only study suggests a 0.5 kg tip for more margin against friction mismatch; that variant was not planned or measured.
- Planning is partial (above): five three-link `lab` transitions, all but one three-link `mid` transition and every three-link `hobby` transition are not planned, so there is no transition map for design B, and 000→111 is its only three-link transition measured off `lab`.
- The success rule does not judge the cart. Design B's successful 000→111 trials end up to 0.290 m off centre and moving at up to 0.341 m/s; none of that counts against success.
- `full` does not randomize the actuator and timing constants: the motor lag, the command delay, the force scale and the encoder resolution are nominal in plant and controller alike.
- Single transitions from rest, 200 trials per figure; seeds as stated. The low-friction single-effect figures are on a different seed from design B's.
- Planning and success on the nominal plant say nothing about a real rig.

## Raw lines

Design B, `out/ladder/designb_lab_000_111_s1.txt`:

```
n=3 lab 000->111 joint_friction=0.3 last_tip_mass=0.3 references=0.3 trials=200 seed=1
ideal             rate 1.000 of 1  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.75 deg  max_track_use 0.70  |  successes: hold_err median 0.75 p90 0.75 deg  cart in hold median 0.035 max 0.035 m  cart at end median 0.031 max 0.031 m, speed median 0.051 max 0.051 m/s  (deterministic, 1 run)  (6 s)
nominal           rate 1.000 of 1  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.76 deg  max_track_use 0.70  |  successes: hold_err median 0.76 p90 0.76 deg  cart in hold median 0.036 max 0.036 m  cart at end median 0.032 max 0.032 m, speed median 0.051 max 0.051 m/s  (deterministic, 1 run)  (4 s)
nominal+pushes    rate 0.540 of 200  median_settle 0.00 s  failed_track 5 (ref 1, settle 4, hold 0)  failed_band 87  worst_hold 14.14 deg  max_track_use 1.00  |  successes: hold_err median 1.81 p90 3.96 deg  cart in hold median 0.050 max 0.139 m  cart at end median 0.024 max 0.104 m, speed median 0.049 max 0.199 m/s  (55 s)
nominal+spread    rate 0.375 of 200  median_settle 0.00 s  failed_track 125 (ref 70, settle 55, hold 0)  failed_band 0  worst_hold 1.60 deg  max_track_use 1.00  |  successes: hold_err median 0.98 p90 1.30 deg  cart in hold median 0.037 max 0.248 m  cart at end median 0.024 max 0.036 m, speed median 0.047 max 0.112 m/s  (52 s)
nominal+friction  rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 3.26 deg  max_track_use 0.70  |  successes: hold_err median 1.35 p90 2.69 deg  cart in hold median 0.031 max 0.084 m  cart at end median 0.013 max 0.067 m, speed median 0.067 max 0.327 m/s  (53 s)
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 1.18 deg  max_track_use 0.70  |  successes: hold_err median 0.97 p90 1.11 deg  cart in hold median 0.148 max 0.324 m  cart at end median 0.125 max 0.307 m, speed median 0.052 max 0.097 m/s  (52 s)
nominal+jitter    rate 1.000 of 1  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.76 deg  max_track_use 0.70  |  successes: hold_err median 0.76 p90 0.76 deg  cart in hold median 0.036 max 0.036 m  cart at end median 0.032 max 0.032 m, speed median 0.051 max 0.051 m/s  (deterministic, 1 run)  (5 s)
full              rate 0.185 of 200  median_settle 0.00 s  failed_track 134 (ref 70, settle 64, hold 0)  failed_band 29  worst_hold 11.19 deg  max_track_use 1.00  |  successes: hold_err median 2.55 p90 4.55 deg  cart in hold median 0.168 max 0.352 m  cart at end median 0.123 max 0.290 m, speed median 0.055 max 0.341 m/s  (58 s)
```

Design B, `out/ladder/designb_lab_111_000_s1.txt`:

```
n=3 lab 111->000 joint_friction=0.3 last_tip_mass=0.3 references=0.3 trials=200 seed=1
ideal             rate 1.000 of 1  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.01 deg  max_track_use 0.57  |  successes: hold_err median 0.01 p90 0.01 deg  cart in hold median 0.000 max 0.000 m  cart at end median 0.000 max 0.000 m, speed median 0.000 max 0.000 m/s  (deterministic, 1 run)  (6 s)
nominal           rate 1.000 of 1  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.57  |  successes: hold_err median 0.00 p90 0.00 deg  cart in hold median 0.000 max 0.000 m  cart at end median 0.000 max 0.000 m, speed median 0.000 max 0.000 m/s  (deterministic, 1 run)  (4 s)
nominal+pushes    rate 0.975 of 200  median_settle 0.00 s  failed_track 5 (ref 5, settle 0, hold 0)  failed_band 0  worst_hold 0.84 deg  max_track_use 1.00  |  successes: hold_err median 0.26 p90 0.64 deg  cart in hold median 0.001 max 0.031 m  cart at end median 0.001 max 0.008 m, speed median 0.000 max 0.023 m/s  (54 s)
nominal+spread    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.71 deg  max_track_use 0.61  |  successes: hold_err median 0.09 p90 0.30 deg  cart in hold median 0.026 max 0.153 m  cart at end median 0.008 max 0.009 m, speed median 0.000 max 0.001 m/s  (51 s)
nominal+friction  rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.24 deg  max_track_use 0.59  |  successes: hold_err median 0.06 p90 0.15 deg  cart in hold median 0.007 max 0.021 m  cart at end median 0.004 max 0.014 m, speed median 0.000 max 0.001 m/s  (50 s)
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.10 deg  max_track_use 0.63  |  successes: hold_err median 0.04 p90 0.07 deg  cart in hold median 0.015 max 0.027 m  cart at end median 0.008 max 0.017 m, speed median 0.000 max 0.001 m/s  (49 s)
nominal+jitter    rate 1.000 of 1  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.57  |  successes: hold_err median 0.00 p90 0.00 deg  cart in hold median 0.000 max 0.000 m  cart at end median 0.000 max 0.000 m, speed median 0.000 max 0.000 m/s  (deterministic, 1 run)  (4 s)
full              rate 0.965 of 200  median_settle 0.00 s  failed_track 7 (ref 5, settle 2, hold 0)  failed_band 0  worst_hold 0.87 deg  max_track_use 1.00  |  successes: hold_err median 0.32 p90 0.65 deg  cart in hold median 0.030 max 0.156 m  cart at end median 0.009 max 0.027 m, speed median 0.000 max 0.025 m/s  (54 s)
```

Design B, `out/ladder/designb_lab_010_101_s1.txt`:

```
n=3 lab 010->101 joint_friction=0.3 last_tip_mass=0.3 references=0.3 trials=200 seed=1
ideal             rate 1.000 of 1  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.36 deg  max_track_use 0.29  |  successes: hold_err median 0.36 p90 0.36 deg  cart in hold median 0.003 max 0.003 m  cart at end median 0.001 max 0.001 m, speed median 0.016 max 0.016 m/s  (deterministic, 1 run)  (7 s)
nominal           rate 1.000 of 1  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.37 deg  max_track_use 0.29  |  successes: hold_err median 0.37 p90 0.37 deg  cart in hold median 0.003 max 0.003 m  cart at end median 0.001 max 0.001 m, speed median 0.015 max 0.015 m/s  (deterministic, 1 run)  (4 s)
nominal+pushes    rate 0.995 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 1  worst_hold 5.75 deg  max_track_use 0.29  |  successes: hold_err median 1.75 p90 3.46 deg  cart in hold median 0.025 max 0.080 m  cart at end median 0.002 max 0.043 m, speed median 0.009 max 0.112 m/s  (55 s)
nominal+spread    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.44 deg  max_track_use 0.29  |  successes: hold_err median 0.39 p90 0.42 deg  cart in hold median 0.019 max 0.053 m  cart at end median 0.001 max 0.002 m, speed median 0.010 max 0.022 m/s  (52 s)
nominal+friction  rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.90 deg  max_track_use 0.29  |  successes: hold_err median 0.51 p90 0.75 deg  cart in hold median 0.004 max 0.009 m  cart at end median 0.002 max 0.004 m, speed median 0.013 max 0.041 m/s  (52 s)
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.40 deg  max_track_use 0.30  |  successes: hold_err median 0.39 p90 0.40 deg  cart in hold median 0.040 max 0.130 m  cart at end median 0.039 max 0.129 m, speed median 0.009 max 0.020 m/s  (51 s)
nominal+jitter    rate 1.000 of 1  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.37 deg  max_track_use 0.29  |  successes: hold_err median 0.37 p90 0.37 deg  cart in hold median 0.003 max 0.003 m  cart at end median 0.001 max 0.001 m, speed median 0.015 max 0.015 m/s  (deterministic, 1 run)  (4 s)
full              rate 0.995 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 1  worst_hold 6.13 deg  max_track_use 0.30  |  successes: hold_err median 1.84 p90 3.52 deg  cart in hold median 0.057 max 0.147 m  cart at end median 0.038 max 0.131 m, speed median 0.015 max 0.117 m/s  (55 s)
```

Design B, `out/ladder/designb_lab_s7_full.txt`:

```
n=3 lab 000->111 joint_friction=0.3 last_tip_mass=0.3 references=0.3 trials=200 seed=7
full              rate 0.170 of 200  median_settle 0.00 s  failed_track 139 (ref 64, settle 74, hold 1)  failed_band 27  worst_hold 16.71 deg  max_track_use 1.00  |  successes: hold_err median 2.18 p90 4.22 deg  cart in hold median 0.163 max 0.374 m  cart at end median 0.124 max 0.233 m, speed median 0.066 max 0.351 m/s  (58 s)
n=3 lab 111->000 joint_friction=0.3 last_tip_mass=0.3 references=0.3 trials=200 seed=7
full              rate 0.985 of 200  median_settle 0.00 s  failed_track 3 (ref 3, settle 0, hold 0)  failed_band 0  worst_hold 0.98 deg  max_track_use 1.00  |  successes: hold_err median 0.30 p90 0.67 deg  cart in hold median 0.027 max 0.139 m  cart at end median 0.008 max 0.027 m, speed median 0.000 max 0.007 m/s  (53 s)
n=3 lab 010->101 joint_friction=0.3 last_tip_mass=0.3 references=0.3 trials=200 seed=7
full              rate 0.995 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 1  worst_hold 6.00 deg  max_track_use 0.30  |  successes: hold_err median 1.71 p90 3.56 deg  cart in hold median 0.060 max 0.162 m  cart at end median 0.039 max 0.131 m, speed median 0.014 max 0.081 m/s  (56 s)
```

Design B, `out/ladder/designb_mid_000_111_s1_full.txt`:

```
n=3 mid 000->111 joint_friction=0.3 last_tip_mass=0.3 references=0.3 trials=200 seed=1
full              rate 0.095 of 200  median_settle 0.00 s  failed_track 164 (ref 66, settle 98, hold 0)  failed_band 17  worst_hold 10.39 deg  max_track_use 1.00  |  successes: hold_err median 3.50 p90 4.28 deg  cart in hold median 0.259 max 0.496 m  cart at end median 0.125 max 0.381 m, speed median 0.116 max 0.308 m/s  (80 s)
```

Low-friction variant, three links `mid` 000→111, seed 0 (`measurements.md`, Task 5, older format):

```
n=3 mid 000->111 joint_friction=0.02 references=0.02 trials=200 seed=0
full              rate 0.200 of 200  median_settle 0.00 s  failed_track 155 (ref 84, settle 71, hold 0)  failed_band 5  worst_hold 7.87 deg  max_track_use 1.00
```

Low-friction variant, `full`, seed 1 (`measurements.md`, Final fix wave):

```
n=3 lab 000->111 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 0.845 of 200  median_settle 0.00 s  failed_track 25 (ref 0, settle 25, hold 0)  failed_band 6  worst_hold 6.36 deg  max_track_use 1.00  |  successes: hold_err median 2.94 p90 4.18 deg  cart in hold median 0.102 max 0.227 m  cart at end median 0.059 max 0.142 m, speed median 0.054 max 0.310 m/s  (63 s)
n=3 lab 111->000 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.82 deg  max_track_use 0.84  |  successes: hold_err median 0.29 p90 0.44 deg  cart in hold median 0.013 max 0.045 m  cart at end median 0.008 max 0.032 m, speed median 0.000 max 0.002 m/s  (59 s)
n=3 lab 010->101 joint_friction=0.02 references=0.02 trials=200 seed=1
full              rate 0.370 of 200  median_settle 0.01 s  failed_track 126 (ref 125, settle 1, hold 0)  failed_band 0  worst_hold 4.73 deg  max_track_use 1.00  |  successes: hold_err median 2.07 p90 2.85 deg  cart in hold median 0.073 max 0.160 m  cart at end median 0.038 max 0.114 m, speed median 0.015 max 0.054 m/s  (55 s)
```

Low-friction variant, 000→111, `full`, seed 7 (`measurements.md`, Final fix wave, its own summary format):

```
headline [Q_CART 0.2, Q_CART_RATE 2, R_FORCE 0.05] n=3 lab 000->111 jf=0.02 full 200 seed 7: n 200 rate 0.88 median_settle_s 0 failed_track 23 failed_band 1 worst_hold_deg 7.305 max_track_use 0.9998 fail_ref 1 fail_settle 22 fail_hold 0 hold_err_median_deg 2.949 hold_err_p90_deg 4.048 hold_cart_median_m 0.1025 hold_cart_max_m 0.2073 end_cart_median_m 0.05235 end_cart_max_m 0.1372 end_speed_median_mps 0.05408 end_speed_max_mps 0.2284
```

Low-friction variant, seed-0 ladders after the tuning (`measurements.md`, Task 5; an older format without the cart statistics, which printed the deterministic levels as 200 identical runs):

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
n=3 lab 111->000 joint_friction=0.02 references=0.02 trials=200 seed=0
ideal             rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.70
nominal           rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.70
nominal+pushes    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.63 deg  max_track_use 0.74
nominal+spread    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.17 deg  max_track_use 0.75
nominal+friction  rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.33 deg  max_track_use 0.78
nominal+offsets   rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.09 deg  max_track_use 0.73
nominal+jitter    rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.00 deg  max_track_use 0.70
full              rate 1.000 of 200  median_settle 0.00 s  failed_track 0 (ref 0, settle 0, hold 0)  failed_band 0  worst_hold 0.62 deg  max_track_use 0.83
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
