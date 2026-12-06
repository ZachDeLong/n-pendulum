# Final fix wave report (stage 3a, `stage-3-tracker`, FIX_BASE b7aca85)

Status: DONE_WITH_CONCERNS (commit de4ed24; concerns at the end). Every finding I1 to I7 and M1 to M8 was addressed. No Tunable, `SETTLE_S`, `HOLD_S`, `BAND`, success rule, trial condition, `sample`, reference library, `LOW_JOINT_FRICTION` value or default joint friction changed. Scratch scripts and their raw output are in this (git-ignored) folder: `fix_width.py`, `fix_checks.py`, `fix_walk.py`, `fix_oldshove.py`, `fix_enddiff.py`, `fix_floor_red.py`, `fix_stream_a.sh`, `fix_stream_b.sh`, and `fix_*.txt`. The raw lines are reproduced in the appendix.

All measurements ran on the CPU (`JAX_PLATFORMS=cpu`) under WSL via `./dev`, from the working tree of this wave. Each reviewer measurement quoted in the findings file was re-run; every one reproduced the reviewer's figure (to the printed digits), so there is no case where mine and the reviewer's differ.

## Per finding

### I1. The low-friction value as an unverified estimate, with its sensitivity
- `README.md`, "Classical tracker": new paragraph "The hardware these figures are for": units (2e-5 N m per joint against the default 1e-3 N m, `MU_JOINT`), origin (Claude's estimate from the standard bearing-friction formula for small open ball bearings with a contactless encoder), "unverified", "neither value is measured", that seals, slip rings or encoder cabling on joints 2 and 3 would raise it, that 0.02 is the most favourable nonzero value tested; and a three-point (plus default) sensitivity table right before the headline table: 0.875 / 0.455 / 0.135 / 0.000 at 0.02 / 0.05 / 0.1 / 1.0 (Task 5 report appendix, `n3_lab_000_111_post`, `_jf0.05_post`, `_jf0.1_post`, `_jf1_post`, the `full` lines; seed 0, 200 trials).
- `src/npend/params.py`: the comment at `LOW_JOINT_FRICTION` now says the same (value, units, unverified estimate and its origin, what would raise it, the three-point sensitivity). Only the comment changed.

### I2. The friction claim scoped to this LQG tracker; width and damping checks
- `README.md` Limits, first two bullets: "fails with this LQG tracker"; the width check (re-run, numbers below), the damping check (re-run, with a bisection of the crossing), the slope argument labelled "a likely mechanism", the dead-zone ratio (0.96 deg against link 3's 0.058 deg, about 16 times) stated as a property of this controller, and an explicit "Not established" list (no classical controller holds at default friction; true stiction; real joint friction). The "mildly optimistic" statement (0.96 against 1.22 deg) is included. Nothing now says the finding is independent of the controller.
- Width check method (`fix_width.py`, one fresh process per width): `npend.dynamics.xdot.__defaults__` rebound to `(eps, COULOMB_EPS_CART)` before anything is traced, `COULOMB_EPS_JOINT` set too. Assigning the module constant alone would not work: `xdot`'s defaults are bound at definition. The patch reaches plant and controller model alike (`tick` calls `rk4`, which calls `xdot` with defaults); evidence: the printed `PHYS_DT * stiffness` of three links at default friction changes with the width (0.162 at 1e-2, 0.062 at 1e-1) and the integrator check refuses it at 1e-3. `checks.validate` is let through only for the default-friction `nominal(n, grade)` call that `design`/`make_policy` make for `cfg` (M8) during low-friction runs; every other call, including the variant's own `nominal(n, grade, joint_friction=jf)`, is validated for real; default-friction runs are validated throughout. No committed code path changed.
- Results (mine = reviewer's): `full` seed 7, 200 trials: 0.860 / 0.880 / 0.880 at 1e-3 / 1e-2 / 1e-1, failed_track 23 at all three, failed_band 5 / 1 / 1. Nominal hold, three links lab: jf 0.02 1.22 / 0.96 / 0.25 deg; jf 0.1 6.14 / 6.02 / 1.78 deg. Default friction: two links mid 11.94 / 11.98 / 12.05 deg; three links lab ValueError (stiffness 3.307 > 2.5) / fails at 4.24 s (ref 2.50) / fails at 3.63 s.
- Damping check (`fix_checks.py bcrit`, reviewer's method plus bisection): radius crosses 1 at 1.183e-3 (3 lab), 1.174e-3 (3 mid), 1.427e-3 (2 mid), 1.590e-2 (1 mid) N m s/rad. Reviewer: "between 1.0e-3 and 1.6e-3" for two and three links, "near 1.6e-2" for one link: same.

### I3. Deterministic levels reported as one run
- `src/npend/control/evaluate.py`: new `deterministic(grade, realism)` (True for `ideal`, `nominal`, and `nominal+jitter` on a grade with zero jitter; derived from `_conditions`).
- `scripts/tracker_ladder.py`: runs a deterministic level with `trials=1` and marks the line "(deterministic, 1 run)"; docstring says so. Smoke run in the appendix (one link lab: ideal, nominal, nominal+jitter marked).
- `README.md`: ideal/nominal columns of the wider-look table are "success (1 run)" / "failure (1 run)"; the jf 1.0 paragraph says "one deterministic run each on `lab`" for ideal, nominal and nominal+jitter; the settle paragraph and the default-friction bullet say one run; jf 0.1 says "the nominal run holds 6.0 degrees".
- Tests: `trials=1` in `test_failure_time_is_recorded`, `test_band_is_measured_against_the_reference_end`, `test_realism_levels_order`, `test_default_joint_friction_defeats_two_links` (and the rewritten `test_frozen_failure_is_not_a_success`). New `test_deterministic_levels` (7 cases) checks the helper and, for one link, that 4 trials of a deterministic level give one unique `hold_err` and of a random level more than one.
- Determinism re-measured (`fix_checks.py determ`): 8 trials give 1 unique hold_err and 1 unique track_use at 1-link mid `nominal` and `ideal` and 3-link lab `nominal+jitter`; 8 and 8 at 1-link mid `nominal+jitter` and `nominal+pushes`. (Reviewer: 8 nominal trials give 1 unique: same.)
- Note: a deterministic level gives the same value for every trial of one call, but not necessarily to the last bit across calls of different batch size; e.g. jf 0.1 nominal hold is 6.01 deg in the Task 5 200-trial ladder and 6.02 deg in my 1-trial run. See "Rounding growth" below.

### I4. Cart and hunt statistics (success rule unchanged)
- `TrialStats` gains `hold_cart` (m, peak |cart position| in the hold window, `t >= K + S` as for `hold_err`), `end_cart` (m) and `end_cart_speed` (m/s) from the final plant state. Existing fields and `success = ~failed & (hold <= BAND)` unchanged.
- `summarize` adds, over successful trials (nan if none): `hold_err_median_deg`, `hold_err_p90_deg`, `hold_cart_median_m`, `hold_cart_max_m`, `end_cart_median_m`, `end_cart_max_m` (of |position|), `end_speed_median_mps`, `end_speed_max_mps` (of |speed|). Existing keys unchanged.
- Ladder prints them; demo prints the hold-window cart peak and end position and speed.
- README: new columns in the headline table; paragraph "What held means here" next to it with the cart wander, the link hunt, the original-vs-committed comparison, and the sentence that the success rule does not include the cart, which the spec requires before chained runs (owner's decision).
- Validation of the implementation: my new statistics on the reviewer's case (3 lab 000->111, 64 trials, seed 7) equal the reviewer's script's output to every printed digit (hold cart median 0.1041 / max 0.2037; end 0.0527 / 0.1089 m, 0.0520 / 0.2179 m/s; hold err median 2.879, p90 3.92 deg; original weights 0.0363 / 0.0626 m).
- `src/npend/control/lqg.py` comment cites the cart cost of the tuning (see M3).

### I5. Strict xfail and regression floors
- `tests/test_control_evaluate.py`: the two cases are marked `xfail(raises=AssertionError, strict=True)` (helper `_below_target`). The 200-trial seed-0 summaries are cached (`_low_friction_summary`, `functools.cache`) so the floor tests reuse the same runs. New slow `test_three_link_rates_below_target_do_not_regress`: >= 0.80 for 000->111, >= 0.30 for 010->101 (measured 0.875 and 0.325 on seed 0, the same in this wave's slow run and `headline` run).
- RED: `fix_floor_red.py` calls the committed floor test with the original Tunables set as `lqg` module attributes (lqg.py untouched): both fail with AssertionError, rates 0.600 and 0.190. GREEN: the slow run below.

### I6. A frozen-failure test that can fail
- `test_frozen_failure_is_not_a_success` rewritten: one link mid 1->0, `nominal`, 1 trial; hold row `u_ff = 0.8 N`, `K_fb = 0`. The cart walks off the track at about 0.3 m/s (0.8 N against 0.5 N of cart Coulomb friction, 1 N s/m viscous) while the link hangs. The test asserts the plant failed, inside the hold window (`fail_s > ref_s + SETTLE_S`), with `hold_err <= BAND`, and not success.
- Choice of 0.8 N (`fix_walk.py`): 0.6 N fails at 10.03 s, 0.7 at 6.27, 0.8 at 5.00, 1.0 at 3.94 (hold window opens at 3.5 s); hold errors 0.14 to 1.94 deg. 0.8 N fails 1.5 s into the window with 0.51 deg.
- Gate removed (`success=(hold <= BAND)`): the test FAILS (`assert not st.success.any()`, success True with failed True, hold_err 0.0088 rad). Gate restored: passes. Also with the gate removed, the old 1e9 N scenario still scores `success False` (hold_err 88.56 deg), confirming the reviewer's 88.6 deg: the old test could not catch the gate's removal. Raw lines below.

### I7. `full` does not randomize actuator or timing constants
- README Limits, new bullet: what `full` draws, and that motor lag, delay, force scale and encoder resolution are nominal in plant and controller alike; the feedforward inverts the nominal lag and the predictor relies on the exact delay, so the figures say nothing about a mismatch. `sample` unchanged.

### M1. Two-link default friction re-measured
- `fix_checks.py hold2`: nominal (1 deterministic run), two links mid 00->11, default friction: hold error 11.98 deg with the committed Tunables, 7.01 deg with the original ones, plant not failed. README states both, labelled, plus Task 3's 0.11 to 0.14 rad (original Tunables, hold-only run). The test comment of `test_default_joint_friction_defeats_two_links` cites both.

### M2. What the tuning cost one link at default friction
- README bullet: 1.000 (worst 4.04 deg) to 0.975 (5 band failures, worst 5.68 deg), Task 5 report line 119, re-measured in this wave (`fix_checks.py one`: identical) and the cart wander it added (hold-window peak median 0.220 m, max 0.372 m against 0.034 / 0.064 m with the original Tunables, mid half-track 0.75 m).

### M3. `lqg.py` comment
- Replaced the gain-spike explanation with what was measured: the tuning's before/after rates, the 0.79 / 0.95 (committed) and 3.66 / 4.15 (original) demand per 0.01 rad, "why the change helps is not established", and the cart cost (64 trials seed 7). Values untouched.

### M4. `make_policy` checks the delay
- `src/npend/control/tracker.py`: `ValueError` when `d.delay != delay_ticks(cfg, hw)`. Test `test_policy_refuses_a_design_for_another_delay` (hw with zero delay; design with `delay=1`). RED: "DID NOT RAISE ValueError"; GREEN below.

### M5. `test_design_tables` pins the feedforward and the hold row
- Added: for every tick `k < K` with `|u_ff[k]| < f_max`, `tick(z_ref[k], u_ff[k])[-1]` equals `z_ref[k+1, -1]` to 1e-12 (and such ticks are more than 90% of K); `K_fb[K]` and `L[K]` equal `steady(...)` at `z_ref[K]` to rtol 1e-12. Passed on first run (it pins existing behaviour).

### M6. The alternating-directions trace
- README: the stored-trajectory analysis (32 `nominal+spread` trials) and the alternating-force-limit time series (one failing `nominal+friction` trial) are now separate sentences, the latter stated as one trial.

### M7. `delay_ticks` refuses a part tick
- `src/npend/control/model.py`: `ValueError` when `delay_steps % substeps != 0`; returns `delay_steps // substeps`. Test `test_delay_ticks_refuses_a_part_tick` (12 steps -> 3; 3, 5, 6 steps raise on mid, 4 steps per tick). RED: "DID NOT RAISE ValueError"; GREEN below. `test_delay_ticks` ([2, 2, 1]) still passes.

### M8. `nominal(n, grade)` in `design` and `make_policy`
- One-line comments in both: the call is for `cfg` and defaults only and does not validate a `p` or `hw` passed in. Building `cfg` without it would need a helper in `params.py`, outside this wave's allowed edit there, so the comment was chosen.

## Rounding growth (found while testing I4)
A first version of `test_trials_record_the_cart_in_the_hold_and_at_the_end` compared `run_trials` with a stored `rollout` of the same trial (one link mid, full, seed 4). The hold-window peak matched, but the end position differed by 2.3 mm. `fix_enddiff.py` shows the two rollouts agree exactly for the first 10 samples (every 500 ticks), then differ by 4e-17, growing to 1e-12 by sample 21 and 2.3e-3 m at the end: rounding differences between `rollout` and `rollout_reduce` (different XLA programs) grow in the hunting hold. `rollout_reduce` unbatched and batched both reproduce `run_trials` exactly. The test now records the cart after every tick through `rollout_reduce` itself. Consequence: `demo_tracker.py`'s stored rollout can differ slightly from `run_trials` for the same seed; its docstring now says so.

## Existing assertions changed, and why
- `test_failure_time_is_recorded`: `(fail_ref, fail_settle, fail_hold) == (0, 16, 0)` became `(0, 1, 0)`, because I3 makes the deterministic `nominal` call one trial instead of 16. Same scenario, same check.
- `test_frozen_failure_is_not_a_success`: rewritten per I6 (old assertion `st.failed.all() and not st.success.any()` kept, plus the new conditions).
- `test_multi_link_transitions_are_reliable`: assertion unchanged; the marks on two cases changed per I5 and the summary comes from a cached helper.
- `test_summary_splits_failures_by_phase`: assertion unchanged; its `TrialStats(...)` construction now goes through a helper `_stats` that also fills the three new fields (required by I4's new NamedTuple fields).
- Trial counts reduced to 1 (I3) in `test_band_is_measured_against_the_reference_end`, `test_realism_levels_order`, `test_default_joint_friction_defeats_two_links`; their assertions unchanged.

## TDD evidence

RED 1 (new tests written, no code yet):

    ./dev pytest -q -W error tests/test_control_model.py::test_delay_ticks_refuses_a_part_tick tests/test_control_tracker.py::test_design_tables tests/test_control_tracker.py::test_policy_refuses_a_design_for_another_delay tests/test_control_evaluate.py
    E   ImportError: cannot import name 'deterministic' from 'npend.control.evaluate'
    1 error in 1.21s
    (re-run without the evaluate module)
    E           Failed: DID NOT RAISE ValueError        (test_delay_ticks_refuses_a_part_tick)
    E       Failed: DID NOT RAISE ValueError            (test_policy_refuses_a_design_for_another_delay)
    FAILED tests/test_control_model.py::test_delay_ticks_refuses_a_part_tick
    FAILED tests/test_control_tracker.py::test_policy_refuses_a_design_for_another_delay
    2 failed, 1 passed in 10.70s      (the passing one is test_design_tables with the M5 assertions)

Expected: `deterministic` did not exist; neither function raised.

RED 2 (`deterministic` added, I4 not yet; M4 and M7 implemented):

    ./dev pytest -q -W error tests/test_control_evaluate.py tests/test_control_model.py::test_delay_ticks_refuses_a_part_tick tests/test_control_model.py::test_delay_ticks tests/test_control_tracker.py::test_policy_refuses_a_design_for_another_delay
    E       TypeError: TrialStats.__new__() got an unexpected keyword argument 'hold_cart'. Did you mean 'hold_err'?   (x2)
    E       AttributeError: 'TrialStats' object has no attribute 'hold_cart'. Did you mean: 'hold_err'?
    FAILED tests/test_control_evaluate.py::test_summary_splits_failures_by_phase
    FAILED tests/test_control_evaluate.py::test_summary_reports_cart_and_hunt_of_successful_trials
    FAILED tests/test_control_evaluate.py::test_trials_record_the_cart_in_the_hold_and_at_the_end
    3 failed, 25 passed, 7 deselected in 147.27s

Expected: the new fields did not exist. M4 and M7 now pass.

GREEN (I4 implemented, test fixed to record through `rollout_reduce`):

    ./dev pytest -q -W error tests/test_control_evaluate.py::test_trials_record_the_cart_in_the_hold_and_at_the_end tests/test_control_evaluate.py::test_summary_reports_cart_and_hunt_of_successful_trials tests/test_control_evaluate.py::test_summary_splits_failures_by_phase
    3 passed in 9.95s

I6 gate removal (`success=(hold <= BAND)` in `run_trials`, then restored):

    --- gate removed: success=(hold <= BAND)
    >       assert not st.success.any()
    E       assert not np.True_
    E        +      where array([ True]) = TrialStats(success=array([ True]), failed=array([ True]), hold_err=array([0.00881851]), settle_s=array([inf]), track_u...), ref_s=array([1.5]), hold_cart=array([0.74973027]), end_cart=array([0.74973027]), end_cart_speed=array([0.28994201])).success
    1 failed in 5.51s
    old shove 1e9 N: failed True fail_s 1.869 hold_err 88.56 deg (band 5) success False
    new walk 0.8 N: failed True fail_s 4.999 hold_err 0.51 deg (band 5) success True
    --- gate restored
    1 passed in 5.23s
    old shove 1e9 N: failed True fail_s 1.869 hold_err 88.56 deg (band 5) success False
    new walk 0.8 N: failed True fail_s 4.999 hold_err 0.51 deg (band 5) success False

I5 floors RED (`fix_floor_red.py`, original Tunables, committed test function):

    original Tunables (0, 0, 0)->(1, 1, 1) floor 0.8: AssertionError: {'rate': 0.6, 'n': 200, ... 'failed_track': 80, ... 'fail_ref': 34, 'fail_settle': 46, ...}
    original Tunables (0, 1, 0)->(1, 0, 1) floor 0.3: AssertionError: {'rate': 0.19, 'n': 200, ... 'failed_track': 162, ... 'fail_ref': 158, 'fail_settle': 4, ...}

(full lines in the appendix). Floors GREEN: the slow run below.

## Test runs (final code)

    ./dev pytest -q -W error tests/test_control_tracker.py tests/test_control_model.py
    25 passed, 2 deselected in 216.73s (0:03:36)

    ./dev pytest -q -W error tests/test_control_evaluate.py ...    (before the final I4 test fix: 27 passed, 1 failed, the end-state comparison explained under "Rounding growth"; after the fix the three I4 tests: 3 passed in 9.95s; the whole module is in the full run below)

    ./dev pytest -q -W error
    331 passed, 13 deselected in 590.01s (0:09:50)

(320 before this wave + 11 new: test_delay_ticks_refuses_a_part_tick, test_policy_refuses_a_design_for_another_delay, test_summary_reports_cart_and_hunt_of_successful_trials, test_trials_record_the_cart_in_the_hold_and_at_the_end, 7 x test_deterministic_levels.)

    ./dev pytest -q -W error -m slow -rxXs tests/test_control_evaluate.py tests/test_control_tracker.py --durations=0
    55.22s call     tests/test_control_evaluate.py::test_multi_link_transitions_are_reliable[2-mid-start0-target0]
    54.19s call     tests/test_control_evaluate.py::test_multi_link_transitions_are_reliable[3-lab-start2-target2]
    51.78s call     tests/test_control_evaluate.py::test_multi_link_transitions_are_reliable[3-lab-start3-target3]
    51.73s call     tests/test_control_evaluate.py::test_multi_link_transitions_are_reliable[3-lab-start4-target4]
    51.25s call     tests/test_control_evaluate.py::test_multi_link_transitions_are_reliable[2-mid-start1-target1]
    5.84s call     tests/test_control_tracker.py::test_three_links_track_and_hold_with_low_joint_friction
    5.32s call     tests/test_control_tracker.py::test_three_links_fall_at_default_joint_friction
    XFAIL tests/test_control_evaluate.py::test_multi_link_transitions_are_reliable[3-lab-start2-target2] - rate 0.875 (seed 0), 0.845 (seed 1) at full (Task 5): only nominal+spread (0.895) still breaks it, nominal+friction is 1.000; cause not established, see the README
    XFAIL tests/test_control_evaluate.py::test_multi_link_transitions_are_reliable[3-lab-start4-target4] - rate 0.325 (seed 0), 0.37 (seed 1) at full (Task 5): nominal+spread (0.725) and nominal+friction (0.380) both break it; cause not established, see the README
    7 passed, 33 deselected, 2 xfailed in 276.38s (0:04:36)

The 7 passed: the three reliable multi-link cases, the two new floor tests (0.875 >= 0.80, 0.325 >= 0.30; they reuse the cached seed-0 summaries, hence their sub-5 ms durations) and the two slow tracker tests. The two xfails are now strict with raises=AssertionError.

Demo smoke run (`./dev python scripts/demo_tracker.py --n 3 --grade lab --start 000 --target 111`):
    n=3 lab 000->111 joint_friction=0.02 references=0.02 seed=0: success, worst hold error 3.80 deg, peak track use 0.70, cart in hold window peak 0.130 m, at end -0.078 m and -0.094 m/s
    wrote out/tracker/n3_lab_000_111_seed0.mp4
(Task 5 recorded "success, worst hold error 3.80 deg, peak track use 0.70" for the same command: unchanged.)

## Appendix: raw measurement lines

### Width check (`fix_width.py <eps> full`, one process per width, run in parallel)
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

### Damping check and dead zones (`fix_checks.py bcrit`)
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

### Determinism (`fix_checks.py determ`) and two-link default-friction hold (`fix_checks.py hold2`)
```
determ n=1 mid jf=1 nominal, 8 trials: unique hold_err 1 unique track_use 1
determ n=1 mid jf=1 ideal, 8 trials: unique hold_err 1 unique track_use 1
determ n=3 lab jf=0.02 nominal+jitter, 8 trials: unique hold_err 1 unique track_use 1
determ n=1 mid jf=1 nominal+jitter, 8 trials: unique hold_err 8 unique track_use 8
determ n=1 mid jf=1 nominal+pushes, 8 trials: unique hold_err 8 unique track_use 8
hold2 [Q_CART 0.2, Q_CART_RATE 2, R_FORCE 0.05] n=2 mid 00->11 jf=1 nominal (1 deterministic run): failed False hold_err 11.98 deg
hold2 [Q_CART 0.05, Q_CART_RATE 0.5, R_FORCE 0.3] n=2 mid 00->11 jf=1 nominal (1 deterministic run): failed False hold_err 7.01 deg
```

### I6 push choice (`fix_walk.py`)
```
mid one link: track_half 0.75 band deg 5.0
walk 0.6 N: failed True fail_s 10.030 ref_s 1.500 hold window opens 3.500 hold_err 0.138 deg track_use 0.9999 success False
walk 0.7 N: failed True fail_s 6.274 ref_s 1.500 hold window opens 3.500 hold_err 0.279 deg track_use 1.0000 success False
walk 0.8 N: failed True fail_s 4.999 ref_s 1.500 hold window opens 3.500 hold_err 0.505 deg track_use 0.9996 success False
walk 1.0 N: failed True fail_s 3.937 ref_s 1.500 hold window opens 3.500 hold_err 1.377 deg track_use 0.9997 success False
walk 1.2 N: failed True fail_s 3.450 ref_s 1.500 hold window opens 3.500 hold_err 1.734 deg track_use 0.9999 success False
walk 1.5 N: failed True fail_s 3.055 ref_s 1.500 hold window opens 3.500 hold_err 1.942 deg track_use 0.9991 success False
```

### Rollout vs reduced rollout (`fix_enddiff.py full`)
```
full run_trials end -0.019088824270956296 -0.20565723132658298 hold_cart 0.14146163031780118
full rollout     end -0.016789786937238527 -0.20639494101624464 s_end -0.016789786937238527 hold_cart 0.14146163031780118 argmax tick 4223
unbatched reduce vs rollout: max diff 0.002299037333717769 first > 1e-12 at sample 21 end -0.019088824270956296
batched   reduce vs rollout: max diff 0.002299037333717769 first > 1e-12 at sample 21 end -0.019088824270956296
batched diffs every 500 ticks: 0.0e+00 0.0e+00 0.0e+00 0.0e+00 0.0e+00 0.0e+00 0.0e+00 0.0e+00 0.0e+00 0.0e+00 3.5e-17 4.2e-17 4.2e-17 4.2e-17 1.6e-16 3.6e-16 4.2e-16 2.8e-16 3.8e-15 1.2e-14 4.0e-14 1.1e-12 4.0e-11 2.9e-06 1.2e-05 2.0e-03 2.3e-03
```

### Stream A: floors RED with the original Tunables, cart and hunt statistics (mine and the reviewer's script), one link at default friction
```
+ L=.superpowers/sdd/2026-12-05-classical-tracker
+ bash dev python -u .superpowers/sdd/2026-12-05-classical-tracker/fix_floor_red.py
original Tunables (0, 0, 0)->(1, 1, 1) floor 0.8: AssertionError: {'rate': 0.6, 'n': 200, 'median_settle_s': 0.0, 'failed_track': 80, 'failed_band': 0, 'worst_hold_deg': 4.828022502041773, 'max_track_use': 0.9999625861733432, 'fail_ref': 34, 'fail_settle': 46, 'fail_hold': 0, 'hold_err_median_deg': 2.4569585117758086, 'hold_err_p90_deg': 3.8735019461988864, 'hold_cart_median_m': 0.03400647012763563, 'hold_cart_max_m': 0.07561712729621954, 'end_cart_median_m': 0.009983450825803441, 'end_cart_max_m': 0.04906958669062451, 'end_speed_median_mps': 0.05147673602429509, 'end_speed_max_mps': 0.31316123185621747}
original Tunables (0, 1, 0)->(1, 0, 1) floor 0.3: AssertionError: {'rate': 0.19, 'n': 200, 'median_settle_s': 0.0, 'failed_track': 162, 'failed_band': 0, 'worst_hold_deg': 2.9518240094470674, 'max_track_use': 0.999994708482702, 'fail_ref': 158, 'fail_settle': 4, 'fail_hold': 0, 'hold_err_median_deg': 1.449270312321412, 'hold_err_p90_deg': 2.4524842592373592, 'hold_cart_median_m': 0.02049695654800274, 'hold_cart_max_m': 0.040417896221082626, 'end_cart_median_m': 0.008291714876453766, 'end_cart_max_m': 0.021288043407281555, 'end_speed_median_mps': 0.009127641776035339, 'end_speed_max_mps': 0.04467887231281679}
+ bash dev python -u .superpowers/sdd/2026-12-05-classical-tracker/fix_checks.py cart
cart [Q_CART 0.2, Q_CART_RATE 2, R_FORCE 0.05] n=3 lab 000->111 jf=0.02 full 64 seed 7: n 64 rate 0.8438 median_settle_s 0 failed_track 10 failed_band 0 worst_hold_deg 4.646 max_track_use 0.9996 fail_ref 1 fail_settle 9 fail_hold 0 hold_err_median_deg 2.879 hold_err_p90_deg 3.923 hold_cart_median_m 0.1041 hold_cart_max_m 0.2037 end_cart_median_m 0.05274 end_cart_max_m 0.1089 end_speed_median_mps 0.05202 end_speed_max_mps 0.2179
+ bash dev python -u .superpowers/sdd/2026-12-05-classical-tracker/fix_checks.py cart_orig
cart_orig [Q_CART 0.05, Q_CART_RATE 0.5, R_FORCE 0.3] n=3 lab 000->111 jf=0.02 full 64 seed 7: n 64 rate 0.625 median_settle_s 0 failed_track 24 failed_band 0 worst_hold_deg 4.63 max_track_use 0.9999 fail_ref 6 fail_settle 18 fail_hold 0 hold_err_median_deg 2.373 hold_err_p90_deg 3.925 hold_cart_median_m 0.03625 hold_cart_max_m 0.06261 end_cart_median_m 0.01005 end_cart_max_m 0.04543 end_speed_median_mps 0.04358 end_speed_max_mps 0.3469
+ bash dev python -u .superpowers/sdd/2026-12-05-classical-tracker/final_review_checks.py cart
6. [cart] 3 lab 000->111 full, 64 trials seed 7: successes 54, track_half 1.0, ref end cart -0.0000
   successes, hold window: peak |cart| m: median 0.1041 p90 0.1498 max 0.2037
   successes, hold window: peak |cart speed| m/s: median 0.2351 p90 0.3339 max 0.4772
   successes, end of trial: |cart| m: median 0.0527 p90 0.0938 max 0.1089  |cart speed| m/s: median 0.0520 p90 0.1714 max 0.2179
   successes: worst hold err deg: median 2.8791 p90 3.9225 max 4.6463
+ bash dev python -u .superpowers/sdd/2026-12-05-classical-tracker/final_review_checks.py cart_orig
6. [cart_orig] 3 lab 000->111 full, 64 trials seed 7: successes 40, track_half 1.0, ref end cart -0.0000
   successes, hold window: peak |cart| m: median 0.0363 p90 0.0500 max 0.0626
   successes, hold window: peak |cart speed| m/s: median 0.3387 p90 0.4767 max 0.8144
   successes, end of trial: |cart| m: median 0.0100 p90 0.0272 max 0.0454  |cart speed| m/s: median 0.0436 p90 0.1253 max 0.3469
   successes: worst hold err deg: median 2.3734 p90 3.9254 max 4.6304
+ bash dev python -u .superpowers/sdd/2026-12-05-classical-tracker/fix_checks.py one
one [Q_CART 0.2, Q_CART_RATE 2, R_FORCE 0.05] n=1 mid 0->1 jf=1 full 200 seed 0: n 200 rate 0.975 median_settle_s 0 failed_track 0 failed_band 5 worst_hold_deg 5.677 max_track_use 0.6135 fail_ref 0 fail_settle 0 fail_hold 0 hold_err_median_deg 2.972 hold_err_p90_deg 4.262 hold_cart_median_m 0.2202 hold_cart_max_m 0.3715 end_cart_median_m 0.1227 end_cart_max_m 0.3631 end_speed_median_mps 0.2369 end_speed_max_mps 0.5614
one [Q_CART 0.05, Q_CART_RATE 0.5, R_FORCE 0.3] n=1 mid 0->1 jf=1 full 200 seed 0: n 200 rate 1 median_settle_s 0 failed_track 0 failed_band 0 worst_hold_deg 4.035 max_track_use 0.2151 fail_ref 0 fail_settle 0 fail_hold 0 hold_err_median_deg 2.268 hold_err_p90_deg 3.445 hold_cart_median_m 0.03369 hold_cart_max_m 0.06434 end_cart_median_m 0.01714 end_cart_max_m 0.04527 end_speed_median_mps 0.08651 end_speed_max_mps 0.1939
```

### Stream B: ladder smoke run (deterministic levels), seed-1 headline cases with the new columns, seeds 0 and 7
```
+ L=.superpowers/sdd/2026-12-05-classical-tracker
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
+ bash dev python -u .superpowers/sdd/2026-12-05-classical-tracker/fix_checks.py headline
headline [Q_CART 0.2, Q_CART_RATE 2, R_FORCE 0.05] n=3 lab 000->111 jf=0.02 full 200 seed 0: n 200 rate 0.875 median_settle_s 0 failed_track 24 failed_band 1 worst_hold_deg 5.184 max_track_use 1 fail_ref 1 fail_settle 23 fail_hold 0 hold_err_median_deg 2.696 hold_err_p90_deg 4.125 hold_cart_median_m 0.1006 hold_cart_max_m 0.2224 end_cart_median_m 0.046 end_cart_max_m 0.1558 end_speed_median_mps 0.05562 end_speed_max_mps 0.2592
headline [Q_CART 0.2, Q_CART_RATE 2, R_FORCE 0.05] n=3 lab 000->111 jf=0.02 full 200 seed 7: n 200 rate 0.88 median_settle_s 0 failed_track 23 failed_band 1 worst_hold_deg 7.305 max_track_use 0.9998 fail_ref 1 fail_settle 22 fail_hold 0 hold_err_median_deg 2.949 hold_err_p90_deg 4.048 hold_cart_median_m 0.1025 hold_cart_max_m 0.2073 end_cart_median_m 0.05235 end_cart_max_m 0.1372 end_speed_median_mps 0.05408 end_speed_max_mps 0.2284
```

## Numbers now in the README headline area
- Seed-1 rates (unchanged): 2 mid 00->11 0.970, 11->00 1.000; 3 lab 000->111 0.845, 111->000 1.000, 010->101 0.370 (all re-run, identical).
- Three links 000->111 other seeds: seed 0 0.875, seed 7 0.880.
- Sensitivity (Task 5, seed 0): 0.875 / 0.455 / 0.135 / 0.000 at joint friction 0.02 / 0.05 / 0.1 / 1.0.
- 000->111 seed 1, successful trials: hold error median 2.94, p90 4.18 deg; cart in hold median 0.102, max 0.227 m; at end max 0.142 m, 0.310 m/s. Original vs committed Tunables (64 trials seed 7): cart in hold median 0.036 / max 0.063 m against 0.104 / 0.204 m.
- Width check: 0.860 / 0.880 / 0.880 at 1e-3 / 1e-2 / 1e-1 rad/s (seed 7), 23 plant failures each.

## Could not do / concerns
- Nothing left undone. M8 was taken as a comment (building `cfg` without `nominal` needs a new helper in `params.py`, outside the allowed edit there).
- The width check had to let `checks.validate` through for the cfg-only default-friction `nominal(n, grade)` call in `design`/`make_policy` (M8's call) at width 1e-3; the low-friction plant itself was validated.
- Rounding differences between `rollout` and `rollout_reduce` grow to millimetres in a hunting hold, so the demo's stored rollout is not bit-identical to `run_trials`; the hunting also means one-trial "deterministic" figures can differ in the last digits between calls of different batch size (6.01 vs 6.02 deg at jf 0.1). Reported, not changed.
- The cart wander is large (three links: up to 0.23 m in the hold, ends up to 0.14 m off centre at 0.31 m/s; one link at default friction: up to 0.37 m of a 0.75 m half-track). Adding a cart criterion would lower the headline rates; that is the owner's decision.
