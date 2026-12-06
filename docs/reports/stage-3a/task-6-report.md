# Task 6 report: joint friction as a hardware variant, and low-friction references

**Status:** DONE. The three-link low-friction swing-up (lab, 000 to 111) is tracked and then held for 10 s.

## What was implemented

- `src/npend/params.py`: `MU_JOINT = 1e-3` and `LOW_JOINT_FRICTION = 0.02`. `nominal(n, grade, length_scale=1.0, joint_friction=1.0)` scales only `mu_joint` (`MU_JOINT * joint_friction`) and raises `ValueError` for a negative value (or NaN). Zero is allowed. `variant_suffix(jf)` gives `""` for 1.0 and `f"_jf{jf:g}"` otherwise. `variant_root(jf)` is `"data/references" + variant_suffix(jf)`. With `joint_friction=1.0`, `nominal(n, grade)` returns the same values as before (`1e-3 * 1.0` is exactly `1e-3`).
- `src/npend/planner/model.py`: `from_nominal(n, grade, length_scale=1.0, joint_friction=1.0)`.
- `src/npend/planner/batch.py`:
  - New `default_run_dir(jf)` returns `"out/plan_runs" + suffix`.
  - `plan_group(n, grade, workers, run_dir=None, root=None, only=None, joint_friction=1.0, *, _task)` builds its model from the variant. `None` paths become the variant's defaults; an explicit path is used as given.
  - The seeding loads (`_load_or_none`) pass the variant model.
  - `plan_all(..., run_dir=None, root=None, ..., joint_friction=1.0)`, `stored_libraries(root=None, joint_friction=1.0)` and `write_feasibility(root=None, joint_friction=1.0)` all load with the variant model.
  - Module docstring updated.
- `src/npend/planner/library.py`: `feasibility_markdown(libraries, joint_friction=1.0)`. For a non-default variant the opening paragraph starts with one sentence naming it: "These tables are for the hardware variant with 0.02 times the default joint Coulomb friction (2e-05 N m per joint)." The default text is unchanged, and `data/references/feasibility.md` was not touched.
- `scripts/plan_all.py`: new `--joint-friction` option (default 1, rejects negative values). The run and library directories come from `default_run_dir` and `variant_root`.
- `scripts/render_plans.py`: new `--joint-friction` option. It loads the variant's library with the variant model, verifies and replays on the variant (`render_reference(..., joint_friction=1.0)`), and `--out` defaults to `out/plans` plus the suffix.
- `tests/test_control_tracker.py`: `run` gained `joint_friction=1.0`. It loads `load(n, grade, variant_root(jf), model=from_nominal(n, grade, joint_friction=jf))` and gives the variant's nominal `p` to the plant, `design` and `make_policy`. `run_low = functools.partial(run, joint_friction=LOW_JOINT_FRICTION)`, so the two share one body. The brief's three tests were added verbatim.
- `data/references_jf0.02/`: 9 libraries plus `feasibility.md` and `feasibility.json`.

## TDD evidence

RED (after the Step 1 tests were written and before any code):
`./dev pytest -q -W error tests/test_params.py::test_joint_friction_variant tests/test_planner_model.py::test_from_nominal_joint_friction tests/test_planner_batch.py::test_variant_group_is_planned_for_its_own_model`
```
tests/test_params.py:5: ImportError: cannot import name 'LOW_JOINT_FRICTION' from 'npend.params'
```
The other two, run on their own:
```
FAILED tests/test_planner_model.py::test_from_nominal_joint_friction - TypeError (unexpected keyword 'joint_friction')
FAILED tests/test_planner_batch.py::test_variant_group_is_planned_for_its_own_model - TypeError: plan_group() got an unexpected keyword argument 'joint_friction'
2 failed in 1.86s
```
These failures were expected: none of the interfaces existed yet.

GREEN:
`./dev pytest -q -W error tests/test_params.py tests/test_planner_model.py tests/test_planner_batch.py tests/test_planner_library.py tests/test_render_plans.py` gave `72 passed, 2 deselected in 52.27s`.
Full suite before the first commit: `./dev pytest -q -W error` gave `301 passed, 4 deselected in 428.42s`.

The Step 5 tests need the variant libraries, so they were written while the plan ran and run once it finished:
`./dev pytest -q -W error -m 'slow or not slow' tests/test_control_tracker.py` gave `9 passed in 36.09s` (three-link low friction 6.3 s, three-link default friction 5.2 s, two-link low friction 3.9 s).
Whole suite including every slow test: `./dev pytest -q -W error -m 'slow or not slow'` gave `308 passed in 561.60s`, with no warnings (`-W error`).

## Step 4: planning run (`plan_all.py --n 1 2 3 --joint-friction 0.02`, log in `out/plan_jf0.02.log`)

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

## Measured numbers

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

## Files changed

- `src/npend/params.py`, `src/npend/planner/model.py`, `src/npend/planner/batch.py`, `src/npend/planner/library.py`
- `scripts/plan_all.py`, `scripts/render_plans.py`
- `tests/test_params.py`, `tests/test_planner_model.py`, `tests/test_planner_batch.py`, `tests/test_control_tracker.py`
- `data/references_jf0.02/` (new)

## Commits

- `0117186` feat: joint friction as a hardware variant
- `a43bb85` feat: low-joint-friction reference libraries, three-link tracking tests

## Self-review and notes

- **Extra helpers.** Two small helpers are not in the brief's interface: `params.variant_suffix` and `batch.default_run_dir`. They keep the `_jf<value>` suffix in one place for the library, run and render directories. `library.py` is not in the brief's list of files to modify, but the dispatch's resolution put the variant sentence in `feasibility_markdown`.
- **No old slow test to replace.** Step 5 says the new tests replace "the old slow test", but `tests/test_control_tracker.py` at `b16c1c3` had no slow test, so nothing was removed. The two new slow tests and the new fast test were added.
- **Default variant unchanged.**
  - Existing call sites pass `root`/`run_dir` explicitly or rely on the defaults, which resolve to the old paths.
  - `nominal(n, grade)` is bit-identical to before.
  - The committed `data/references/` loads (`test_planner_library` passes) and was not rewritten. The default planner was not run.
- **Render script.** Smoke-checked with `--n 1 --grade hobby --joint-friction 0.02 --only 0_1 --out /tmp/render_jf`: it wrote a 2.0 s video. Nothing from that run was committed.
- **Margin on the goal test.** The hold is a limit cycle whose size is set by the remaining joint friction (0.015 rad on link 1). It sits at about 43% of the 2 deg threshold. Under full realism (pushes, jitter, parameter spread) that margin is untested here.

## Fix round 1

Commit `f747622` fix: variant feasibility JSON names its joint friction; reject ambiguous variant values

### What changed

- **F1.** `batch.write_feasibility` now adds `"joint_friction"` and `"mu_joint"` (N m per joint) to every `feasibility.json` entry when the variant is not the default. They sit between `grade` and `results`. The default table is written exactly as before.
  - `data/references_jf0.02/feasibility.json` was regenerated with `write_feasibility(joint_friction=0.02)`, with no replanning. Its diff is 18 added lines: two in each of the 9 entries (`"joint_friction": 0.02, "mu_joint": 2e-05`).
  - `git status` and `git diff --stat` showed no other change under `data/`. `data/references/` and `data/references_jf0.02/feasibility.md` are unchanged.
  - New test `test_variant_feasibility_files_name_the_variant` (in `tests/test_planner_batch.py`) runs `plan_all(ns=[1], grades=["hobby"], joint_friction=0.02)` into `tmp_path`. It checks that the markdown names the variant and that every JSON entry has `joint_friction == 0.02` and `mu_joint ≈ 2e-5`.
  - `test_feasibility_covers_every_stored_library` gained one assertion: the default table has no `joint_friction` key.
- **F2.** `params.variant_suffix` (and so `variant_root` and `batch.default_run_dir`) now raises `ValueError` when `float(f"{jf:g}") != jf`, or when `jf` is negative or NaN. New test `test_each_variant_value_has_its_own_directory`: `variant_root(0.0)` gives `"data/references_jf0"`, and `0.02000001`, `1/3`, NaN and `-0.5` raise.
  - The reviewer's example value is off by one digit. `:g` keeps 6 significant figures, so `0.0200001` is written exactly (`format(0.0200001, "g") == "0.0200001"`) and already gets its own directory; my first version of the test failed with "DID NOT RAISE" on it. `0.02000001` really does format as `0.02`, so the test uses that value. The check itself is the one the reviewer asked for.
  - Explicit `root`/`run_dir` arguments are still used as given, without this check.
- **F3.** `scripts/plan_all.py` and `scripts/render_plans.py` now reject `--joint-friction` with `if not jf >= 0`, which also catches NaN.

### Commands and output

- `./dev pytest -q -W error tests/test_planner_batch.py tests/test_params.py tests/test_planner_library.py`: first run `1 failed, 36 passed` (the `0.0200001` case above). After the test fix: `37 passed, 2 deselected in 39.04s`.
- Regeneration: `write_feasibility(joint_friction=0.02)` returned the 9 groups n = 1..3 on lab, mid and hobby. `git diff --stat -- data/` gave `data/references_jf0.02/feasibility.json | 18 ++++++++++++++++++`, and nothing else.
- `./dev pytest -q -W error`: `304 passed, 6 deselected in 427.74s` (other processes were using cores during the run).
