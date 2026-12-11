# Trajectory planner

The planner finds, for each pair of configurations of the links (every link up or down, `2^n x 2^n` pairs), a force trajectory that swings the pendulum from one to the other within the grade's limits. It produces one reference library per link count and grade, `data/references/n{n}_{grade}.npz`, and a feasibility table, `data/references/feasibility.md` (with `feasibility.json`). Both are committed.

Commands (run with `./dev`):

    ./dev python scripts/plan_all.py --joint-friction 1 --n 1 2                 # plan; resumable, run files in out/plan_runs
    ./dev python scripts/plan_all.py --joint-friction 1 --n 3 --workers 12      # three links take about half an hour
    ./dev python scripts/plan_all.py --joint-friction 1 --n 2 --grades mid --only 00_11 01_10 --redo
    ./dev python scripts/render_plans.py --joint-friction 1 --n 2 --grade mid   # all-down to all-up, back, and the longest plan
    ./dev python scripts/render_plans.py --joint-friction 1 --n 3 --grade lab --all
    ./dev python scripts/render_plans.py --joint-friction 1 --n 1 --grade hobby --only 0_1 --out out/plans

Videos go in `out/plans/` (git-ignored), named like `n3_lab_000_111.mp4`. The solid drawing is the reference; the ghost is the full open-loop replay of its force through the simulator.

Plans keep the force within 0.8, the top speed within 0.8 and the track half-length within 0.7 of each grade's limits. Every reference is found with a wider friction smoothing than the simulator, then polished at the simulator's own friction widths on a 0.01 s grid, and verified by replaying short 0.1 s windows from the reference through the simulator. References with status `planned` have been polished and verified; other statuses may keep a motion that failed verification or was never polished (a `hold` is a linear guess), and only `planned` and `hold` are usable by default. `planned` means consistent with the idealized simulator at nominal parameters over 0.1 s open-loop windows, with no motor lag, delay, noise or parameter spread; it is not evidence that a controller can track the reference.

Each library and each run file carries a fingerprint of what it was planned for: the planner model (masses, lengths, friction, limits, control period) and the tunables that shape a plan or its check (margins, friction widths, grids, window tolerances, the duration ladder). `load` raises `ValueError`, naming the fields that differ, for a library planned for anything else or without a fingerprint, and a planning run ignores stale run files and plans those transitions again.

A transition is `(start, target, net)`: `start` and `target` are tuples with one entry per link (0 down, 1 up), and `net[i]` is the number of half-turns link `i` makes on the way. Statuses:

- `planned`: a polished, verified reference within the margins.
- `hold`: start equals target; the reference holds the equilibrium for 1 s.
- `full_limits_only`: found and verified only with the full limits, not the margins. Not used unless asked for.
- `unverified`: the optimizer found a motion that the simulator's replay does not confirm.
- `not_found`: no motion found. The table lists the smallest relaxation of each limit found to work (`need`), or "not probed" for a limit the time budget never reached. The `need` factors come from search-grade solves (wide friction smoothing, 0.02 s grid) that were neither polished nor verified, so they are estimates of an upper bound, not measured requirements.
- `error`: the worker crashed or died; planned again on the next run.

Durations: `T` is the duration of the stored reference and `T_fastest` the shortest duration on the ladder (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0 s) that solved and verified. The ladder starts at 1.0, 1.5 and 2.0 s for one, two and three links, so `T_fastest` is not a lower bound on how fast the motion can be done. The stored reference is one ladder step slower than `T_fastest` when that also verifies; one planned from a limit probe keeps the probe's duration (4 or 6 s) for both.

Loading a reference and chaining two:

    from npend.planner.library import load, shift_to
    lib = load(2, "mid")                          # data/references/n2_mid.npz
    a = lib.reference((0, 0), (1, 1))             # Reference: x (K+1, 2n+2), f (K,), control_dt
    b = lib.reference((1, 1), (0, 1))
    b = shift_to(b, a.x[-1][:3])                  # add whole turns to the angles so b starts where a ends

`Library.reference` raises `KeyError` for a transition without a usable reference (`allow_full_limits=True` also accepts `full_limits_only`). `mirror_reference` gives the same motion swung the other way.

Run time, measured on 12 worker processes of a Ryzen 7 9700X: one and two links took about 2 minutes in total, three links 7, 8 and 12 minutes for lab, mid and hobby; the whole run (`plan_all.py --n 1 2 3`) took 29 minutes.

### Result

The planner used these grade limits (cart acceleration and top speed): hobby 20 m/s^2 and 2 m/s, mid 30 m/s^2 and 3 m/s, lab 50 m/s^2 and 5 m/s. Every transition for one, two and three links is planned on all three grades: 2, 12 and 56 transitions per grade, plus 2, 4 and 8 holds. Durations of the planned references (from `data/references/feasibility.md`):

| links | lab | mid | hobby |
|---|---|---|---|
| 1 | 1.5 s | 1.5 s | 1.5 to 2.0 s |
| 2 | 2.0 s | 2.0 to 2.5 s | 1.5 to 3.0 s |
| 3 | 2.0 to 2.5 s | 2.0 to 4.0 s | 2.0 to 6.0 s |

This passes the first stop point of the design spec: every three-link transition on the lab grade is planned or a hold.
