# n-pendulum

A JAX simulator of an n-link pendulum on a cart (n = 1 to 3), with a hardware realism layer: friction, motor force limits and lag, command delay, quantized encoders and random pushes. It runs batched rollouts on the GPU and can render a rollout to video.

The repository covers stage 1 (simulator and hardware realism layer) and stage 2 (a trajectory planner with reference libraries for every transition between the up and down configurations of the links). The design for the whole controller is in [docs/superpowers/specs/2026-12-04-pendulum-controller-design.md](docs/superpowers/specs/2026-12-04-pendulum-controller-design.md).

## Setup and the `./dev` convention

The project runs inside WSL2 Ubuntu only, with uv and Python 3.13. `./dev <args>` means:

    wsl -d Ubuntu -e bash -lc "cd /mnt/c/Users/zachd/n-pendulum && bash dev <args>"

`dev` runs `uv run <args>` in the project environment.

First-time setup: install uv inside WSL (not on Windows). The environment lives at `~/.venvs/n-pendulum` inside WSL, outside the Windows checkout; the first `./dev pytest -q` creates it and installs the dependencies.

## Tests

    ./dev pytest -q

## Benchmark

    ./dev python scripts/bench.py

Measured on an RTX 5060 Ti (three-link, `mid` grade, 4096 environments, 1,000 control ticks, float64):

    device=cuda:0 envs=4096 control_steps_per_s=1470545

The first call, including compilation, took 3.8 s. Under WSL2, JAX's GPU allocator gets about 3.7 GiB rather than the card's full memory, and JAX lists NVIDIA on WSL2 as experimental.

## Free-swing demo

    ./dev python scripts/demo_freeswing.py [--n 3] [--grade hobby] [--seconds 10] [--out out/freeswing_n3.mp4]

Starts every link upright with 0.01 rad added to each angle, applies no force and renders the fall to an MP4. Videos go in `out/`, which is git-ignored.

## Parameter checks and sweeps

`nominal` validates every parameter set it builds (`npend.checks.validate`) and raises `ValueError` rather than simulate something other than what was asked for. Code that builds or edits parameters itself, for example a sweep over link length or delay, must either go through `nominal` or call `validate(cfg, p, hw, frac)` on the result. Inside jitted code nothing can raise, so the simulator clips a delay longer than its buffer and integrates stiff friction inaccurately without any sign of it.

### Supported `length_scale`

The joint friction's Coulomb term is smoothed with `tanh(speed / 0.01 rad/s)`, so at rest it acts like a viscous damper of slope `mu_joint / 0.01`. That slope is fixed while link inertia shrinks roughly as length cubed, so short links make the velocity dynamics stiff, and RK4 at the fixed 0.25 ms step goes wrong: the state stays finite, but at scale 0.25 the angle error after 3 s reaches about 0.08 rad, comparable to the 5 degree success band. `validate` requires `PHYS_DT * stiffness <= 2.5` (RK4's real-axis stability limit is 2.785) at a near-worst sample: friction doubled, masses and inertias at 1 minus the grade's uncertainty. This is not the absolute worst case, because `sample` also varies link length and centre of mass. With those at their minimum too, a `hobby` three-link sample at scale 0.5 reaches 2.67, over the 2.5 check but still under 2.785.

Measured `PHYS_DT * stiffness` at that near-worst sample, three links:

| grade | 1.0 | 0.75 | 0.6 | 0.5 | 0.35 | 0.25 |
|---|---|---|---|---|---|---|
| hobby | 0.55 | 0.77 | 1.41 | 2.31 | 6.19 | 15.96 |
| mid | 0.34 | 0.73 | 1.33 | 2.19 | 5.86 | 15.12 |
| lab | 0.33 | 0.71 | 1.29 | 2.12 | 5.68 | 14.66 |

Supported: `length_scale >= 0.5` for two and three links, in every grade; `>= 0.35` for one link. Smaller scales raise `ValueError`. Scale 0.5 on `hobby` has little margin, so treat results there with care.

## Trajectory planner

The planner finds, for each pair of configurations of the links (every link up or down, `2^n x 2^n` pairs), a force trajectory that swings the pendulum from one to the other within the grade's limits. It produces one reference library per link count and grade, `data/references/n{n}_{grade}.npz`, and a feasibility table, `data/references/feasibility.md` (with `feasibility.json`). Both are committed.

Commands (run with `./dev`):

    ./dev python scripts/plan_all.py --n 1 2                 # plan; resumable, run files in out/plan_runs
    ./dev python scripts/plan_all.py --n 3 --workers 12      # three links take about half an hour
    ./dev python scripts/plan_all.py --n 2 --grades mid --only 00_11 01_10 --redo
    ./dev python scripts/render_plans.py --n 2 --grade mid   # all-down to all-up, back, and the longest plan
    ./dev python scripts/render_plans.py --n 3 --grade lab --all
    ./dev python scripts/render_plans.py --n 1 --grade hobby --only 0_1 --out out/plans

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

## Known limits of the model

- Coulomb friction is smoothed with `tanh`, so there is no true stiction: a cart pushed with a force below `mu_cart` creeps instead of staying put.
- A push on a link is a pure torque on that link's absolute angle, with no reaction on the cart.
- The speed-dependent force limit is applied to the command before the motor lag, so the applied force can briefly exceed the limit (by a few percent of `f_max`). Above `v_max` the motor stops pushing but does not brake, so swinging links can carry the cart past `v_max`.
- Link flex, belt stretch, backlash and cable drag are not modelled.
- Planner: "not found" is not proof that a transition is impossible. IPOPT is a local solver; failed transitions report the smallest relaxation of each limit that was found to work. Those factors come from unpolished, unverified search-grade solves, so they are estimates of an upper bound.
- Planner: references are searched with a wider friction smoothing than the simulator and then polished at the simulator's widths.
- Planner: the full open-loop replay of a reference drifts off for almost every multi-link reference, whatever the target, including those that end with every link down, because the motion passes through unstable configurations. That is expected, and it is why verification uses 0.1 s windows restarted from the reference.
- Planner: `planned` is checked against the idealized simulator at nominal parameters only (no motor lag, delay, noise or parameter spread). It is not evidence that a controller can track the reference.

## Conventions

- Coordinates: `q = [x, theta_1 ... theta_n]`. `x` is the cart position in metres, zero at the track centre. `theta_i` is the absolute angle of link i from upright in radians, positive toward +x. A link's far joint is at `(l sin(theta), l cos(theta))` from its near joint, y up.
- State: `x = concat(q, qdot)`, shape `(2n+2,)`.
- Equation of motion: `M(q) qddot + bias(q, qdot) = [f_cart, 0, ..., 0] + friction(qdot) + tau_ext`.
- Physics step 2.5e-4 s, RK4, inputs held constant across a step. Gravity 9.81. All arithmetic is float64.
- A controller sees only encoder readings (cart position and relative joint angles, quantized), never velocities, true state or true parameters.
