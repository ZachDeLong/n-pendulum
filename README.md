# n-pendulum

A JAX simulator of an n-link pendulum on a cart (n = 1 to 3), with a hardware realism layer: friction, motor force limits and lag, command delay, quantized encoders and random pushes. It runs batched rollouts on the GPU and can render a rollout to video.

This repository currently covers stage 1 (simulator and hardware realism layer). The design for the whole controller is in [docs/superpowers/specs/2026-12-04-pendulum-controller-design.md](docs/superpowers/specs/2026-12-04-pendulum-controller-design.md).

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

## Known limits of the model

- Coulomb friction is smoothed with `tanh`, so there is no true stiction: a cart pushed with a force below `mu_cart` creeps instead of staying put.
- A push on a link is a pure torque on that link's absolute angle, with no reaction on the cart.
- The speed-dependent force limit is applied to the command before the motor lag, so the applied force can briefly exceed the limit (by a few percent of `f_max`). Above `v_max` the motor stops pushing but does not brake, so swinging links can carry the cart past `v_max`.
- Link flex, belt stretch, backlash and cable drag are not modelled.

## Conventions

- Coordinates: `q = [x, theta_1 ... theta_n]`. `x` is the cart position in metres, zero at the track centre. `theta_i` is the absolute angle of link i from upright in radians, positive toward +x. A link's far joint is at `(l sin(theta), l cos(theta))` from its near joint, y up.
- State: `x = concat(q, qdot)`, shape `(2n+2,)`.
- Equation of motion: `M(q) qddot + bias(q, qdot) = [f_cart, 0, ..., 0] + friction(qdot) + tau_ext`.
- Physics step 2.5e-4 s, RK4, inputs held constant across a step. Gravity 9.81. All arithmetic is float64.
- A controller sees only encoder readings (cart position and relative joint angles, quantized), never velocities, true state or true parameters.
