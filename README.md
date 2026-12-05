# n-pendulum

A JAX simulator of an n-link pendulum on a cart (n = 1 to 3), with a hardware realism layer: friction, motor force limits and lag, command delay, quantized encoders and random pushes. It runs batched rollouts on the GPU and can render a rollout to video.

This repository currently covers stage 1 (simulator and hardware realism layer). The design for the whole controller is in [docs/superpowers/specs/2026-12-04-pendulum-controller-design.md](docs/superpowers/specs/2026-12-04-pendulum-controller-design.md).

## Setup and the `./dev` convention

The project runs inside WSL2 Ubuntu only, with uv and Python 3.13. `./dev <args>` means:

    wsl -d Ubuntu -e bash -lc "cd /mnt/c/Users/zachd/n-pendulum && bash dev <args>"

`dev` runs `uv run <args>` in the project environment.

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

## Conventions

- Coordinates: `q = [x, theta_1 ... theta_n]`. `x` is the cart position in metres, zero at the track centre. `theta_i` is the absolute angle of link i from upright in radians, positive toward +x. A link's far joint is at `(l sin(theta), l cos(theta))` from its near joint, y up.
- State: `x = concat(q, qdot)`, shape `(2n+2,)`.
- Equation of motion: `M(q) qddot + bias(q, qdot) = [f_cart, 0, ..., 0] + friction(qdot) + tau_ext`.
- Physics step 2.5e-4 s, RK4, inputs held constant across a step. Gravity 9.81. All arithmetic is float64.
- A controller sees only encoder readings (cart position and relative joint angles, quantized), never velocities, true state or true parameters.
