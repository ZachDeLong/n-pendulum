# Neural controller for an n-link cart-pendulum: simulation design

Date: 2026-12-04
Status: never formally approved. Amended 2026-12-10 by Zach's rulings after the independent review (`docs/reports/rulings.md`); the amendments are marked where they apply.

Items marked **(call)** were decided by Claude, not by Zach. Everything else Zach said or approved.

## Intent

Zach saw a video of a triple inverted pendulum on a cart moving between all of its equilibria and wants to know whether he could build a neural controller that does the same: move an n-link pendulum between any two of its equilibrium configurations using only the horizontal motion of the cart.

The plan is simulation first, then a physical rig only if the simulation shows it is worthwhile. "Worthwhile" means the controller would survive on real hardware. So the simulation exists to answer one question: **for which link counts, and on what grade of hardware, does this work?**

## Goals

1. A simulator of an n-link pendulum on a cart that includes the things real hardware does to a controller: limited motor force, limited track, quantized encoders, no direct velocity measurement, control delay, friction, and uncertain physical parameters.
2. A trajectory planner that, for each transition between equilibria, either produces a reference motion that fits within the hardware limits or reports that none exists.
3. A classical baseline controller that follows those references, evaluated under the same realism.
4. A neural controller trained with reinforcement learning to follow those references under randomized hardware.
5. A **feasibility map**: for n = 1, 2, 3 and for each hardware grade, the success rate of every transition, for both the neural and the classical controller, plus how sensitive success is to each hardware parameter.
6. A short report with the map, videos of rollouts, and a recommendation: build a rig (and to what spec) or don't.

## Non-goals

- Four or more links.
- One network that handles several link counts.
- A neural controller that needs no reference trajectories at run time (see "Stretch").
- Anything physical: mechanical design, firmware, real-time code, identifying a real rig's parameters.
- Camera-based sensing.

## Anti-goals

These would make the project a failure even if the numbers look good:

- A controller that only works in the idealized simulator.
- A controller that reads anything a rig could not give it, such as true velocities or true physical parameters.
- "Success" that is really a simulator artifact: a coarse integrator, a transition that passes through the target without holding it, or a reward that can be gamed.
- A result tuned to one set of physical parameters.
- A map that hides its limits. The simulator leaves out link flex, belt stretch, backlash and cable drag. A pass in simulation is necessary evidence for a rig, not sufficient, and the report must say so.

## Constraints

- One machine: RTX 5060 Ti (16 GB), Ryzen 7 9700X, 32 GB RAM, Windows 11 with WSL2 Ubuntu.
- One person, working with coding agents.
- No budget for cloud compute assumed. **(call)**

## Approaches

Three ways to build the controller were considered.

**A. Imitate a classical controller.** Trajectory optimization plans each transition, a classical tracker follows it, and a network learns to copy the tracker across randomized hardware. Most likely to reach three links, but the network inherits the tracker's brittleness under noise and delay.

**B. Pure reinforcement learning.** The network learns from scratch across thousands of parallel simulations. Simplest pipeline, but likely to stall at three links and to balance imprecisely.

**C. Planned trajectories plus reinforcement learning.** Trajectory optimization supplies reference motions; reinforcement learning trains the network to follow them under noise, delay, friction and randomized hardware. Most work, because both pipelines get built, but the references solve the exploration problem and the learning supplies robustness. This is the recipe used for sim-to-real legged robots.

**Zach picked C.** Two side benefits drove the recommendation: the planner alone shows whether a transition is physically possible on given hardware, and the classical tracker gives a baseline the neural controller has to beat.

## The system

### State and equilibria

The system has a cart position and n link angles. Each link can rest pointing up or down, so there are 2^n equilibria and 2^n(2^n − 1) transitions: 2, 12 and 56 for one, two and three links. Holding at an equilibrium is treated as a transition from a configuration to itself.

### Simulator

- Rigid-body dynamics of a planar chain on a cart, written once for general n.
- Fixed-step integration at a rate well above the control rate, so the controller cannot exploit integration error.
- Runs thousands of copies in parallel on the GPU.
- Validated before anything is built on it: energy is conserved with friction off; the one-link case matches the textbook equations; the linearization at each equilibrium matches an independent derivation.

### Hardware realism layer

Sits between the controller and the dynamics. Every item is a parameter that can be fixed, randomized per episode, or swept.

| Effect | Model **(call)** |
|---|---|
| Motor | Controller commands a force. The motor applies it through a first-order lag, clipped to a force limit that falls off with cart speed. |
| Track | Finite length. Touching either end ends the episode as a failure. |
| Encoders | Cart position and the relative angle at each joint, quantized to the encoder's resolution. No velocity signal. |
| Timing | Fixed control rate, plus a delay between measurement and applied force, with jitter. |
| Friction | Viscous plus Coulomb, on the cart and at each joint. |
| Parameters | Mass, length, centre of mass and inertia of each link drawn from a range around nominal. |
| Disturbances | Occasional random pushes on the cart and links, standing in for effects the model leaves out. No datasheet gives their size, so push size is a reported axis: scored trials run at a stated default level, and the report plots success against push size. |

The force-command interface is a call. Some rigs instead command cart acceleration through a fast inner loop. Revisit when choosing a real motor drive.

### Hardware grades

Three named grades, so the map reads as "what do I need to buy". The numbers are starting points and the builder should adjust them after checking real parts. **(call)**

| | Hobby | Mid | Lab |
|---|---|---|---|
| Drive | belt and hobby servo | belt and industrial servo | linear motor |
| Track length | 1.0 m | 1.5 m | 2.0 m |
| Peak cart acceleration (pendulum attached) | 20 m/s² | 30 m/s² | 50 m/s² |
| Cart top speed | 2 m/s | 3 m/s | 5 m/s |
| Moving mass of the cart | 0.5 kg | 1 kg | 2 kg |
| Encoder resolution | 12 bit | 16 bit | 20 bit |
| Control rate | 500 Hz | 1 kHz | 2 kHz |
| Total delay (not counting motor lag) | 4 ms | 2 ms | 0.5 ms |
| Parameter uncertainty | ±10% | ±5% | ±2% |

Top speed and peak acceleration were checked against real parts on 2026-12-05 and lowered for Mid and Lab; see the vault note `Research/Cart-pendulum drive limits.md`.

Nominal geometry **(call)**: one design, with links of 0.30, 0.25 and 0.20 m from the cart outward, in light aluminium tube. The one- and two-link systems use the first one or two of these. Every trial randomizes around this design by the grade's parameter uncertainty, and link length is one of the swept parameters, because shorter links fall faster and are harder to control.

### Trajectory planner

- For a given link count, hardware grade, start and target, finds a motion that respects the force limit and the track length, or reports failure after several attempts from different initial guesses.
- Uses nominal physical parameters.
- Output: a library of reference motions (states and forces over time) per link count and grade, and a table of which transitions are possible at all.

### Classical baseline

- A standard tracking controller around each reference, handing over to a standard stabilizer at the target.
- Gets the same observations as the neural controller, so it needs its own velocity estimate from the encoders.
- Evaluated with the same trials as the neural controller.

### Neural controller

- **Sees:** a short history of encoder readings, its own recent force commands, the target configuration, and the next stretch of the reference motion. Nothing else.
- **Outputs:** a correction added to the reference force. **(call)** The builder may also try outputting the whole force and should report which works better.
- **Training:** reinforcement learning across thousands of parallel simulations, rewarded for staying close to the reference and holding the target, with hardware parameters randomized every episode. Episodes start at random points along a reference so the hard later stages get practised from the beginning.
- **Curriculum:** one link, then two, then three. Within each, randomization starts narrow and widens as success improves.
- One network per link count and hardware grade, covering all transitions for that link count.

At run time the controller needs the reference library alongside the network. See "Stretch".

### What counts as success **(call)**

- **A trial succeeds** if the system starts at rest at the source configuration, reaches the target within a time limit, and then holds every link within 5° of the target for 10 seconds, without touching either end of the track.
- **A transition is reliable** on a grade if at least 95% of 1,000 randomized trials succeed.
- **A link count is feasible** on a grade if every transition is reliable both from rest and inside chained runs. A chained run is 20 random transitions in a row, and it checks that each transition ends in a state the next one can start from. Each transition inside a chain is scored on its own against the same 95% bar. How often a whole chain completes is reported but is not a pass mark, because requiring 90% of 20-step chains to complete would quietly raise the per-transition bar to about 99.5%.

Details settled during review **(call)**:

- Each transition must end with the cart at rest near the centre of the track. *(Amended 2026-12-10: confirmed by Zach's ruling 3. Until then the trial code did not judge the cart. Both rules are now recorded for every trial.)*
- The time limit is generous, and the time actually used is reported.
- References are planned with a margin below the force and track limits. Whether a transition is possible at the full limits is reported separately.
- The 5° band applies to each link's absolute angle.
- Holds appear in the map as transitions from a configuration to itself.

### Feasibility map and report

- Per link count and grade: a grid of transition success rates for the neural and the classical controller.
- Sensitivity: starting from the Mid grade, each hardware parameter is varied alone to find the value where three-link success collapses. The question is "what is the worst hardware a working controller can still be designed for", so the controller is rebuilt at each swept value, not frozen. **(call)** Replanning and retuning the classical controller is cheap and happens at every value. The network is retrained only at the values either side of where the classical controller collapses, starting from the nearest trained network. Sweeps are capped at about one week of GPU time in total; if that is not enough, the report says which sweeps are classical only.
- *(Amended 2026-12-10, rulings 1 and 2.)* The sweeps start from identify-then-plan on Mid with the base rig of ruling 1 (links of 0.8, 0.75 and 0.2 kg, joints of 2e-4 N m), the classical tracker and the 2 s calibration: each rig is identified, the motion planned again for it and the tracker designed for it, which is the rebuild this section asks for. The clauses above about the network do not apply: stages 4 and 5 were closed on 2026-12-09 with no neural controller for three links, so the grids are for the identified classical controller only and nothing is retrained. The plan of the sweeps, with the axes and how a point is scored, is `docs/reports/stage-6/plan.md`.
- Because of the sweeps, the whole chain of plan, tune, train and evaluate must run unattended from one configuration and resume after an interruption.
- Videos of representative successes and failures, with the reference drawn as a ghost.
- A written recommendation, including the limits listed under anti-goals.

## Order of work and stop points

Each stage ends with something Zach can look at, and a decision to continue.

1. **Simulator and realism layer**, validated. Shows: a video of a free-swinging triple pendulum and passing validation checks.
2. **Planner.** Shows: which transitions are possible on each grade, and videos of the planned motions. *Stop point: if the triple pendulum's transitions are not plannable even on Lab grade, the project ends here with that answer. Before stopping, the planner reports which limit blocks each failed transition (force, top speed or track length) and how far that limit would have to move, so a guessed number in the grade table cannot end the project by itself.*
3. **Classical baseline.** Shows: the first feasibility map, classical only.
4. **Neural controller, one link then two.** *Stop point: if the two-link neural controller cannot match the classical baseline, judged by Zach from the two maps side by side, stop and report. The rig, if built, should run the classical controller.*
5. **Neural controller, three links.**
6. **Map, sensitivity sweeps and report.** *(Amended 2026-12-10: for identify-then-plan with the classical tracker; see the amendment under "Feasibility map and report".)*

## Stretch, only after the report

- A network that takes only the encoder history and the target, with no reference library, trained by imitating the reference-following controller. This is the closest thing to the "general-purpose neural controller" in the original idea.
- Four links.
- One network across link counts.

## Left to the builder

- Languages and libraries. Suggested **(call)**: Python inside WSL2; JAX for the simulator and learning so both run on the GPU; CasADi with IPOPT for the planner; PPO for the learning algorithm. If the planner and the simulator end up with separate dynamics code, a test must show they agree.
- First task: confirm the GPU works with the chosen libraries inside WSL2. The card is recent and may need the newest builds.
- Integrator, step sizes, network size, reward weights, history length, how far ahead the reference is shown.
- Rendering method for videos.
- Report format.

## Where it lives **(call)**

A new repository at `~/n-pendulum` on the Windows desktop, run from WSL2, with a project note in the vault. Nothing is created until this design is approved.
