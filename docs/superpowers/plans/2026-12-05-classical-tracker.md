# Classical Tracker Implementation Plan (stage 3a)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A classical controller that follows a planned reference using only encoder readings and holds the target, shown to succeed on three-link transitions in the simulator with hardware realism on.

**Architecture:** A subpackage `npend.control`. `model` is the controller's own one-tick model of the plant (dynamics, motor lag, force limits) with its linearization, tested to match `plant_step` exactly. `lqg` computes time-varying feedback and observer gains along a reference and steady gains at the target. `tracker` is the policy: correct the state estimate with the encoder reading, predict across the command delay, apply feedforward plus feedback. `evaluate` runs randomized trials in parallel and scores them inside the rollout, without storing trajectories.

**Tech Stack:** As stages 1 and 2 (JAX, SciPy). No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-04-pendulum-controller-design.md`, "Classical baseline" and "What counts as success". This plan covers the first half of stage 3: single transitions from rest. Chained runs and the full classical feasibility map are stage 3b, planned after this one shows what the tracker can do.

## Global Constraints

Everything in the stage 1 and stage 2 plans' Global Constraints still holds (repository path, `./dev`, git from Windows, no AI attribution, float64, coordinates, state layout, `PHYS_DT`). In addition:

- The controller receives only what a rig could give it: the encoder reading `y` at the start of each tick (cart position and relative joint angles, quantized), its own past commands, the reference library, and the grade's nominal parameters. Never the true state, true parameters, pushes or the per-trial random draws.
- The controller is designed on `nominal(n, grade)`. Trials draw `sample(key, p, hw, uncertainty(grade))` and keep the grade's default pushes, jitter, delay, motor lag and encoder resolution.
- A trial succeeds when the plant starts at rest at the start equilibrium, never fails (track end, non-finite state) and, from `SETTLE_S = 2.0` s after the reference ends, every link's absolute angle stays within `BAND = 5°` of the target for `HOLD_S = 10.0` s. The target angle of link i is the reference's last angle (start angle plus `net[i] · π`).
- A transition is reliable on a grade when at least 95% of 1,000 trials succeed.
- References come from `npend.planner.library.load(n, grade)`; only `planned` and `hold` results are tracked.
- Every function used inside a rollout is pure and works under `jax.jit` and `jax.vmap`. Gains are computed once on the host (NumPy/SciPy, float64) and passed in as arrays.
- Whole-suite runs use `./dev pytest -q -W error`. Slow tests are marked `slow`.
- The numbers in "Tunables" are starting values. Task 5 has one step where they may change, within stated bounds, and every change is reported. Outside that step, do not change a weight, noise level, success threshold or trial count to make a test pass. Report the measured numbers instead.

## Decisions made in this plan

Claude's calls, made without Zach (he asked for continuous execution).

1. **Controller form.** Time-varying LQR around the reference with a time-varying Kalman filter for the unmeasured velocities, both from the linearization along the reference; at the end of the reference the gains become the steady LQR and filter gains of the target equilibrium. This is the standard tracker the spec asks for and what the TU Wien triple-pendulum rig used.
2. **Delay.** The command delay is handled by prediction: the estimate is rolled forward across the delay with the commands already issued, and feedback acts on that prediction. The delay is modelled as a whole number of control ticks (2, 2 and 1 for hobby, mid and lab); jitter is left to the feedback.
3. **Motor lag.** The applied motor force is a state of the controller's model. The feedforward command is the planned force pre-compensated for the lag.
4. **Coulomb friction** is left out of the linearization (as `npend.dynamics.linearize` does) and kept in the estimator's nonlinear prediction. Task 3 measured what this costs: against the default joint friction (1e-3 N m on links of 20 to 80 g) no linear hold design that was tried keeps three links up, and designs that include the friction slope are worse. See decision 7.
5. **Scoring** happens inside the rollout (`rollout_reduce`), because 1,000 trials of 25,000 ticks do not fit in GPU memory as stored trajectories.
7. **Joint friction is a hardware variant.** Found in Task 3: the default joint Coulomb friction can hold the light last link about 3° off vertical by itself, the hold then hunts with an amplitude many times that, and three links fall. The default is a starting value, not a measurement; a joint on small open ball bearings with a contactless encoder has roughly 1e-5 N m (Claude's estimate from the standard bearing-friction formula, unverified). So this plan adds a low-friction variant, `joint_friction = 0.02` (2e-5 N m), plans references for it, and demonstrates three links there. The default stays in `params.py` and is reported as failing; changing it is Zach's decision.
6. **Scope.** This plan stops at single transitions. If the three-link tracker fails on `lab` after the bounded tuning step, the plan ends with a diagnosis of which realism effect breaks it.

## Tunables

```python
# npend/control/lqg.py — error scales; cost weights are 1 / scale^2
Q_CART = 0.05          # m
Q_ANGLE = 0.05         # rad
Q_CART_RATE = 0.5      # m/s
Q_ANGLE_RATE = 1.0     # rad/s
Q_FORCE = 1e3          # fraction of f_max (so the applied-force state is almost free)
R_FORCE = 0.3          # fraction of f_max
# process noise per tick, as standard deviations, scaled by sqrt(control_dt / 1e-3)
W_POS = 1e-6           # m and rad
W_CART_RATE = 0.01     # m/s
W_ANGLE_RATE = 0.05    # rad/s
W_FORCE = 0.02         # fraction of f_max
V_FLOOR = 1e-5         # m and rad, floor on the measurement standard deviation (resolution / sqrt(12))
# npend/control/evaluate.py
SETTLE_S = 2.0
HOLD_S = 10.0
BAND = math.radians(5)
TRIALS = 1000
```

## Review Focus

1. The reference ends and the hold begins. Expected: no jump in command or estimate at the hand-over; tables are indexed with `min(tick, K)`. Test in Task 3.
2. A command beyond the force limit, or cart speed past `v_max`. Expected: the controller's own model clips the same way the plant does, so the estimate stays consistent. Test in Task 1.
3. A grade whose delay is zero ticks. Expected: the predictor is a no-op and the tracker still works. Test in Task 3.
4. A trial that fails early (cart hits the track end). Expected: the plant freezes and the frozen state, even if it sits inside the band, is never counted as a success. Test in Task 4.
5. A reference whose links end a whole turn away from the canonical equilibrium angle (`net` of ±1 on a down-to-up link ends at 2π or 0). Expected: the band is measured against the reference's own final angles. Test in Task 4.

---

### Task 1: The controller's plant model and a reducing rollout

**Files:**
- Create: `src/npend/control/__init__.py` (empty), `src/npend/control/model.py`
- Modify: `src/npend/env.py`
- Test: `tests/test_control_model.py`, `tests/test_env_rollout.py`

**Interfaces:**
- Consumes: `npend.dynamics.rk4`, `npend.realism.force_limits`, `plant_step`, `PHYS_DT`, `SimConfig`, `nominal`.
- Produces, in `npend.env`:

```python
def rollout_reduce(cfg, p, hw, s0: PlantState, policy, pstate0, n_ticks: int, acc0, reduce) -> tuple[Any, PlantState, PolicyState]
# reduce(acc, t, s, ps, cmd) -> acc, called once per tick with the plant state and policy state AFTER tick t
```

Same loop as `rollout`, but nothing per tick is stored; only `acc` is carried.

- Produces, in `npend.control.model` (augmented state `z = [x, f_applied]`, shape `(2n+3,)`):

```python
def delay_ticks(cfg, hw) -> int                 # round(delay_steps / cfg.substeps), a Python int
def tick(cfg, p, hw, z, u) -> Array             # one control tick with motor target u held
def tick_free(cfg, p, hw, z, u) -> Array        # the same without force limits (for linearization)
def linearize_tick(cfg, p, hw, z, u) -> tuple[Array, Array]   # A (2n+3, 2n+3), B (2n+3,)
def measure_matrix(n: int) -> Array             # C (n+1, 2n+3): y = C z without quantization or offset
```

`tick` repeats `cfg.substeps` times, in the plant's order: clip `u` to `force_limits(hw, cart speed)`, move `f_applied` toward it by the factor `1 − exp(−PHYS_DT / tau_motor)`, then `rk4` with that force and no external torque. `u` is first clipped to `±f_max`. `linearize_tick` is `jax.jacfwd` of `tick_free` with `mu_joint` and `mu_cart` set to zero. `measure_matrix` rows are cart position, θ₁, θ₂ − θ₁, θ₃ − θ₂.

- [ ] **Step 1: Write the failing tests.**

In `tests/test_env_rollout.py`:

```python
def test_rollout_reduce_matches_rollout():
    cfg, p, hw = nominal(2, "mid"); s0 = reset(cfg, jax.random.key(1), (1, 1), angle_offset=1e-3)
    policy = lambda ps, y, t: (ps + 1, 0.1 * jnp.sin(0.01 * t))
    tr, s_end, ps_end = rollout(cfg, p, hw, s0, policy, 0, 500)
    acc0 = (jnp.zeros(()), jnp.zeros((), bool))
    red = lambda acc, t, s, ps, cmd: (jnp.maximum(acc[0], jnp.abs(s.x[1])), acc[1] | s.failed)
    acc, s2, ps2 = rollout_reduce(cfg, p, hw, s0, policy, 0, 500, acc0, red)
    assert jnp.allclose(acc[0], jnp.abs(tr.x[1:, 1]).max()) and bool(acc[1]) == bool(tr.failed.any())
    assert jnp.array_equal(s2.x, s_end.x) and ps2 == ps_end == 500
```

In `tests/test_control_model.py` (module uses the `on_cpu` fixture; `quiet(hw)` sets `push_rate = 0` and `jitter_steps = 0`):

```python
def test_delay_ticks():
    assert [delay_ticks(*nominal(3, g)[::2]) for g in ("hobby", "mid", "lab")] == [2, 2, 1]

@pytest.mark.parametrize("grade", ["hobby", "mid", "lab"])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_tick_matches_plant(n, grade):               # also Review Focus 2: commands beyond the limit are in the sequence
    cfg, p, hw = nominal(n, grade); hw = quiet(hw)._replace(track_half=jnp.array(100.0)); m = delay_ticks(cfg, hw)
    cmds = 1.5 * hw.f_max * jnp.sin(jnp.arange(400) * 0.05) * jnp.cos(jnp.arange(400) * 0.013)
    s = reset(cfg, jax.random.key(0), (0,) * n); z = jnp.concatenate([s.x, jnp.zeros(1)])
    for k in range(400):
        s, _ = plant_step(cfg, p, hw, s, cmds[k])
        z = tick(cfg, p, hw, z, cmds[k - m] if k >= m else 0.0)
        assert not s.failed
        assert jnp.allclose(z[:-1], s.x, atol=1e-10) and jnp.isclose(z[-1], s.f_applied, atol=1e-10), k

def test_speed_limit_is_in_the_model():
    cfg, p, hw = nominal(1, "hobby"); hw = quiet(hw)._replace(track_half=jnp.array(100.0))
    z = jnp.zeros(5).at[1].set(jnp.pi)
    for _ in range(1000): z = tick(cfg, p, hw, z, hw.f_max)
    assert 0.7 * hw.v_max < z[2] < hw.v_max

@pytest.mark.parametrize("config", [(1,), (0, 1), (1, 1, 1), (0, 0, 0)])
def test_linearization_matches_finite_differences(config):
    n = len(config); cfg, p, hw = nominal(n, "mid")
    z0 = jnp.concatenate([equilibrium(config), jnp.zeros(n + 2)])
    A, B = linearize_tick(cfg, p, hw, z0, 0.0)
    p0 = p._replace(mu_joint=p.mu_joint * 0, mu_cart=p.mu_cart * 0); e = 1e-6
    for i in range(2 * n + 3):
        col = (tick_free(cfg, p0, hw, z0.at[i].add(e), 0.0) - tick_free(cfg, p0, hw, z0.at[i].add(-e), 0.0)) / (2 * e)
        assert jnp.allclose(A[:, i], col, atol=1e-6)
    colB = (tick_free(cfg, p0, hw, z0, e) - tick_free(cfg, p0, hw, z0, -e)) / (2 * e)
    assert A.shape == (2 * n + 3, 2 * n + 3) and jnp.allclose(B, colB, atol=1e-6)
    unstable = int((jnp.abs(jnp.linalg.eigvals(A)) > 1 + 1e-9).sum())
    assert unstable == sum(config)

def test_measure_matrix():
    C = measure_matrix(3); z = jnp.array([0.1, 0.3, 0.5, 0.4, 9, 9, 9, 9, 7.0])
    assert C.shape == (4, 9) and jnp.allclose(C @ z, jnp.array([0.1, 0.3, 0.2, -0.1]))
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_control_model.py tests/test_env_rollout.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement** `rollout_reduce` and `src/npend/control/model.py`. `tick` uses `jax.lax.scan` over the substeps so `cfg.substeps` stays a static int.
- [ ] **Step 4: Run them again, then the whole suite.** Run: `./dev pytest -q -W error`. Expected: all pass. If `test_tick_matches_plant` fails for a grade, the delay is not a whole number of ticks in the way this plan assumes: stop and report the first tick that differs and by how much.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: controller plant model matching the simulator tick, reducing rollout"`

---

### Task 2: Feedback and observer gains

**Files:**
- Create: `src/npend/control/lqg.py`
- Test: `tests/test_control_lqg.py`

**Interfaces:**
- Consumes: `linearize_tick`, `measure_matrix`, `delay_ticks`, `nominal`, `equilibrium`.
- Produces (host-side, NumPy float64):

```python
def cost(n: int, f_max: float) -> tuple[np.ndarray, float]                          # Q (2n+3, 2n+3) diagonal, R scalar
def noise(n: int, f_max: float, control_dt: float, cart_res: float, enc_res: float) -> tuple[np.ndarray, np.ndarray]   # W (2n+3, 2n+3), V (n+1, n+1)
def steady(A, B, C, Q, R, W, V) -> tuple[np.ndarray, np.ndarray, np.ndarray]        # K (2n+3,), L (2n+3, n+1), P (2n+3, 2n+3)
def lqr_along(As, Bs, Q, R, P_end) -> np.ndarray                                   # (K, 2n+3) feedback gains, backward Riccati
def kalman_along(As, C, W, V, S0) -> np.ndarray                                    # (K+1, 2n+3, n+1) correction gains, forward Riccati
```

Conventions: the control is `u = u_ff − K · (z − z_ref)`. `steady` solves both discrete Riccati equations with `scipy.linalg.solve_discrete_are`; `K = (R + BᵀPB)⁻¹ BᵀPA`. The filter is in predict-then-correct form: with `S` the covariance of the prediction, `L = S Cᵀ (C S Cᵀ + V)⁻¹`, corrected covariance `(I − L C) S`, next prediction `A (·) Aᵀ + W`. `kalman_along` returns the gain used at each of ticks `0 … K`, starting from prediction covariance `S0`. `lqr_along` runs `P ← Q + AᵀPA − AᵀPB (R + BᵀPB)⁻¹ BᵀPA` from `P_end` backward; `K_k` uses the `P` of tick `k + 1`. `cost`: diagonal `1 / scale²` with the Tunables' scales in the order cart position, angles, cart speed, angle rates, applied force (`Q_FORCE · f_max`), and `R = 1 / (R_FORCE · f_max)²`. `noise`: `W` diagonal of squared standard deviations (`W_POS` for positions, `W_CART_RATE`, `W_ANGLE_RATE`, `W_FORCE · f_max`), each scaled by `control_dt / 1e-3`; `V` diagonal of `max(resolution / sqrt(12), V_FLOOR)²`.

- [ ] **Step 1: Write the failing tests** in `tests/test_control_lqg.py` (`on_cpu`). A helper `eq_system(n, grade, config)` returns `(A, B, C, Q, R, W, V)` as NumPy arrays from `linearize_tick` at the equilibrium and the two functions above.

```python
ALL = [(n, g, c) for n in (1, 2, 3) for g in ("hobby", "mid", "lab") for c in itertools.product((0, 1), repeat=n)]

@pytest.mark.parametrize("n, grade, config", ALL)
def test_steady_gains_stabilize(n, grade, config):
    A, B, C, Q, R, W, V = eq_system(n, grade, config)
    K, L, P = steady(A, B, C, Q, R, W, V)
    assert np.abs(np.linalg.eigvals(A - np.outer(B, K))).max() < 1
    assert np.abs(np.linalg.eigvals((np.eye(len(A)) - L @ C) @ A)).max() < 1
    assert K.shape == (2 * n + 3,) and L.shape == (2 * n + 3, n + 1) and np.allclose(P, P.T)

def test_along_a_constant_system_converges_to_steady():
    A, B, C, Q, R, W, V = eq_system(2, "mid", (1, 1)); K, L, P = steady(A, B, C, Q, R, W, V)
    Ks = lqr_along([A] * 10000, [B] * 10000, Q, R, np.zeros_like(P))   # the slowest closed-loop mode has radius 0.998
    Ls = kalman_along([A] * 10000, C, W, V, np.eye(len(A)) * 1e-2)
    assert np.allclose(Ks[0], K, rtol=1e-6) and np.allclose(Ls[-1], L, rtol=1e-6)
    assert not np.allclose(Ks[-1], K, rtol=1e-2)          # the last gains still feel P_end = 0

def test_terminal_cost_makes_the_hand_over_seamless():
    A, B, C, Q, R, W, V = eq_system(3, "lab", (1, 1, 1)); K, _, P = steady(A, B, C, Q, R, W, V)
    assert np.allclose(lqr_along([A] * 5, [B] * 5, Q, R, P), np.tile(K, (5, 1)), rtol=1e-8)

def test_cost_and_noise_values():
    Q, R = cost(1, 10.0); W, V = noise(1, 10.0, 2e-3, 2.5e-5, 2 * np.pi / 4096)
    assert np.allclose(np.diag(Q), [400, 400, 4, 1, 1e-8]) and R == pytest.approx(1 / 9)
    assert np.allclose(np.sqrt(np.diag(W)), np.array([1e-6, 1e-6, 0.01, 0.05, 0.2]) * np.sqrt(2))
    assert np.allclose(np.sqrt(np.diag(V)), [1e-5, 2 * np.pi / 4096 / np.sqrt(12)])
```

- [ ] **Step 2: Run them.** Expected: fail on import.
- [ ] **Step 3: Implement `src/npend/control/lqg.py`.**
- [ ] **Step 4: Run them again.** Expected: 45 passed. If a steady solve fails or a closed loop is unstable for some configuration, report which and its eigenvalues; do not change the Tunables here.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: feedback and observer gains along a reference"`

---

### Task 3: The tracking policy

**Files:**
- Create: `src/npend/control/tracker.py`
- Test: `tests/test_control_tracker.py`

**Interfaces:**
- Consumes: Tasks 1 and 2; `npend.planner.library.load`, `Reference`; `rollout`, `rollout_reduce`, `reset`.
- Produces:

```python
class Design(NamedTuple):         # tables for one reference followed by a hold; row K is the hold
    z_ref: Array                  # (K+1, 2n+3): reference state and applied force at the start of each tick
    u_ff: Array                   # (K+1,): feedforward motor target for each tick
    K_fb: Array                   # (K+1, 2n+3)
    L: Array                      # (K+1, 2n+3, n+1)
    n_ticks: int                  # K
    delay: int                    # command delay in ticks

class TrackState(NamedTuple):
    z: Array                      # (2n+3,) estimate of the state at the start of the coming tick, before its reading
    queue: Array                  # (max(delay, 1),) commands issued and not yet acting, oldest first

def design(n: int, grade: str, ref: Reference) -> Design
def init_state(d: Design) -> TrackState
def make_policy(n: int, grade: str, d: Design)    # -> policy(ps: TrackState, y, t) -> (TrackState, cmd)
```

`design`, with `cfg, p, hw = nominal(n, grade)`, `K` the reference's tick count and `a = 1 − (1 − α)^substeps` where `α = 1 − exp(−PHYS_DT / tau_motor)`:

- Applied-force reference at tick starts: `fa[0] = fa[K] = 0`, `fa[k] = (ref.f[k−1] + ref.f[k]) / 2` between.
- `z_ref[k] = [ref.x[k], fa[k]]` for `k = 0 … K`.
- `u_ff[k] = fa[k] + (fa[k+1] − fa[k]) / a` for `k < K`, `u_ff[K] = 0`, then clipped to `±f_max`. This is the motor target that takes the lagged force from `fa[k]` to `fa[k+1]` in one tick.
- `A_k, B_k = linearize_tick(cfg, p, hw, z_ref[k], u_ff[k])` for `k < K` (use `jax.vmap`), and `A_T, B_T` at `z_ref[K]` with zero input.
- `K_T, L_T, P_T = steady(A_T, B_T, C, Q, R, W, V)`. `K_fb[:K] = lqr_along(As, Bs, Q, R, P_T)`, `K_fb[K] = K_T`. `L[:K+1] = kalman_along(As, C, W, V, S0)` with `S0` the steady filter's prediction covariance at the start equilibrium, and row `K` then replaced by `L_T`.

`make_policy` returns a pure function. At tick `t`, with `i = min(t, K)`, `j = min(t + delay, K)` and `tick` from Task 1 on nominal parameters:

1. Correct: `z = ps.z + L[i] @ (y − C @ ps.z)`.
2. Predict across the delay: `zp = z`, then for each queued command, oldest first, `zp = tick(zp, command)`. With `delay = 0` there is nothing to do.
3. Command: `cmd = clip(u_ff[j] − K_fb[j] @ (zp − z_ref[j]), −f_max, f_max)`.
4. Advance the estimate one tick for the next call: with the oldest queued command if `delay > 0`, else with `cmd`. Push `cmd` onto the queue.

`init_state`: `z = z_ref[0]`, queue of zeros.

- [ ] **Step 1: Write the failing tests** in `tests/test_control_tracker.py` (`on_cpu`). `quiet(hw)` as before. A helper `run(n, grade, start, target, hw_edit=quiet, extra_s=3.0, d_edit=None)` loads the committed library, builds the design (optionally edited by `d_edit`), runs `rollout` on nominal parameters from `reset(cfg, key, start)` for `K + extra_s / control_dt` ticks and returns `(ref, design, trajectory)`.

```python
def test_design_tables():
    ref, d, _ = run(1, "mid", (0,), (1,), extra_s=0.0); K = d.n_ticks
    assert K == len(ref.f) and d.delay == 2
    assert d.z_ref.shape == (K + 1, 5) and d.u_ff.shape == (K + 1,) and d.K_fb.shape == (K + 1, 5) and d.L.shape == (K + 1, 5, 2)
    assert jnp.allclose(d.z_ref[:, :4], ref.x) and d.u_ff[K] == 0 and d.z_ref[K, 4] == 0
    assert jnp.abs(d.K_fb[K - 1] - d.K_fb[K]).max() < 0.05 * jnp.abs(d.K_fb[K]).max()   # Review Focus 1: no jump at the hand-over

@pytest.mark.parametrize("start, target", [((0,), (1,)), ((1,), (0,))])
def test_one_link_tracks_and_holds(start, target):
    ref, d, tr = run(1, "mid", start, target); K = d.n_ticks
    err = jnp.abs(tr.x[: K + 1, :2] - ref.x[:, :2])
    assert not tr.failed.any() and err.max() < 0.05
    assert jnp.abs(tr.x[-1000:, 1] - ref.x[-1, 1]).max() < jnp.radians(1.0) and jnp.abs(tr.x[-1000:, 0]).max() < 0.02
    assert jnp.abs(tr.cmd).max() <= nominal(1, "mid")[2].f_max

def test_feedforward_alone_does_not_hold_upright():      # feedback is doing the work
    off = lambda d: d._replace(K_fb=d.K_fb * 0)
    ref, d, tr = run(1, "mid", (0,), (1,), d_edit=off)
    assert tr.failed.any() or jnp.abs(tr.x[-1, 1] - ref.x[-1, 1]) > jnp.radians(20)

def test_zero_delay_grade_works():                       # Review Focus 3
    zero = lambda hw: quiet(hw)._replace(delay_steps=jnp.int32(0))
    ref, d, tr = run(1, "lab", (0,), (1,), hw_edit=zero)   # design built for the edited hw: delay 0
    assert d.delay == 0 and not tr.failed.any() and jnp.abs(tr.x[-1, 1] - ref.x[-1, 1]) < jnp.radians(1.0)

def test_estimate_follows_the_true_state():
    cfg, p, hw = nominal(2, "mid"); hw = quiet(hw); ref = load(2, "mid").reference((0, 0), (1, 1))
    d = design(2, "mid", ref); policy = make_policy(2, "mid", d); m = d.delay
    worst = lambda acc, t, s, ps, cmd: jnp.maximum(acc, jnp.abs(ps.z[:6] - s.x))
    acc, _, _ = rollout_reduce(cfg, p, hw, reset(cfg, jax.random.key(0), (0, 0)), policy, init_state(d),
                               d.n_ticks + 2000, jnp.zeros(6), worst)
    assert acc[:3].max() < 5e-3 and acc[3:].max() < 0.3

@pytest.mark.slow
def test_three_links_track_on_a_quiet_lab_plant():
    ref, d, tr = run(3, "lab", (0, 0, 0), (1, 1, 1))
    assert not tr.failed.any() and jnp.abs(tr.x[-1000:, 1:4] - ref.x[-1, 1:4]).max() < jnp.radians(2.0)
```

`run` takes the `hw` to design for from `hw_edit(nominal hw)`, so `design` and `make_policy` need the edited hardware: give both an optional keyword `hw=None` that replaces the nominal `hw` when set.

- [ ] **Step 2: Run them.** Expected: fail on import.
- [ ] **Step 3: Implement `src/npend/control/tracker.py`.** The policy closes over the tables as JAX arrays; the delay loop is a Python loop over a static count.
- [ ] **Step 4: Run them again, with the slow test.** Run: `./dev pytest tests/test_control_tracker.py -q` and `-m slow`. Expected: 6 passed, then 1 passed. If a tracking test fails, report the measured errors, the time of the largest error and whether the estimate or the control diverged first (from `rollout_reduce` on `ps.z − s.x`); do not change Tunables here.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: reference tracker with predictor and observer"`

---

### Task 4: Randomized trials scored inside the rollout

**Files:**
- Create: `src/npend/control/evaluate.py`
- Test: `tests/test_control_evaluate.py`

**Interfaces:**
- Consumes: `design`, `make_policy`, `init_state`, `rollout_reduce`, `sample`, `uncertainty`, `reset`, `load`.
- Produces:

```python
class TrialStats(NamedTuple):     # one entry per trial
    success: np.ndarray           # bool
    failed: np.ndarray            # bool: the plant failed (track end, non-finite state or command)
    hold_err: np.ndarray          # rad: worst link-angle error in the hold window
    settle_s: np.ndarray          # s after the reference ends until the links are inside the band for good; inf if never
    track_use: np.ndarray         # peak |cart position| / track_half

def run_trials(n: int, grade: str, start, target, trials: int = TRIALS, seed: int = 0,
               joint_friction: float = 1.0, realism: str = "full", d_edit=None) -> TrialStats
def summarize(stats: TrialStats) -> dict   # rate, n, median_settle_s, failed_track, failed_band, worst_hold_deg, max_track_use
```

`joint_friction` selects the hardware variant (Task 6): the nominal parameters are `nominal(n, grade, joint_friction=...)`, for plant and controller alike, and the references come from `variant_root(joint_friction)`.

Each trial: parameters from `sample(key_i, p, hw, uncertainty(grade))`, plant from `reset(cfg, key_i, start)`, policy from the nominal design, `K + (SETTLE_S + HOLD_S) / control_dt` ticks through `jax.vmap` of `rollout_reduce`. The reducer keeps: whether the plant ever failed; the worst link-angle error against the reference's final angles over the hold window (the last `HOLD_S`); the last tick at which a link was outside `BAND`; the peak cart excursion. `success = ~failed & (hold_err <= BAND)`. `realism` selects the trial conditions: `"full"` as above; `"nominal"` is nominal parameters with the grade's delay, lag and quantization but no pushes, jitter or encoder offset; `"ideal"` adds zero delay, a 1e-6 s motor lag and unquantized encoders (the design is then built for that hardware). `d_edit` edits the design, for tests.

- [ ] **Step 1: Write the failing tests** in `tests/test_control_evaluate.py`.

```python
def test_one_link_is_reliable_on_mid():
    for start, target in [((0,), (1,)), ((1,), (0,))]:
        s = summarize(run_trials(1, "mid", start, target, trials=200))
        assert s["rate"] >= 0.95 and s["n"] == 200 and s["median_settle_s"] < 2.0

def test_trials_are_actually_randomized():
    st = run_trials(1, "hobby", (0,), (1,), trials=64, seed=3)
    assert np.unique(np.round(st.hold_err, 9)).size > 32 and np.unique(st.track_use).size > 32

def test_weak_feedback_is_scored_as_failure():
    weak = lambda d: d._replace(K_fb=d.K_fb * 0.0)
    s = summarize(run_trials(1, "mid", (0,), (1,), trials=64, d_edit=weak))
    assert s["rate"] < 0.2 and s["failed_track"] + s["failed_band"] == 64 - round(s["rate"] * 64)

def test_frozen_failure_is_not_a_success():              # Review Focus 4
    shove = lambda d: d._replace(u_ff=d.u_ff.at[-1].set(1e9), K_fb=d.K_fb.at[-1].set(0.0))   # full force once holding
    st = run_trials(1, "mid", (1,), (0,), trials=16, realism="nominal", d_edit=shove)
    assert st.failed.all() and not st.success.any()

def test_band_is_measured_against_the_reference_end():   # Review Focus 5
    lib = load(1, "mid"); ref = lib.reference((0,), (1,))
    assert abs(ref.x[-1, 1]) > 1.0 or abs(ref.x[-1, 1]) < 1e-6      # ends at 0 or a whole turn away
    st = run_trials(1, "mid", (0,), (1,), trials=16, realism="nominal")
    assert st.success.all() and st.hold_err.max() < np.radians(1.0)

def test_realism_levels_order():
    ideal = summarize(run_trials(2, "mid", (0, 0), (1, 1), trials=32, realism="ideal", joint_friction=LOW_JOINT_FRICTION))
    assert ideal["rate"] == 1.0 and ideal["worst_hold_deg"] < 1.0

def test_default_joint_friction_defeats_two_links():      # pins the Task 3 finding
    s = summarize(run_trials(2, "mid", (0, 0), (1, 1), trials=32, realism="nominal"))
    assert s["rate"] < 0.5
```

- [ ] **Step 2: Run them.** Expected: fail on import.
- [ ] **Step 3: Implement `src/npend/control/evaluate.py`.** Jit one batched function per `(n, grade, realism, K)`.
- [ ] **Step 4: Run them again, then the whole suite.** Expected: all pass. If `test_one_link_is_reliable_on_mid` falls short, report `summarize` for `"ideal"`, `"nominal"` and `"full"` and stop.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: randomized tracker trials scored inside the rollout"`

---

### Task 5: Two and three links, tuning, and the demonstration

**Files:**
- Create: `scripts/tracker_ladder.py`, `scripts/demo_tracker.py`
- Modify: `README.md`, `tests/test_control_evaluate.py`
- Possibly modify: the Tunables in `src/npend/control/lqg.py`

**Interfaces:**
- Consumes: `run_trials`, `summarize`, `design`, `make_policy`, `rollout`, `render_mp4`, `load`.
- Produces (both scripts take `--joint-friction`, default `LOW_JOINT_FRICTION`): `scripts/tracker_ladder.py --n 3 --grade lab --start 000 --target 111 [--trials 200]`, printing one `summarize` line for each realism level: `ideal`, `nominal`, the five single-effect levels `nominal+pushes`, `nominal+spread`, `nominal+friction`, `nominal+offsets`, `nominal+jitter`, and `full`; `scripts/demo_tracker.py --n 3 --grade lab --start 000 --target 111 [--seed 0] [--out out/tracker]`, which runs one `full` trial with stored trajectory, prints whether it succeeded, and renders it with the reference (extended by the hold) as the ghost to `out/tracker/n3_lab_000_111_seed0.mp4`.

- [ ] **Step 1: Add the slow tests** to `tests/test_control_evaluate.py`:

```python
@pytest.mark.slow
@pytest.mark.parametrize("n, grade, start, target", [
    (2, "mid", (0, 0), (1, 1)), (2, "mid", (1, 1), (0, 0)),
    (3, "lab", (0, 0, 0), (1, 1, 1)), (3, "lab", (1, 1, 1), (0, 0, 0)), (3, "lab", (0, 1, 0), (1, 0, 1))])
def test_multi_link_transitions_are_reliable(n, grade, start, target):
    s = summarize(run_trials(n, grade, start, target, trials=200, joint_friction=LOW_JOINT_FRICTION))
    assert s["rate"] >= 0.95, s
```

- [ ] **Step 2: Single-effect realism levels, then the two scripts.** Task 4 measured three links on `lab` at low joint friction: 100% at `ideal` and `nominal`, 60% at `full`, every failure the cart leaving the track. To see which effect does it, `run_trials` accepts `realism="nominal+<effect>"`: the `nominal` conditions plus exactly one part of the `full` randomization, taken from the same `sample` draw and the grade's own hardware: `pushes` (the grade's `push_rate` and `push_scale`), `spread` (`m_cart`, `m`, `l`, `c`, `J` from the draw), `friction` (`b_joint`, `mu_joint`, `b_cart`, `mu_cart` from the draw), `offsets` (`enc_offset` from the draw), `jitter` (the grade's `jitter_steps`). The design is always the nominal one. Add a test that each single-effect level changes what it should and nothing else (compare the per-trial plant parameters with nominal), and that an unknown level raises `ValueError`. Then write the two scripts and run the ladder for the five cases above. Record every line in the report. The `evaluate` tests take minutes: run this test module on the CPU (`on_cpu`; small batches are faster there) and mark `slow` every test in it that takes more than about 30 s, keeping at least the one-link reliability test and the two failure-scoring tests in the default run.
- [ ] **Step 3: Tune, once, if a case is below 0.95 at `full`.** Use the ladder to see which effect breaks it, and say in the report when in the trial the failures happen (during the reference, at the hand-over, or in the hold; the reducer can record the tick of failure). Allowed changes, each recorded with before and after values and the ladder lines that justify it: any Tunable in `lqg.py` by up to a factor of 10 either way; per-grade values for the noise Tunables. Not allowed: changing `SETTLE_S`, `HOLD_S`, `BAND`, the trial conditions or the references. The one-link and stability tests of Tasks 2 to 4 must still pass afterwards (update `test_cost_and_noise_values` to the new numbers).
- [ ] **Step 4: Run the slow tests and the whole suite.** Expected: all pass. If a three-link `lab` case is still below 0.95, do not weaken the test: mark the outcome in the report with the three ladder lines per case and the failure split, and stop with status DONE_WITH_CONCERNS. That is a finding about the hardware grade or the method.
- [ ] **Step 5: Wider look.** Run the ladder (200 trials) for the three-link all-down to all-up transition on `mid` and `hobby` too, and on `lab` with `--joint-friction` 0.05, 0.1 and 1.0 (the references for those come from the nearest planned variant: 0.02 for 0.05 and 0.1, the default library for 1.0; say so in the table). These are reported, not asserted.
- [ ] **Step 6: Render demonstrations.** `./dev python scripts/demo_tracker.py --n 3 --grade lab --start 000 --target 111`, the reverse, and one on each of `mid` and `hobby`. Record which succeeded.
- [ ] **Step 7: README.** Add a "Classical tracker" section: what the controller sees and how it works in five sentences, the commands, the success definition, and a table of the measured rates (case, grade, realism level, rate, median settle time). State the limits: single transitions from rest only, 200 trials per figure, tuned on these cases.
- [ ] **Step 8: Commit.** `git add -A && git commit -m "feat: three-link tracking under hardware realism, ladder and demo"`

---

### Task 6: Joint friction as a hardware variant, and low-friction references

Run after Task 3 and before Task 4.

**Files:**
- Modify: `src/npend/params.py`, `src/npend/planner/model.py`, `src/npend/planner/batch.py`, `scripts/plan_all.py`, `scripts/render_plans.py`
- Create: `data/references_jf0.02/` (outputs of the run)
- Test: `tests/test_params.py`, `tests/test_planner_model.py`, `tests/test_planner_batch.py`, `tests/test_control_tracker.py`

**Interfaces:**
- Produces:

```python
# npend/params.py
LOW_JOINT_FRICTION = 0.02
def nominal(n, grade, length_scale=1.0, joint_friction=1.0)      # joint_friction scales the default mu_joint; must be >= 0
def variant_root(joint_friction: float = 1.0) -> str             # "data/references" for 1.0, else f"data/references_jf{joint_friction:g}"
# npend/planner/model.py
def from_nominal(n, grade, length_scale=1.0, joint_friction=1.0) -> PlanModel
# npend/planner/batch.py: plan_group and plan_all take joint_friction=1.0 and build their model from it;
# when root / run_dir are left at their defaults they become variant_root(joint_friction) and "out/plan_runs" + the same suffix
```

`scripts/plan_all.py` and `scripts/render_plans.py` take `--joint-friction` (default 1.0); the render script writes to `out/plans` plus the same suffix. Nothing about the default variant changes: `nominal(n, grade)` returns what it did, and the committed `data/references/` still loads.

- [ ] **Step 1: Write the failing tests.**

```python
# tests/test_params.py
def test_joint_friction_variant():
    assert jnp.allclose(nominal(3, "mid", joint_friction=LOW_JOINT_FRICTION)[1].mu_joint, 2e-5)
    assert jnp.allclose(nominal(3, "mid")[1].mu_joint, 1e-3) and LOW_JOINT_FRICTION == 0.02
    assert variant_root() == "data/references" and variant_root(0.02) == "data/references_jf0.02"
    with pytest.raises(ValueError): nominal(3, "mid", joint_friction=-1.0)

# tests/test_planner_model.py
def test_from_nominal_joint_friction():
    m = from_nominal(2, "lab", joint_friction=0.02)
    assert m.mu_joint == pytest.approx((2e-5, 2e-5)) and from_nominal(2, "lab").mu_joint == pytest.approx((1e-3, 1e-3))

# tests/test_planner_batch.py
def test_variant_group_is_planned_for_its_own_model(tmp_path):
    args = dict(workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    plan_group(1, "hobby", joint_friction=0.02, **args)
    low = from_nominal(1, "hobby", joint_friction=0.02)
    assert load(1, "hobby", str(tmp_path / "ref"), model=low).reference((0,), (1,)).f.shape[0] > 0
    with pytest.raises(ValueError, match="mu_joint"): load(1, "hobby", str(tmp_path / "ref"))
```

- [ ] **Step 2: Run them, implement, run them again.** Expected: the three new tests pass and nothing else changes.
- [ ] **Step 3: Commit the code.** `git add -A && git commit -m "feat: joint friction as a hardware variant"`
- [ ] **Step 4: Plan the low-friction variant, in the background.** Run: `./dev python -u scripts/plan_all.py --n 1 2 3 --joint-friction 0.02 2>&1 | tee out/plan_jf0.02.log`. About half an hour. Record every group line and the stop-point sentence. If a three-link `lab` transition is not planned, report it; do not tune.
- [ ] **Step 5: Add the three-link tracker tests** to `tests/test_control_tracker.py`, replacing the old slow test. Both use the quiet `lab` plant, all-down to all-up, reference plus 10 s; `low = nominal(3, "lab", joint_friction=LOW_JOINT_FRICTION)[1]` is passed as `p` to plant, `design` and `make_policy`, with the reference from `load(3, "lab", variant_root(LOW_JOINT_FRICTION), model=from_nominal(3, "lab", joint_friction=LOW_JOINT_FRICTION))`.

```python
@pytest.mark.slow
def test_three_links_track_and_hold_with_low_joint_friction():
    ref, d, tr = run_low(3, "lab", (0, 0, 0), (1, 1, 1), extra_s=10.0)
    hold = jnp.abs(tr.x[-20000:, 1:4] - ref.x[-1, 1:4])
    assert not tr.failed.any() and hold.max() < jnp.radians(2.0) and jnp.abs(tr.x[-20000:, 0]).max() < 0.1

@pytest.mark.slow
def test_three_links_fall_at_default_joint_friction():
    # Pins a finding of this stage, measured in Task 3. If a controller is found that holds here, update this test; do not delete it.
    ref, d, tr = run(3, "lab", (0, 0, 0), (1, 1, 1), extra_s=10.0)
    assert tr.failed.any() or jnp.abs(tr.x[-1, 1:4] - ref.x[-1, 1:4]).max() > jnp.radians(20)

def test_two_links_hold_with_low_joint_friction():
    ref, d, tr = run_low(2, "mid", (0, 0), (1, 1), extra_s=5.0)
    assert not tr.failed.any() and jnp.abs(tr.x[-2000:, 1:3] - ref.x[-1, 1:3]).max() < jnp.radians(1.0)
```

- [ ] **Step 6: Run them, the slow tests and the whole suite.** If the low-friction three-link test fails, report the measured hold errors and the time of failure and stop; do not change `LOW_JOINT_FRICTION` or the thresholds.
- [ ] **Step 7: Commit the data and tests.** `git add -A && git commit -m "feat: low-joint-friction reference libraries, three-link tracking tests"`. `data/references_jf0.02/` is committed.

---

### Task 7: A heavier last link as a hardware variant (design B)

Added on 2026-12-06 after the stage's final review, on Zach's go-ahead for the link-weight experiment. Background: `docs/reports/stage-3a/mass-study.md`. A hold-only study found that the hold's hunting depends on joint friction divided by link weight, and that ordinary joints with a weight at the end of the last link hold three links as well as the very low friction assumed so far. Design B is joint friction 0.3 (3e-4 N m) with a 0.3 kg point mass at the far end of the last link: it held within 0.7° in that study (2.4° with the friction doubled). This task plans references for it and measures the full transitions under realism.

**Files:**
- Modify: `src/npend/params.py`, `src/npend/planner/model.py`, `src/npend/planner/batch.py`, `src/npend/control/evaluate.py`, `scripts/plan_all.py`, `scripts/render_plans.py`, `scripts/tracker_ladder.py`, `scripts/demo_tracker.py`, `README.md`
- Create: `data/references_jf0.3_tip0.3/` (outputs of the run), `docs/reports/stage-3a/design-b.md`
- Test: `tests/test_params.py`, `tests/test_planner_model.py`, `tests/test_planner_batch.py`, `tests/test_control_evaluate.py`

**Interfaces:**
- Produces: a second variant parameter, `last_tip_mass` (kg, default 0.0), accepted everywhere `joint_friction` is: `nominal(n, grade, length_scale=1.0, joint_friction=1.0, last_tip_mass=0.0)`, `variant_suffix`, `variant_root`, `from_nominal`, `plan_group`, `plan_all`, `stored_libraries`, `write_feasibility`, `run_trials`, `trial_setup`, and the four scripts (`--last-tip-mass`). In `nominal`, the last link is `link_from_rod(length, last_tip_mass)` instead of `link_from_rod(length, 0.0)`; everything derived from the masses (the force limit, which is peak acceleration times total moving mass) follows. `variant_suffix(joint_friction, last_tip_mass)` appends `_tip{last_tip_mass:g}` after the friction part when the tip mass is not zero, so design B's root is `data/references_jf0.3_tip0.3`; a tip mass that `:g` does not print exactly, or a negative one, raises `ValueError`. Defaults leave every existing path, library and number unchanged. `DESIGN_B = dict(joint_friction=0.3, last_tip_mass=0.3)` in `npend/params.py`.

- [ ] **Step 1: Write the failing tests.** `tests/test_params.py`: `nominal(3, "lab", **DESIGN_B)[1]` has `m[-1] == 0.32`, `c[-1]` and `J[-1]` equal to `link_from_rod(0.20, 0.3)`'s, `mu_joint == 3e-4`, and `f_max == 50 * (2.0 + 0.08 + 0.075 + 0.32)`; `nominal(3, "lab")` is unchanged; `variant_root(**DESIGN_B) == "data/references_jf0.3_tip0.3"`, `variant_root(last_tip_mass=0.3) == "data/references_tip0.3"`, `variant_root() == "data/references"`; a negative tip mass raises. `tests/test_planner_model.py`: `from_nominal(3, "lab", **DESIGN_B)` carries the same masses. `tests/test_planner_batch.py`: a one-link `hobby` group planned with `last_tip_mass=0.3` into a temporary root loads with that variant's model and refuses the default model with a `ValueError` naming a mass field. `tests/test_control_evaluate.py`: `trial_setup` (or `run_trials` with one trial) for the default variant is unchanged by the new argument at its default.
- [ ] **Step 2: Run them, implement, run them and the fast suite.** Commit: `git add -A && git commit -m "feat: last-link tip mass as a hardware variant"`.
- [ ] **Step 3: Plan design B, in the background.** Run: `./dev python -u scripts/plan_all.py --n 1 2 3 --joint-friction 0.3 --last-tip-mass 0.3 2>&1 | tee out/plan_design_b.log`. Record every group line and the stop-point sentence. If three-link `lab` transitions are not all planned, report which and their blocking limits; do not tune.
- [ ] **Step 4: Measure.** With `scripts/tracker_ladder.py` (CPU, 200 trials, seeds 1 and 7), three links on `lab` for 000→111, 111→000 and 010→101: every realism level on seed 1, and `full` on seed 7. Then 000→111 at `full` on `mid` and `hobby`. Record every line, including the cart and link-hunt statistics. No Tunable changes: this measures the committed controller on a different rig.
- [ ] **Step 5: Demonstrate.** `scripts/demo_tracker.py` for three links `lab` 000→111 and 010→101 at design B, seed 0. Record which succeeded.
- [ ] **Step 6: Tests that pin what was measured.** Add slow tests: design B three links `lab` at `nominal` succeeds for the three transitions (one run each); and floors on seed 1 at `full`, set 5 percentage points below each measured rate (as the low-friction floors are). Do not assert 0.95 unless it was measured.
- [ ] **Step 7: Write it up.** `docs/reports/stage-3a/design-b.md`: the design (link masses, total, force limit, dead zone per link), the planning result, the full ladder with raw lines, a side-by-side with the low-friction variant's figures from the README, and what is not established. Add a short "Design B" subsection to the README's tracker section with the headline rates, trial counts and seeds, stating that the tip mass and friction values are design choices from a simulation study, not measured hardware.
- [ ] **Step 8: Fast suite, slow control tests, commit.** `git add -A && git commit -m "feat: design B (heavier last link) references and measured reliability"`.

---

### Task 8: Choose the planned motion for trackability

Added on 2026-12-06 on Zach's go-ahead for the method search. Background: `docs/reports/method-search/motion-variety.md`. For one three-link transition, 113 distinct verified motions scored from 1.5% to 100% under full realism with the same tracker; the planner's stored, lowest-effort motion scored 37%. An indicator computed from the tracker's gains, with no trials, picked a 99% motion. This task turns that into a selection step, builds a second library for the low-friction variant chosen that way, and measures every three-link `lab` transition at 1,000 trials for both libraries.

**Files:**
- Create: `src/npend/control/trackability.py`, `src/npend/planner/alternatives.py`, `scripts/plan_trackable.py`, `scripts/score_library.py`, `data/references_jf0.02_trackable/` (outputs), `docs/reports/method-search/trackable-library.md`
- Modify: `src/npend/control/evaluate.py` (a library-root override), `scripts/tracker_ladder.py`, `scripts/demo_tracker.py`, `README.md`
- Test: `tests/test_control_trackability.py`, `tests/test_planner_alternatives.py`, `tests/test_control_evaluate.py`

**Interfaces:**
- Produces:

```python
# npend/control/trackability.py
WINDOW_S = 0.25
def feedback_demand(d: Design, f_max: float) -> float
    # largest over ticks and links of abs(K_fb[k, 1 + i]) * 0.01 / f_max: the share of the force limit a 0.01 rad link error asks for
def closed_loop_window_growth(n, grade, d: Design, hw=None, p=None, window_s=WINDOW_S) -> float
    # largest, over windows of window_s along the reference, of log of the largest singular value of the product of the
    # closed-loop tick maps (A_k - B_k K_k) across the window, with the state scaled by the controller's error scales
def trackability(n, grade, ref, hw=None, p=None) -> dict      # {"feedback_demand", "closed_loop_window_growth"} from design(n, grade, ref, hw, p)

# npend/planner/alternatives.py
ALT_DURATIONS = (2.5, 4.0)
ALT_GUESSES = 3            # linear_guess, then wiggle keys 0 and 1
def alternatives(model, start, target, durations=ALT_DURATIONS, guesses=ALT_GUESSES, extended=False,
                 solve_s=None, budget_s=None) -> list[Result]
    # every distinct verified motion found: for each winding from candidates(start, target, extended), each duration and each
    # guess: solve under MARGIN, polish, check; keep polished attempts whose verdict is ok; drop a motion within 0.05 rad of a
    # kept one everywhere (keep the cheaper). Each Result has status "planned" and its own knots, net, T, verdict.
```

The definitions are the ones the study used; port them from `.superpowers/sdd/motion_variety/predict.py` and `gen.py` / `dedup.py` (throwaway scripts on this machine, not in the repository) and say in the module docstrings where they came from.

`scripts/plan_trackable.py --n 3 --grades lab --joint-friction 0.02 [--last-tip-mass 0] [--only IDS] [--workers 6]`: for each transition of the group (holds are copied from the variant's existing library), compute `alternatives`, add the variant's existing stored motion as a candidate, score every candidate with `trackability`, and store the candidate with the smallest `closed_loop_window_growth` (ties broken by smaller `feedback_demand`). Results go to `variant_root(...) + "_trackable"` through `library.save` with the variant's own model, so `library.load(n, grade, root, model=...)` reads it. One transition per worker process, at most 6 workers, resumable per transition from run files under `out/plan_runs_trackable.../`; a JSON next to the library records, per transition, every candidate's net, T, guess, cost and the two indicator values, and which was chosen. `run_trials`, `trial_setup` and the two tracker scripts take `library_root=None` / `--library-root` to read references from a given root instead of the variant's default.

`scripts/score_library.py --n 3 --grade lab --joint-friction 0.02 [--library-root ROOT] --trials 1000 --seed 1 [--workers 6] --out FILE`: every non-hold transition of the library at `full`, one `summarize` line each, written to FILE (JSON lines) and resumable.

- [ ] **Step 1: Tests first.** `tests/test_control_trackability.py`: for the committed low-friction three-link `lab` 010→101 reference, `feedback_demand` is 0.948 within 0.002 (the figure recorded in `docs/reports/stage-3a/task-5-report.md` and the study); both indicators are finite and positive for a one-link `mid` reference; `closed_loop_window_growth` of a `hold` reference is at most that of the same grade's swing-up; scaling `K_fb` up scales `feedback_demand` by the same factor. `tests/test_planner_alternatives.py`: for one link on `mid`, 0→1, `alternatives` returns at least two motions, all with `verdict.ok`, pairwise more than 0.05 rad apart somewhere, sorted or not as you document; with `durations=(2.0,)` and `guesses=1` it returns at least one. `tests/test_control_evaluate.py`: `run_trials` with `library_root` pointing at a temporary copy of a library gives the same result as without it.
- [ ] **Step 2: Implement, run the tests and the fast suite.** Commit: `git add -A && git commit -m "feat: trackability indicators and alternative motions for a transition"`.
- [ ] **Step 3: Build the trackable library, in the background.** `./dev python -u scripts/plan_trackable.py --n 3 --grades lab --joint-friction 0.02 --workers 6 2>&1 | tee out/plan_trackable.log`. Expect two to three hours. Record how many candidates each transition had and how often the stored motion was the one chosen.
- [x] **Step 4: Score both libraries.** `score_library.py` for the low-friction three-link `lab` library and for the trackable one: 1,000 trials, seed 1, then seed 7. Record every line.
- [x] **Step 5: Report.** `docs/reports/method-search/trackable-library.md`: per transition, the stored motion's rate and the chosen motion's rate on both seeds, side by side, with the indicator values and durations; how many of the 56 transitions reach 95% in each library on each seed; the transitions that got worse; the cart and link-hunt statistics; what is not established (one variant, one grade, the indicator chosen after seeing one transition's data, the tracker tuned on three cases, the success rule not judging the cart). A short README subsection with the headline counts and a pointer.
- [x] **Step 6: Tests that pin the result.** Slow tests: the trackable library loads with the variant's model and every stored motion passes `check`; for three transitions of your choice that improved by more than 20 points, a floor five points under the measured 200-trial rate on seed 1.
- [x] **Step 7: Fast suite, slow control tests, commit.** `git add -A && git commit -m "feat: trackable reference library for three links, scored at 1,000 trials"`.

Done 2026-12-07, with changes recorded in `docs/reports/rulings.md` (rulings 18 to 25): the indicator-chosen library reached 95% on only 19 of 56 transitions, so the work went on to trial selection, a damping-estimating tracker, a tighter hold and routes; the scored result is `scripts/score_routes.py` on seeds 1 and 11 (56 of 56), the stored library was not scored at 1,000 trials, and the pinned floors are those of `tests/test_selected_library.py`.

---

## After this plan

Stage 3a is done when a three-link transition has been tracked and held under full realism on at least one grade, with the measured rates in the README and a video Zach can watch, or when the ladder shows which realism effect prevents it. Stage 3b follows: chained runs across windings, the full classical feasibility map at 1,000 trials per transition, and the sensitivity hooks the later stages need.
