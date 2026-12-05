# Simulator and Hardware Realism Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and validate the simulator of an n-link pendulum on a cart (n = 1 to 3), with the hardware realism layer, so that later stages can plan, control and train against it.

**Architecture:** A Python package `npend` of pure JAX functions. `dynamics` holds the rigid-body equations in closed form, checked against an independent autodiff Lagrangian. `realism` wraps the dynamics in a motor, delay, encoder and disturbance model stepped at the control rate. `env` runs batched rollouts on the GPU. `render` turns a rollout into a video.

**Tech Stack:** WSL2 Ubuntu 26.04, uv, Python 3.13, JAX 0.12 with the `cuda13` extra, pytest, matplotlib, imageio-ffmpeg.

**Spec:** `docs/superpowers/specs/2026-12-04-pendulum-controller-design.md`. This plan covers stage 1 of the spec's "Order of work" only. Stages 2 to 6 each get their own plan, written at the stop point before them, because each depends on what the previous stage finds.

## Global Constraints

- Repository: `C:\Users\zachd\n-pendulum`, which is `/mnt/c/Users/zachd/n-pendulum` inside WSL. One checkout only.
- Git commands run from Windows. Python runs inside WSL. A `Run:` line of the form `./dev <args>` means `wsl -d Ubuntu -e bash -lc "cd /mnt/c/Users/zachd/n-pendulum && bash dev <args>"`.
- The virtual environment lives at `~/.venvs/n-pendulum` inside WSL, never under `/mnt/c`.
- Commit messages carry no `Co-authored-by` trailer and no AI attribution. Nothing is pushed.
- All arithmetic is float64. `import npend` enables JAX x64.
- Every function in `dynamics`, `realism` and `env` is pure and works under `jax.jit` and `jax.vmap`.
- Link count n is 1, 2 or 3.
- Coordinates: `q = [x, θ_1 … θ_n]`. `x` is cart position in metres, zero at track centre. `θ_i` is the absolute angle of link i from upright in radians, positive toward +x. A link's far joint is at `(l sin θ, l cos θ)` from its near joint, y up.
- State: `x = concat(q, q̇)`, shape `(2n+2,)`.
- Equation of motion: `M(q) q̈ + bias(q, q̇) = [f_cart, 0, …] + friction(q̇) + tau_ext`.
- Physics step `PHYS_DT = 2.5e-4` s, RK4, inputs held constant across a step. Gravity `G = 9.81`.
- A controller may receive only encoder readings: cart position and relative joint angles, quantized. Never velocities, true state or true parameters.
- The numbers in `GRADES` and the friction and push defaults are starting points from the spec. Do not tune them in this plan.

## Review Focus

1. A controller returns NaN or a force far beyond the limit. Expected: the force is clipped, a NaN marks the trial failed, and the state never becomes non-finite. Test in Task 6.
2. A link spins through several full turns. Expected: the encoder reading keeps counting with no jump at ±π. Test in Task 5.
3. A one-link system. Expected: the whole stack runs with arrays of length one. Test in Task 7.
4. Randomized parameters at the edge of their range. Expected: mass, inertia and friction stay positive and the centre of mass stays within the link. Test in Task 2.
5. A delay of zero, and a delay longer than the buffer. Expected: zero applies the force in the same tick, and an over-long delay is clipped to the buffer length without error. Test in Task 6.

---

### Task 1: Repository and GPU environment

**Files:**
- Create: `pyproject.toml`, `dev`, `.gitignore`, `.gitattributes`, `README.md`, `src/npend/__init__.py`, `tests/test_env.py`
- Create: `docs/superpowers/specs/` and `docs/superpowers/plans/`, holding copies of the spec and this plan

**Interfaces:**
- Produces: the `./dev` runner; package `npend` importable with x64 on.

- [ ] **Step 1: Create the repository.** `git init C:\Users\zachd\n-pendulum`. Copy the spec and this plan into it at the same relative paths. `.gitattributes` is `* text=auto eol=lf`. `.gitignore` covers `out/`, `__pycache__/`, `.pytest_cache/`, `*.egg-info/`.

- [ ] **Step 2: Install uv inside WSL.** WSL has Python 3.14.4 and git but no uv. Installing it means downloading and running the official installer from astral.sh. Ask Zach before running it. Verify with `wsl -d Ubuntu -e bash -lc "uv --version"`.

- [ ] **Step 3: Write `pyproject.toml` and `dev`.** Project `n-pendulum`, package `npend` under `src/`, `requires-python = ">=3.13,<3.14"`. Dependencies: `jax[cuda13]`, `matplotlib`, `imageio-ffmpeg`. Dev dependency: `pytest`. `dev` is:

```bash
#!/usr/bin/env bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/n-pendulum"
exec uv run "$@"
```

- [ ] **Step 4: Write the failing test** in `tests/test_env.py`:

```python
def test_x64_enabled():
    import npend, jax.numpy as jnp
    assert jnp.ones(1).dtype == jnp.float64

def test_gpu_visible():
    import jax
    assert jax.devices()[0].platform == "gpu"
```

- [ ] **Step 5: Run it.** Run: `./dev pytest tests/test_env.py -q`. Expected: `test_x64_enabled` fails.

- [ ] **Step 6: Make `src/npend/__init__.py` enable x64** with `jax.config.update("jax_enable_x64", True)`.

- [ ] **Step 7: Run it again.** Expected: 2 passed. JAX lists NVIDIA on WSL2 as experimental and needs driver 580 or newer for CUDA 13 (this machine has 621.14). If `test_gpu_visible` fails, stop and tell Zach what `jax.devices()` and `nvidia-smi` print inside WSL. Do not switch to CPU without his say.

- [ ] **Step 8: Create the vault project note.** Run `git -C "$HOME/Documents/Obsidian Vault" pull`. The pull failed at session start with `fatal: Cannot rebase onto multiple branches.` If it still fails, tell Zach and skip this step. Otherwise read `Meta/Agent protocol.md` and create `Projects/n-pendulum.md` in its format with `repo: ~/n-pendulum` and `updated_by: claude`.

- [ ] **Step 9: Commit.** `git add -A && git commit -m "chore: set up repository and GPU environment"`

---

### Task 2: Physical parameters and hardware grades

**Files:**
- Create: `src/npend/params.py`
- Test: `tests/test_params.py`

**Interfaces:**
- Produces:

```python
PHYS_DT = 2.5e-4; G = 9.81; D_MAX = 64; PUSH_STEPS = 80
LINK_LENGTHS = (0.30, 0.25, 0.20); ROD_DENSITY = 0.1; TIP_MASS = 0.05

class PhysParams(NamedTuple):
    m_cart: Array    # ()
    m: Array         # (n,) link mass, kg
    l: Array         # (n,) joint-to-joint length, m
    c: Array         # (n,) near joint to centre of mass, m
    J: Array         # (n,) inertia about centre of mass, kg m^2
    b_joint: Array   # (n,) viscous, N m s/rad
    mu_joint: Array  # (n,) Coulomb, N m
    b_cart: Array    # () viscous, N s/m
    mu_cart: Array   # () Coulomb, N

class HardwareParams(NamedTuple):
    f_max: Array        # () N
    v_max: Array        # () m/s
    tau_motor: Array    # () s
    track_half: Array   # () m
    cart_res: Array     # () m per count
    enc_res: Array      # () rad per count
    enc_offset: Array   # (n,) rad
    delay_steps: Array  # () int32, physics steps
    jitter_steps: Array # () int32, physics steps
    push_rate: Array    # () pushes per second
    push_scale: Array   # () fraction of reference load

class SimConfig(NamedTuple):   # static, hashable
    n: int
    substeps: int              # physics steps per control tick
    control_dt: float

def link_from_rod(length: float, tip_mass: float) -> tuple[float, float, float]  # (m, c, J)
def nominal(n: int, grade: str, length_scale: float = 1.0) -> tuple[SimConfig, PhysParams, HardwareParams]
def sample(key: Array, p: PhysParams, hw: HardwareParams, frac: float) -> tuple[PhysParams, HardwareParams]
```

`GRADES` values:

| | `hobby` | `mid` | `lab` |
|---|---|---|---|
| track length, m | 1.0 | 1.5 | 2.0 |
| peak acceleration, m/s² | 20 | 50 | 100 |
| top speed, m/s | 2 | 4 | 6 |
| cart mass, kg | 0.5 | 1.0 | 2.0 |
| encoder bits | 12 | 16 | 20 |
| control rate, Hz | 500 | 1000 | 2000 |
| delay, s | 4e-3 | 2e-3 | 5e-4 |
| parameter uncertainty | 0.10 | 0.05 | 0.02 |
| motor lag, s | 5e-3 | 2e-3 | 1e-3 |
| cart resolution, m | 2.5e-5 | 1.5e-6 | 1e-6 |
| jitter, s | 5e-4 | 2.5e-4 | 0 |

Mid and Lab drive limits were changed in stage 2; `src/npend/params.py` is current.

Rules for `nominal`: link i is a uniform rod of `LINK_LENGTHS[i] * length_scale` at `ROD_DENSITY` kg/m, with a point mass `TIP_MASS` at its far end unless it is the last link. `f_max = peak acceleration × (m_cart + Σ m)`. `track_half` is half the track length. `enc_res = 2π / 2^bits`. `delay_steps`, `jitter_steps` and `substeps` are the times divided by `PHYS_DT`. Defaults for every grade: `b_joint = 1e-4`, `mu_joint = 1e-3`, `b_cart = 1.0`, `mu_cart = 0.5`, `enc_offset = 0`, `push_rate = 0.5`, `push_scale = 0.05`. `n` outside 1 to 3 or an unknown grade raises `ValueError`.

Rules for `sample`: `m_cart`, `m`, `l`, `c`, `J` are each multiplied elementwise by a uniform draw in `[1 − frac, 1 + frac]`, then `c` is clipped to at most `l`. Every friction value is multiplied by a uniform draw in `[0.5, 2.0]`. `enc_offset` is uniform in ±8.7e-4 rad. Nothing else changes.

- [ ] **Step 1: Write the failing tests** in `tests/test_params.py`:

```python
def test_nominal_three_link_mid():
    cfg, p, hw = nominal(3, "mid")
    assert cfg == SimConfig(n=3, substeps=4, control_dt=1e-3)
    assert jnp.allclose(p.m, jnp.array([0.08, 0.075, 0.02]))
    assert jnp.allclose(p.c, jnp.array([0.24375, 0.2083333, 0.10]), atol=1e-6)
    assert jnp.allclose(p.J, jnp.array([6.469e-4, 3.906e-4, 6.667e-5]), rtol=1e-3)
    assert jnp.isclose(hw.f_max, 58.75) and jnp.isclose(hw.track_half, 0.75)
    assert jnp.isclose(hw.enc_res, 2 * jnp.pi / 65536)
    assert int(hw.delay_steps) == 8 and int(hw.jitter_steps) == 1

def test_grade_timing():
    assert nominal(3, "hobby")[0].substeps == 8 and int(nominal(3, "hobby")[2].delay_steps) == 16
    assert nominal(3, "lab")[0].substeps == 2 and int(nominal(3, "lab")[2].delay_steps) == 2

def test_last_link_has_no_tip_mass():
    assert jnp.isclose(nominal(1, "mid")[1].m[0], 0.03)
    assert jnp.isclose(nominal(1, "mid")[1].c[0], 0.15)

def test_length_scale():
    assert jnp.allclose(nominal(3, "mid", 0.5)[1].l, jnp.array([0.15, 0.125, 0.10]))

def test_bad_arguments():
    with pytest.raises(ValueError): nominal(4, "mid")
    with pytest.raises(ValueError): nominal(3, "pro")

def test_sample_stays_physical():          # Review Focus 4
    _, p, hw = nominal(3, "hobby")
    ps, hs = jax.vmap(lambda k: sample(k, p, hw, 0.10))(jax.random.split(jax.random.key(0), 1000))
    for field in ps: assert (field > 0).all()
    assert (ps.c <= ps.l).all()
    assert (jnp.abs(ps.m / p.m - 1) <= 0.10 + 1e-12).all() and ps.m.std() > 0
    assert (ps.b_joint >= 0.5 * p.b_joint).all() and (ps.b_joint <= 2.0 * p.b_joint).all()
    assert (jnp.abs(hs.enc_offset) <= 8.7e-4).all() and (hs.f_max == hw.f_max).all()
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_params.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement `src/npend/params.py`** to the interface and rules above.
- [ ] **Step 4: Run them again.** Expected: 6 passed.
- [ ] **Step 5: Commit.** `git commit -am "feat: physical parameters and hardware grades"` after `git add -A`.

---

### Task 3: Equations of motion

**Files:**
- Create: `src/npend/dynamics.py`, `tests/ref.py`, `tests/conftest.py`
- Test: `tests/test_dynamics.py`

**Interfaces:**
- Consumes: `PhysParams`, `G`, `nominal` from Task 2.
- Produces:

```python
def com_positions(p, q) -> Array                 # (n, 2) centre of mass of each link
def kinetic(p, q, qd) -> Array                   # ()
def potential(p, q) -> Array                     # ()
def mass_matrix(p, q) -> Array                   # (n+1, n+1)
def bias(p, q, qd) -> Array                      # (n+1,)
def xdot(p, x, f_cart, tau_ext) -> Array         # (2n+2,), friction NOT yet included
def rk4(p, x, f_cart, tau_ext, dt) -> Array      # (2n+2,)
```

`tests/ref.py` produces `lagrangian_qdd(p, q, qd, Q) -> Array`: accelerations from the Euler-Lagrange equations of `kinetic − potential`, built with `jax.grad` and `jax.jacfwd`. It must not call `mass_matrix` or `bias`. `tests/conftest.py` produces `rand_state(n, seed) -> (q, qd)` with angles uniform in ±π and velocities uniform in ±3.

- [ ] **Step 1: Write the failing tests** in `tests/test_dynamics.py`:

```python
@pytest.mark.parametrize("n", [1, 2, 3])
def test_mass_matrix_matches_kinetic_hessian(n):
    _, p, _ = nominal(n, "mid"); q, qd = rand_state(n, 0)
    assert jnp.allclose(mass_matrix(p, q), jax.hessian(kinetic, 2)(p, q, qd), atol=1e-12)

@pytest.mark.parametrize("n", [1, 2, 3])
def test_matches_lagrangian(n):
    _, p, _ = nominal(n, "mid")
    for seed in range(20):
        q, qd = rand_state(n, seed); Q = jnp.zeros(n + 1).at[0].set(3.0)
        got = xdot(p, jnp.concatenate([q, qd]), 3.0, jnp.zeros(n + 1))[n + 1:]
        assert jnp.allclose(got, lagrangian_qdd(p, q, qd, Q), atol=1e-9)

def test_one_link_textbook():
    M, m, l, th, thd, u = 1.0, 0.1, 0.5, 0.7, -1.3, 2.0
    p = nominal(1, "mid")[1]._replace(m_cart=jnp.array(M), m=jnp.array([m]), l=jnp.array([l]),
                                      c=jnp.array([l]), J=jnp.array([0.0]))
    xdd = (u + m * jnp.sin(th) * (l * thd**2 - G * jnp.cos(th))) / (M + m * jnp.sin(th)**2)
    thdd = (G * jnp.sin(th) - jnp.cos(th) * xdd) / l
    got = xdot(p, jnp.array([0.2, th, 0.4, thd]), u, jnp.zeros(2))
    assert jnp.allclose(got, jnp.array([0.4, thd, xdd, thdd]), atol=1e-12)

def test_energy_conserved():
    _, p, _ = nominal(3, "mid"); q, qd = rand_state(3, 1)
    # scan rk4 for 40_000 steps of PHYS_DT (10 s) with zero force; E = kinetic + potential
    scale = potential(p, jnp.zeros(4)) - potential(p, jnp.array([0, jnp.pi, jnp.pi, jnp.pi]))
    assert jnp.abs(E - E[0]).max() < 1e-6 * scale

def test_outputs_are_float64():
    _, p, _ = nominal(2, "mid"); q, qd = rand_state(2, 0)
    assert xdot(p, jnp.concatenate([q, qd]), 0.0, jnp.zeros(3)).dtype == jnp.float64
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_dynamics.py -q`. Expected: fail on import.

- [ ] **Step 3: Implement `src/npend/dynamics.py`.** `com_positions`, `kinetic` and `potential` come straight from the geometry in Global Constraints (`kinetic` from the velocity of each centre of mass, plus `½ J θ̇²`, plus the cart). `mass_matrix` and `bias` use the closed form below, so the same equations can be ported to the planner in stage 2. Indices i, j run over links 1 to n; index 0 is the cart.

```
a_i   = m_i c_i + l_i * sum(m_k for k > i)
M[0,0] = m_cart + sum(m)
M[0,i] = M[i,0] = a_i cos θ_i
M[i,i] = J_i + m_i c_i² + l_i² * sum(m_k for k > i)
M[i,j] = M[j,i] = l_i a_j cos(θ_i − θ_j)                     for i < j
bias[0] = − sum(a_i sin θ_i θ̇_i²)
bias[i] = sum over j ≠ i of l_min(i,j) a_max(i,j) sin(θ_i − θ_j) θ̇_j²  −  a_i G sin θ_i
```

`xdot` solves `M q̈ = [f_cart, 0…] + tau_ext − bias`.

- [ ] **Step 4: Run them again.** Expected: 9 passed.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: equations of motion checked against a Lagrangian reference"`

---

### Task 4: Friction, equilibria and linearization

**Files:**
- Modify: `src/npend/dynamics.py`
- Test: `tests/test_equilibria.py`

**Interfaces:**
- Consumes: Task 3's functions.
- Produces:

```python
COULOMB_EPS_JOINT = 1e-2   # rad/s
COULOMB_EPS_CART = 1e-3    # m/s
def friction(p, qd) -> Array                       # (n+1,) generalized friction force
def equilibrium(config: tuple[int, ...]) -> Array  # (n+1,), 1 = link up (θ = 0), 0 = down (θ = π), cart at 0
def linearize(p, config) -> tuple[Array, Array]    # A (2n+2, 2n+2), B (2n+2,), Coulomb terms excluded
```

`xdot` now includes `friction`. Joint i's torque is `τ_i = −(b_i φ̇_i + μ_i tanh(φ̇_i / COULOMB_EPS_JOINT))`, where `φ̇_1 = θ̇_1` and `φ̇_i = θ̇_i − θ̇_{i−1}`. The generalized force on `θ_i` is `τ_i − τ_{i+1}`. The cart gets `−(b_cart ẋ + μ_cart tanh(ẋ / COULOMB_EPS_CART))`.

- [ ] **Step 1: Write the failing tests** in `tests/test_equilibria.py`:

```python
ALL = [c for n in (1, 2, 3) for c in itertools.product((0, 1), repeat=n)]

@pytest.mark.parametrize("config", ALL)
def test_equilibria_are_fixed_points(config):
    n = len(config); _, p, _ = nominal(n, "mid")
    x = jnp.concatenate([equilibrium(config), jnp.zeros(n + 1)])
    assert jnp.allclose(xdot(p, x, 0.0, jnp.zeros(n + 1)), 0, atol=1e-12)

@pytest.mark.parametrize("config", ALL)
def test_unstable_mode_count(config):
    _, p, _ = nominal(len(config), "mid")
    p = p._replace(b_joint=p.b_joint * 0, b_cart=p.b_cart * 0)
    A, _ = linearize(p, config)
    assert int((jnp.linalg.eigvals(A).real > 1e-6).sum()) == sum(config)

@pytest.mark.parametrize("config", ALL)
def test_linearization_matches_reference(config):
    # A's lower-left and lower-right blocks equal jax.jacfwd of ref.lagrangian_qdd
    # (with Q = viscous friction only) wrt q and qd at the equilibrium, atol 1e-7

def test_upright_pole_point_mass():
    M, m, l = 1.0, 0.1, 0.5   # same point-mass params as test_one_link_textbook, friction zero
    A, _ = linearize(p, (1,))
    assert jnp.isclose(jnp.linalg.eigvals(A).real.max(), jnp.sqrt(G * (M + m) / (M * l)), rtol=1e-9)

def test_joint_friction_acts_on_relative_velocity():
    _, p, _ = nominal(3, "mid"); w = 2.0
    f = friction(p, jnp.array([0.0, w, w, w]))
    tau1 = -(p.b_joint[0] * w + p.mu_joint[0] * jnp.tanh(w / COULOMB_EPS_JOINT))
    assert jnp.allclose(f, jnp.array([0.0, tau1, 0.0, 0.0]), atol=1e-12)

def test_friction_dissipates():
    # n=3, zero force, 5 s from rand_state(3, 2): energy never rises by more than 1e-9 between steps
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_equilibria.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement** `friction`, `equilibrium` and `linearize`, and add `friction` to `xdot`. `linearize` uses `jax.jacfwd` of `xdot` with `mu_joint` and `mu_cart` set to zero.
- [ ] **Step 4: Run the whole suite.** Run: `./dev pytest -q`. Expected: all pass. `xdot` now includes friction, so `test_matches_lagrangian`, `test_one_link_textbook` and `test_energy_conserved` from Task 3 must zero every friction parameter. Update them in this step.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: friction, equilibria and linearization"`

---

### Task 5: Motor limits and encoders

**Files:**
- Create: `src/npend/realism.py`
- Test: `tests/test_sensors.py`

**Interfaces:**
- Consumes: `HardwareParams`.
- Produces:

```python
def force_limits(hw, v) -> tuple[Array, Array]   # (lo, hi) available force at cart speed v
def observe(hw, x) -> Array                      # (n+1,) quantized [cart position, relative joint angles]
```

`hi = f_max · clip(1 − max(v, 0)/v_max, 0, 1)` and `lo = −f_max · clip(1 − max(−v, 0)/v_max, 0, 1)`: force that speeds the cart up falls off linearly to zero at top speed, and braking force is always full. `observe` returns `round(x_cart / cart_res) · cart_res` and, for each joint, `round((φ_i + enc_offset_i) / enc_res) · enc_res`, with `φ_1 = θ_1` and `φ_i = θ_i − θ_{i−1}`. Angles are never wrapped.

- [ ] **Step 1: Write the failing tests** in `tests/test_sensors.py`:

```python
def test_force_limits():
    _, _, hw = nominal(3, "mid"); F = hw.f_max
    assert force_limits(hw, 0.0) == (-F, F)
    assert jnp.allclose(jnp.array(force_limits(hw, 2.0)), jnp.array([-F, F / 2]))
    assert jnp.allclose(jnp.array(force_limits(hw, -2.0)), jnp.array([-F / 2, F]))
    assert force_limits(hw, 5.0)[1] == 0 and force_limits(hw, -5.0)[0] == 0

def test_observe_is_relative_and_quantized():
    _, _, hw = nominal(3, "hobby")
    y = observe(hw, jnp.array([0.1234567, 0.3, 0.5, 0.4, 9.0, 9.0, 9.0, 9.0]))
    assert y.shape == (4,)
    assert jnp.allclose(y, jnp.array([0.1234567, 0.3, 0.2, -0.1]), atol=hw.enc_res / 2 + 1e-12)
    counts = y[1:] / hw.enc_res
    assert jnp.allclose(counts, jnp.round(counts), atol=1e-9)
    assert jnp.isclose(y[0] / hw.cart_res, jnp.round(y[0] / hw.cart_res), atol=1e-9)

def test_observe_ignores_velocity():
    _, _, hw = nominal(2, "mid"); base = jnp.array([0.0, 0.3, 0.1, 0.0, 0.0, 0.0])
    assert (observe(hw, base) == observe(hw, base.at[3:].set(7.0))).all()

def test_encoder_does_not_wrap():           # Review Focus 2
    _, _, hw = nominal(1, "mid")
    y = observe(hw, jnp.array([0.0, 7 * jnp.pi + 0.1, 0.0, 0.0]))
    assert jnp.isclose(y[1], 7 * jnp.pi + 0.1, atol=hw.enc_res)

def test_encoder_offset():
    _, _, hw = nominal(1, "mid"); hw = hw._replace(enc_offset=jnp.array([0.01]))
    assert jnp.isclose(observe(hw, jnp.zeros(4))[1], 0.01, atol=hw.enc_res)
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_sensors.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement** `force_limits` and `observe` in `src/npend/realism.py`.
- [ ] **Step 4: Run them again.** Expected: 5 passed.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: motor force limits and encoder model"`

---

### Task 6: Plant step with delay, lag, pushes and failure

**Files:**
- Modify: `src/npend/realism.py`
- Test: `tests/test_plant.py`

**Interfaces:**
- Consumes: `rk4`, `force_limits`, `observe`, `SimConfig`, `D_MAX`, `PUSH_STEPS`, `PHYS_DT`.
- Produces:

```python
class PlantState(NamedTuple):
    x: Array          # (2n+2,) true state
    f_applied: Array  # () force the motor is applying now
    cmd_buf: Array    # (D_MAX,) commanded force per past physics step, newest first
    push: Array       # (n+1,) generalized push being applied
    push_left: Array  # () int32, physics steps left in the current push
    failed: Array     # () bool, sticky
    key: Array

def plant_init(cfg: SimConfig, x0: Array, key: Array) -> PlantState
def plant_step(cfg: SimConfig, p, hw, s: PlantState, cmd: Array) -> tuple[PlantState, Array]  # (state, y)
```

`plant_step` advances one control tick:

1. A non-finite `cmd` sets `failed` and is replaced by 0. `cmd` is clipped to `±f_max`.
2. One delay is drawn for the tick: `d = clip(delay_steps + randint(−jitter_steps, jitter_steps), 0, D_MAX − 1)`.
3. For each of `cfg.substeps` physics steps: push `cmd` onto the front of `cmd_buf`; the motor target is `cmd_buf[d]` clipped to `force_limits(hw, ẋ)`; `f_applied` moves toward the target by the factor `1 − exp(−PHYS_DT / tau_motor)`; the push is updated; `rk4` advances the state with `f_applied` and the push.
4. Push update: if no push is active, one starts with probability `push_rate · PHYS_DT`. It picks one of the n+1 coordinates uniformly, lasts `PUSH_STEPS` steps, and has magnitude uniform in ±`push_scale` times a reference load: `f_max` for the cart, `m_i G c_i` for link i.
5. After the tick, `failed` is set if `|x_cart| > track_half` or the state is non-finite.
6. Once `failed` is set, `x` stays at its last finite in-track value, `f_applied` is 0, and `failed` stays set.
7. Returns `observe(hw, x)` for the new state.

- [ ] **Step 1: Write the failing tests** in `tests/test_plant.py`. `quiet(hw)` is a local helper returning `hw` with `push_rate = 0` and `jitter_steps = 0`. `still(n)` is the all-down equilibrium at rest. Unless a test says otherwise, `cfg, p, hw = nominal(3, "mid")` and `s = plant_init(cfg, still(3), jax.random.key(0))`.

```python
def test_delay_holds_force_back():
    cfg, p, hw = nominal(3, "mid"); hw = quiet(hw)._replace(tau_motor=jnp.array(1e-9))
    s = plant_init(cfg, still(3), jax.random.key(0))
    s, _ = plant_step(cfg, p, hw, s, 5.0); s, _ = plant_step(cfg, p, hw, s, 5.0)
    assert s.f_applied == 0.0            # 8 physics steps done, delay is 8
    s, _ = plant_step(cfg, p, hw, s, 5.0)
    assert jnp.isclose(s.f_applied, 5.0)

def test_zero_delay_applies_in_same_tick():           # Review Focus 5
    hw0 = quiet(hw)._replace(tau_motor=jnp.array(1e-9), delay_steps=jnp.int32(0))
    assert jnp.isclose(plant_step(cfg, p, hw0, s, 5.0)[0].f_applied, 5.0)

def test_overlong_delay_is_clipped():                 # Review Focus 5
    hw9 = quiet(hw)._replace(delay_steps=jnp.int32(10_000))
    s2, y = plant_step(cfg, p, hw9, s, 5.0)
    assert jnp.isfinite(s2.x).all() and not s2.failed

def test_motor_lag():
    hw0 = quiet(nominal(3, "hobby")[2])._replace(delay_steps=jnp.int32(0))
    # 5 ticks (10 ms) of cmd = 0.05 * f_max from rest:
    assert jnp.isclose(s.f_applied, 0.05 * hw0.f_max * (1 - jnp.exp(-0.010 / 5e-3)), rtol=1e-6)

def test_track_end_is_a_sticky_failure():
    # cmd = f_max every tick for 2 s on "hobby": failed becomes True;
    # 100 more ticks with cmd = 0: failed stays True, x is unchanged and |x[0]| <= track_half + 0.01

def test_nan_command_fails_safely():                  # Review Focus 1
    s2, y = plant_step(cfg, p, quiet(hw), s, jnp.nan)
    assert s2.failed and jnp.isfinite(s2.x).all() and jnp.isfinite(y).all()

def test_huge_command_is_clipped():                   # Review Focus 1
    hw0 = quiet(hw)._replace(tau_motor=jnp.array(1e-9), delay_steps=jnp.int32(0))
    assert plant_step(cfg, p, hw0, s, 1e9)[0].f_applied <= hw0.f_max

def test_no_pushes_means_deterministic():
    # two different keys, quiet(hw), 200 ticks of zero cmd from still(3): identical x

def test_pushes_disturb():
    # hw with push_rate = 50, 2000 ticks of zero cmd from still(3): max |x − still(3)| > 1e-4 and not failed
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_plant.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement** `PlantState`, `plant_init` and `plant_step`. Use `jax.lax.scan` over the substeps so `cfg.substeps` stays a static Python int.
- [ ] **Step 4: Run them again.** Expected: 9 passed.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: plant step with delay, motor lag, pushes and failure handling"`

---

### Task 7: Batched rollouts and throughput

**Files:**
- Create: `src/npend/env.py`, `scripts/bench.py`
- Test: `tests/test_env_rollout.py`

**Interfaces:**
- Consumes: `plant_init`, `plant_step`, `observe`, `equilibrium`, `sample`.
- Produces:

```python
class Trajectory(NamedTuple):
    x: Array          # (T+1, 2n+2) true state, including the start
    y: Array          # (T+1, n+1) encoder readings, including the start
    cmd: Array        # (T,)
    f_applied: Array  # (T,)
    failed: Array     # (T,) bool

# policy(pstate, y, tick) -> (pstate, cmd).  y is the reading at the start of the tick.
def reset(cfg, key, config: tuple[int, ...], cart_x: float = 0.0) -> PlantState
def rollout(cfg, p, hw, s0: PlantState, policy, pstate0, n_ticks: int) -> tuple[Trajectory, PlantState, PolicyState]
def batch_rollout(cfg, p_b, hw_b, s0_b, policy, pstate0, n_ticks: int, batched_pstate: bool = False) -> tuple[Trajectory, PlantState, PolicyState]  # leading batch axis on p_b, hw_b, s0_b and on the result
```

`ZERO_POLICY = lambda ps, y, t: (ps, 0.0)` is exported for tests and scripts.

- [ ] **Step 1: Write the failing tests** in `tests/test_env_rollout.py`:

```python
def test_hangs_still_at_rest():
    cfg, p, hw = nominal(3, "mid"); hw = hw._replace(push_rate=jnp.array(0.0))
    tr, _, _ = rollout(cfg, p, hw, reset(cfg, jax.random.key(0), (0, 0, 0)), ZERO_POLICY, None, 2000)
    assert jnp.abs(tr.x - tr.x[0]).max() < 1e-9 and not tr.failed.any()
    assert tr.x.shape == (2001, 8) and tr.y.shape == (2001, 4) and tr.cmd.shape == (2000,)

def test_falls_from_upright():
    # start at equilibrium (1, 1, 1) with 1e-3 rad added to θ_1, 3000 ticks, zero policy:
    assert jnp.abs(tr.x[:, 1]).max() > 1.0

def test_policy_sees_only_encoders():
    # a policy that returns cmd = jnp.sum(y) * 0 and asserts y.shape == (n + 1,) at trace time

def test_one_link_runs():                             # Review Focus 3
    cfg, p, hw = nominal(1, "hobby")
    tr, _, _ = rollout(cfg, p, hw, reset(cfg, jax.random.key(0), (1,)), ZERO_POLICY, None, 500)
    assert tr.x.shape == (501, 4) and jnp.isfinite(tr.x).all()

def test_batch_rollout_randomized():
    cfg, p, hw = nominal(3, "mid"); keys = jax.random.split(jax.random.key(0), 256)
    p_b, hw_b = jax.vmap(lambda k: sample(k, p, hw, 0.05))(keys)
    s0_b = jax.vmap(lambda k: reset(cfg, k, (1, 1, 1)))(keys)
    tr, _, _ = jax.jit(lambda: batch_rollout(cfg, p_b, hw_b, s0_b, ZERO_POLICY, None, 500))()
    assert tr.x.shape == (256, 501, 8) and tr.x[:, -1].std(axis=0).max() > 0
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_env_rollout.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement `src/npend/env.py`** with `jax.lax.scan` over ticks and `jax.vmap` for the batch.
- [ ] **Step 4: Run the whole suite.** Run: `./dev pytest -q`. Expected: all pass.
- [ ] **Step 5: Write `scripts/bench.py`.** It runs 4,096 three-link `mid` environments with sampled parameters for 1,000 ticks under `ZERO_POLICY`, calls the jitted function twice, times the second call, and prints one line: `device=<name> envs=4096 control_steps_per_s=<number>`.
- [ ] **Step 6: Run it.** Run: `./dev python scripts/bench.py`. Expected: a GPU device name and at least 200,000 control steps per second. If it is lower, record the number in `README.md` and report it. Do not optimize in this plan.
- [ ] **Step 7: Commit.** `git add -A && git commit -m "feat: batched rollouts and throughput benchmark"`

---

### Task 8: Rendering and the free-swing demo

**Files:**
- Create: `src/npend/render.py`, `scripts/demo_freeswing.py`
- Modify: `README.md`
- Test: `tests/test_render.py`

**Interfaces:**
- Consumes: `Trajectory`, `PhysParams`, `rollout`, `plant_init`.
- Produces:

```python
def render_mp4(p, x: Array, path: str, control_dt: float, track_half: float,
               fps: int = 60, ghost: Array | None = None) -> None
```

`x` is `(T+1, 2n+2)`. The video shows the track with its end stops, the cart and the links, at real-time speed, resampled to `fps`. `ghost`, when given, is a second state array of the same shape drawn faintly behind. Matplotlib's ffmpeg path is set from `imageio_ffmpeg.get_ffmpeg_exe()`, because WSL has no system ffmpeg.

- [ ] **Step 1: Write the failing tests** in `tests/test_render.py`:

```python
def test_render_writes_a_playable_video(tmp_path):
    # 1 s zero-policy rollout of nominal(3, "mid") from (1, 1, 1) with 1e-3 rad offset
    out = tmp_path / "a.mp4"
    render_mp4(p, tr.x, str(out), cfg.control_dt, float(hw.track_half))
    frames, secs = imageio_ffmpeg.count_frames_and_secs(str(out))
    assert 55 <= frames <= 65 and 0.9 <= secs <= 1.1

def test_render_with_ghost(tmp_path):
    render_mp4(p, tr.x, str(tmp_path / "b.mp4"), cfg.control_dt, float(hw.track_half), ghost=tr.x)
    assert (tmp_path / "b.mp4").stat().st_size > 10_000
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_render.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement `src/npend/render.py`** with matplotlib's `FuncAnimation` and `FFMpegWriter`, using the `Agg` backend.
- [ ] **Step 4: Run them again.** Expected: 2 passed.
- [ ] **Step 5: Write `scripts/demo_freeswing.py`** with arguments `--n` (default 3), `--grade` (default `hobby`), `--seconds` (default 10) and `--out` (default `out/freeswing_n3.mp4`). It starts every link upright with 0.01 rad added to each angle, runs `ZERO_POLICY`, and renders the result.
- [ ] **Step 6: Run it.** Run: `./dev python scripts/demo_freeswing.py`. Expected: `out/freeswing_n3.mp4` exists and `count_frames_and_secs` reports about 10 s. Send the file to Zach.
- [ ] **Step 7: Write `README.md`**: what the project is, the `./dev` convention, how to run the tests, the benchmark and the demo, the benchmark number from Task 7, and the coordinate conventions from Global Constraints.
- [ ] **Step 8: Run the whole suite.** Run: `./dev pytest -q`. Expected: all pass.
- [ ] **Step 9: Commit and update the vault.** `git add -A && git commit -m "feat: rendering and free-swing demo"`. Then update `Projects/n-pendulum.md` (Now: stage 1 done; Next: stage 2 planner plan) and prepend one line to `Projects/Handoff log.md`, unless the vault pull is still failing.

---

## After this plan

Stage 1 is done when the suite passes, the benchmark has run on the GPU, and Zach has seen the free-swing video. The next plan covers stage 2, the trajectory planner, and starts by checking the grade table's top speed and peak acceleration against real parts, as the spec requires.
