# Trajectory Planner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For every link count (1, 2, 3), hardware grade, start equilibrium and target equilibrium, produce a reference motion that respects the force, speed and track limits with a margin, or a report of which limit blocks it and by how much; then decide the spec's first stop point.

**Architecture:** A subpackage `npend.planner`. `model` ports the closed-form dynamics to CasADi and is tested against `npend.dynamics.xdot`. `nlp` solves one direct-collocation problem with IPOPT. `verify` replays a solution through the JAX simulator. `search` tries windings, durations and initial guesses for one transition and probes the limits when it fails. `library` stores the results and writes the feasibility table. `batch` runs every transition in parallel worker processes and resumes after an interruption.

**Tech Stack:** As stage 1 (WSL2 Ubuntu, uv, Python 3.13, JAX, pytest), plus CasADi 3.8 with its bundled IPOPT, and SciPy for interpolation.

**Spec:** `docs/superpowers/specs/2026-12-04-pendulum-controller-design.md`. This plan covers stage 2 of "Order of work". Research behind the grade change: vault note `Research/Cart-pendulum drive limits.md`.

## Global Constraints

Everything in the stage 1 plan's Global Constraints still holds (repository path, `./dev`, git from Windows, no AI attribution, float64, coordinates, state layout, `PHYS_DT`, encoders only). In addition:

- Whole-suite runs use `./dev pytest -q -W error`. If CasADi itself emits a warning, filter that one warning by message in `pyproject.toml`; never drop `-W error`.
- The planner uses nominal parameters only: `nominal(n, grade)`, no randomization.
- Grade drive limits, approved by Zach on 2026-12-05: hobby 20 m/s² and 2 m/s, mid 30 m/s² and 3 m/s, lab 50 m/s² and 5 m/s. Nothing else in `GRADES` changes.
- Every reference starts and ends with the cart at `x = 0`, every velocity zero and zero force, so references chain.
- Planning margins, as fractions of the grade's limits: force 0.8, top speed 0.8, track half-length 0.7.
- Equilibria are named by `config` tuples as in `npend.dynamics.equilibrium` (1 = up, θ = 0; 0 = down, θ = π). A transition is `(start, target, net)`, where `net[i]` is the whole number of half-turns link i makes: its angle goes from `equilibrium(start)` to that plus `net[i] · π`. `net[i]` is odd exactly when link i changes between up and down.
- Worker processes must not touch the GPU. Modules `npend.planner.model`, `nlp` and `seeds` import numpy, scipy and casadi only, never `jax` or another `npend` module at import time. `search` calls `verify.check`, which runs JAX, so anything that starts worker processes (`batch.plan_group`) sets `JAX_PLATFORMS=cpu` and `OMP_NUM_THREADS=1` in `os.environ` while it creates the pool, so the workers inherit them, and restores the previous values afterwards.
- A solver failure, time-out or non-finite result is data, not an exception: it is recorded and the search moves on.
- The numbers in "Tunables" below are starting values. Task 5 has one step where they may be adjusted, and every change is reported. Outside that step, do not loosen a margin, tolerance or budget to make a transition pass. Report it as not planned.
- Long runs (Task 8) go in the background.

## Decisions made in this plan

These are Claude's calls, for Zach to check while reading.

1. **Friction in the planner.** Same viscous plus Coulomb model as the simulator, in two stages. The search solve smooths the `tanh` over 0.5 rad/s at the joints and 0.05 m/s at the cart on a 0.02 s grid, which is easy to solve from a poor guess. Every solution it finds is then polished: solved again from itself with the simulator's own widths (0.01 and 0.001) on a 0.01 s grid, and only the polished solution is verified and stored. Measured during Task 4 on one link: the wide widths alone leave a 0.1 s replay error of 8e-3 rad, the polished solution under 1e-3 rad, and a plan made with 10% too much force or a 30% wrong mass about 2e-2 rad. `friction` and `xdot` in `npend.dynamics` gain optional width arguments so the agreement test runs both models at the same setting.
2. **Windings.** A target is a `config`; the planner chooses `net`. By default a link that changes state may turn either way and a link that keeps its state must end where it began. Mirror images are searched once, because the system is left-right symmetric. If that fails, links that keep their state may also make a full turn. The library records `net`, and `shift_to` moves a reference by whole turns so it starts where the previous one ended.
3. **Duration.** Fixed-duration solves on a ladder of durations, shortest first. The reference used is one ladder step slower than the fastest one found, when that also solves, so it does not sit at the edge of the limits. Both durations are reported.
4. **Verification.** Two numbers from replaying the force sequence open loop through the idealized simulator (RK4 at `PHYS_DT`, simulator friction widths, no lag, delay, noise or pushes, nominal parameters). The pass mark is the error after 0.1 s windows restarted from the reference. The error of one replay from start to finish is reported but is not a pass mark: near an upright target any open-loop error grows exponentially (roughly e^(12 t) for these links), so a full replay of a correct three-link reference still drifts off.
5. **Storage.** Solutions are kept at their collocation knots in `data/references/`, committed, and resampled to the grade's control rate on load.
6. **"Not found" is not "impossible".** IPOPT is a local solver. A failed transition is reported with the smallest relaxation of each limit that was found to make it solvable, which is an upper bound on what is needed.

## Tunables

```python
# npend/planner/model.py
PLAN_EPS_JOINT = 0.5      # rad/s
PLAN_EPS_CART = 0.05      # m/s
SIM_EPS_JOINT = 1e-2      # the simulator's own widths, used by the polish; a test pins them
SIM_EPS_CART = 1e-3       # to npend.dynamics.COULOMB_EPS_JOINT and COULOMB_EPS_CART
# npend/planner/nlp.py
H_TARGET = 0.02           # s between knots
POLISH_H = 0.01           # s between knots in the polish
W_RATE = 1e-3             # s^2, weight on force rate
VIOLATION_TOL = 1e-6
# npend/planner/verify.py
WINDOW_S = 0.1
WINDOW_TOL_ANGLE = 2e-3   # rad
WINDOW_TOL_CART = 1e-3    # m
DIVERGE_ANGLE = math.radians(5)
USE_SLACK = 1.02          # limits may be exceeded between knots by 2% of the margin
# npend/planner/search.py
T_LADDER = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)   # s; all multiples of every control period
T_START = {1: 1.0, 2: 1.5, 3: 2.0}
SOLVE_S = {1: 10.0, 2: 30.0, 3: 90.0}                  # wall-clock limit per solve
BUDGET_S = {1: 120.0, 2: 600.0, 3: 1800.0}             # wall-clock budget per transition
HOLD_S = 1.0
MAX_ROUNDS = 4            # initial guesses tried per winding and duration
```

## Review Focus

1. A transition whose start equals its target. Expected: a one-second zero-force reference at that equilibrium, with no solver call. Test in Task 5.
2. The solver times out, diverges or is handed a non-finite guess. Expected: an `Attempt` with `ok = False` and a status string; nothing raises and nothing is stored as a reference. Test in Task 3.
3. A solution that meets every limit at the knots but exceeds one between them. Expected: limit use is measured on the control-rate reference, and a reference over `USE_SLACK` times the margin fails verification. Test in Task 4.
4. A planning run is interrupted, or one worker crashes. Expected: a rerun does not solve finished transitions again, and a crash marks that one transition `error` with its message while the rest complete. Test in Task 7.
5. Two references in a chain disagree about a down link's angle (π from one, −π from the other). Expected: `shift_to` moves the second reference by whole turns so it starts exactly where the first ended. Test in Task 6.

---

### Task 1: Carry-over fixes and the approved grade change

**Files:**
- Modify: `src/npend/checks.py`, `src/npend/params.py`
- Modify: `tests/test_checks.py`, `tests/test_params.py`, `tests/test_sensors.py`
- Modify: `docs/superpowers/specs/2026-12-04-pendulum-controller-design.md`, `docs/superpowers/plans/2026-12-04-simulator-and-realism.md`

**Interfaces:**
- Produces: `GRADES["mid"]` with `accel=30.0, v_max=3.0`; `GRADES["lab"]` with `accel=50.0, v_max=5.0`; `validate` raising `ValueError` matching `"jitter"` for a negative `jitter_steps`.

- [ ] **Step 1: Write the failing tests.**

In `tests/test_checks.py`:

```python
def test_negative_jitter_is_rejected():
    cfg, p, hw = nominal(3, "mid")
    with pytest.raises(ValueError, match="jitter"):
        validate(cfg, p, hw._replace(jitter_steps=jnp.int32(-1)), uncertainty("mid"))
```

In `tests/test_params.py`, add the test below and change the expected `f_max` in `test_nominal_three_link_mid` from `58.75` to `35.25`:

```python
def test_grade_drive_limits():
    assert (GRADES["hobby"]["accel"], GRADES["hobby"]["v_max"]) == (20.0, 2.0)
    assert (GRADES["mid"]["accel"], GRADES["mid"]["v_max"]) == (30.0, 3.0)
    assert (GRADES["lab"]["accel"], GRADES["lab"]["v_max"]) == (50.0, 5.0)
    assert jnp.isclose(nominal(3, "lab")[2].f_max, 108.75)
```

In `tests/test_sensors.py::test_force_limits`, the mid top speed is now 3 m/s, so at ±2 m/s the limits are `[-F, F / 3]` and `[-F / 3, F]`. The checks at ±5 m/s stay.

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_checks.py tests/test_params.py tests/test_sensors.py -q`. Expected: the two new tests and the two edited ones fail.
- [ ] **Step 3: Implement.** Edit the two `GRADES` rows. In `validate`, reject `jitter < 0` with `f"jitter_steps must be >= 0, got {jitter}"`, next to the negative-delay check.
- [ ] **Step 4: Run the whole suite.** Run: `./dev pytest -q -W error`. Expected: 137 passed. If any other test fails because of the new limits, stop and report which, with its output; do not edit it to pass.
- [ ] **Step 5: Fix the documents.** In the spec's "Hardware grades" table set peak acceleration to 20, 30, 50 and top speed to 2, 3, 5, and replace the sentence under the table with: "Top speed and peak acceleration were checked against real parts on 2026-12-05 and lowered for Mid and Lab; see the vault note `Research/Cart-pendulum drive limits.md`." In the stage 1 plan, Task 7's interface block: `rollout` and `batch_rollout` return `tuple[Trajectory, PlantState, PolicyState]`, `batch_rollout` takes `batched_pstate: bool = False`, and the three test snippets unpack `tr, _, _ = ...`. Under that plan's `GRADES` table add: "Mid and Lab drive limits were changed in stage 2; `src/npend/params.py` is current."
- [ ] **Step 6: Commit.** `git add -A && git commit -m "fix: reject negative jitter; lower mid and lab drive limits to match real parts"`

---

### Task 2: Planner model and the dynamics agreement test

**Files:**
- Modify: `pyproject.toml` (add `casadi` and `scipy` to dependencies; register the `slow` marker and `addopts = "-m 'not slow'"`), `src/npend/dynamics.py`
- Create: `src/npend/planner/__init__.py` (empty), `src/npend/planner/model.py`
- Test: `tests/test_planner_model.py`

**Interfaces:**
- Consumes: `nominal`, `PhysParams`, `npend.dynamics.xdot`, `friction`, `COULOMB_EPS_JOINT`, `COULOMB_EPS_CART`.
- Produces, in `npend.dynamics` (defaults keep today's behaviour):

```python
def friction(p, qd, eps_joint=COULOMB_EPS_JOINT, eps_cart=COULOMB_EPS_CART) -> Array
def xdot(p, x, f_cart, tau_ext, eps_joint=COULOMB_EPS_JOINT, eps_cart=COULOMB_EPS_CART) -> Array
```

- Produces, in `npend.planner.model`:

```python
@dataclass(frozen=True)
class PlanModel:                 # plain Python floats and tuples; picklable
    n: int
    grade: str
    m_cart: float
    m: tuple[float, ...]; l: tuple[float, ...]; c: tuple[float, ...]; J: tuple[float, ...]
    b_joint: tuple[float, ...]; mu_joint: tuple[float, ...]
    b_cart: float; mu_cart: float
    f_max: float; v_max: float; track_half: float
    control_dt: float
    eps_joint: float = PLAN_EPS_JOINT
    eps_cart: float = PLAN_EPS_CART

def from_nominal(n: int, grade: str, length_scale: float = 1.0) -> PlanModel   # imports npend.params inside the function
def xdot_fn(model: PlanModel) -> casadi.Function   # (x: (2n+2,), f: scalar newtons) -> xdot: (2n+2,)
```

`xdot_fn` builds `mass_matrix`, `bias` and `friction` symbolically from the closed form in the stage 1 plan's Task 3 and Task 4, with `casadi.solve` for the accelerations and `casadi.tanh(v / eps)` for the Coulomb terms. No external torque.

- [ ] **Step 1: Add the dependencies.** Edit `pyproject.toml`. Run: `./dev python -c "import casadi, scipy; print(casadi.__version__)"`. Expected: `3.8.x`.

- [ ] **Step 2: Write the failing tests** in `tests/test_planner_model.py`. All use the `on_cpu` fixture.

```python
WIDTHS = [(PLAN_EPS_JOINT, PLAN_EPS_CART), (COULOMB_EPS_JOINT, COULOMB_EPS_CART)]

@pytest.mark.parametrize("ej, ec", WIDTHS)
@pytest.mark.parametrize("grade", ["hobby", "mid", "lab"])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_matches_simulator(n, grade, ej, ec):
    _, p, hw = nominal(n, grade)
    fn = xdot_fn(dataclasses.replace(from_nominal(n, grade), eps_joint=ej, eps_cart=ec))
    rng = np.random.default_rng(n)
    for i in range(200):
        q = rng.uniform(-2 * np.pi, 2 * np.pi, n + 1)
        scale = 10.0 ** rng.uniform(-4, 0)          # velocities from deep inside the tanh to far outside
        qd = scale * rng.uniform(-1, 1, n + 1) * np.array([float(hw.v_max)] + [20.0] * n)
        f = rng.uniform(-1, 1) * float(hw.f_max)
        x = np.concatenate([q, qd])
        want = np.asarray(xdot(p, jnp.asarray(x), f, jnp.zeros(n + 1), ej, ec))
        got = np.asarray(fn(x, f)).ravel()
        assert np.allclose(got, want, rtol=1e-9, atol=1e-9), i

def test_width_argument_matters_only_at_low_speed():
    _, p, _ = nominal(2, "mid"); tau = jnp.zeros(3)
    fast = jnp.array([0.0, 0.3, 2.0, 1.0, 9.0, -9.0]); slow = fast.at[3:].set(jnp.array([0.02, 0.2, -0.2]))
    assert jnp.allclose(xdot(p, fast, 1.0, tau), xdot(p, fast, 1.0, tau, PLAN_EPS_JOINT, PLAN_EPS_CART), atol=1e-6)
    assert not jnp.allclose(xdot(p, slow, 1.0, tau), xdot(p, slow, 1.0, tau, PLAN_EPS_JOINT, PLAN_EPS_CART), atol=1e-3)

def test_plan_model_is_plain_and_picklable():
    m = from_nominal(3, "lab")
    assert pickle.loads(pickle.dumps(m)) == m
    assert all(type(v) in (int, float, str, tuple) for v in dataclasses.asdict(m).values())
    assert m.f_max == pytest.approx(108.75) and m.control_dt == 5e-4 and m.track_half == 1.0

@pytest.mark.parametrize("config", [c for n in (1, 2, 3) for c in itertools.product((0, 1), repeat=n)])
def test_equilibria_are_fixed_points(config):
    n = len(config); fn = xdot_fn(from_nominal(n, "mid"))
    x = np.concatenate([np.asarray(equilibrium(config)), np.zeros(n + 1)])
    assert np.abs(np.asarray(fn(x, 0.0))).max() < 1e-12
```

- [ ] **Step 3: Run them.** Run: `./dev pytest tests/test_planner_model.py -q`. Expected: fail on import.
- [ ] **Step 4: Implement** the two width arguments in `npend.dynamics` and `npend/planner/model.py`.
- [ ] **Step 5: Run the whole suite.** Run: `./dev pytest -q -W error`. Expected: all pass (137 plus this file's 34).
- [ ] **Step 6: Commit.** `git add -A && git commit -m "feat: planner model in CasADi, checked against the simulator dynamics"`

---

### Task 3: One collocation solve

**Files:**
- Create: `src/npend/planner/nlp.py`
- Test: `tests/test_planner_nlp.py`

**Interfaces:**
- Consumes: `PlanModel`, `xdot_fn`.
- Produces:

```python
class Limits(NamedTuple):        # fractions of the grade's force limit, top speed and track half-length
    force: float
    speed: float
    track: float

MARGIN = Limits(0.8, 0.8, 0.7)
FULL = Limits(1.0, 1.0, 1.0)

@dataclass(frozen=True)
class Knots:
    t: np.ndarray                # (N+1,) seconds from 0 to T
    x: np.ndarray                # (N+1, 2n+2)
    f: np.ndarray                # (N+1,) newtons, linear between knots
    xd: np.ndarray | None = None # (N+1, 2n+2) state derivative at the knots; set by solve

@dataclass(frozen=True)
class Attempt:
    ok: bool                     # solver reported success, violation <= VIOLATION_TOL, everything finite
    status: str                  # IPOPT return status, or "Invalid_Guess"
    violation: float             # largest constraint violation at the returned point
    cost: float
    iters: int
    seconds: float
    knots: Knots                 # the returned point, feasible or not
    scales: Limits               # limits the returned point was solved under

def endpoints(start: tuple[int, ...], target: tuple[int, ...], net: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]
def linear_guess(q0: np.ndarray, qT: np.ndarray, T: float, h: float = H_TARGET) -> Knots
def solve(model: PlanModel, q0, qT, T: float, guess: Knots, scales: Limits = MARGIN,
          free: frozenset[str] = frozenset(), time_limit: float = 60.0, h: float = H_TARGET) -> Attempt
```

`endpoints` returns `(q0, qT)`, each `(n+1,)` with the cart at 0, and raises `ValueError` if a `net[i]` has the wrong parity or the lengths differ.

`solve` is Hermite-Simpson collocation in compressed form on `N = ceil(T / h)` equal intervals. Unknowns: the state at each knot and `u = f / f_max` at each knot. Force is linear between knots, so the midpoint force is the mean of its neighbours. With `g_k = xdot(x_k, f_k)` and `d = T / N`:

```
x_mid  = (x_k + x_k+1) / 2 + d / 8 * (g_k - g_k+1)
defect = x_k+1 - x_k - d / 6 * (g_k + 4 * xdot(x_mid, f_mid) + g_k+1) = 0
```

Boundary: `x_0 = [q0, 0]`, `x_N = [qT, 0]`, `u_0 = u_N = 0`. At every knot, with `F = scales.force`, `V = scales.speed * v_max`, `X = scales.track * track_half` and cart speed `v`:

```
|cart position| <= X        |v| <= V        |u| <= F
u <= F * (1 - v / V)        u >= -F * (1 + v / V)
|theta_i| <= 8 pi           |theta_i rate| <= 100 rad/s
```

The two sloped lines are the simulator's `force_limits` restricted to `|v| <= V`. Cost: the trapezoid sum of `u²` over time plus `W_RATE` times the sum of `((u_k+1 - u_k) / d)² · d`.

`free` names the limits that become unknowns: any of `"force"`, `"speed"`, `"track"`, or `"all"` alone. A freed limit's fraction is bounded to `[0.05, 20]` and starts at its value in `scales`; `"all"` frees one factor `k` in `[0.05, 20]` multiplying all three of `scales`. With anything free the cost is the sum of the freed fractions (or `k`) plus `1e-3` times the cost above, and `Attempt.scales` carries the solved values.

The guess is resampled to the problem's grid by linear interpolation in time. A guess with a non-finite value returns at once with `ok = False`, `status = "Invalid_Guess"`. IPOPT options: `max_iter 3000`, `max_wall_time time_limit`, `tol 1e-8`, `acceptable_tol 1e-6`, `acceptable_iter 10`, `mu_strategy adaptive`, `print_level 0`, with CasADi's `expand` on. `ok` requires return status `Solve_Succeeded` or `Solved_To_Acceptable_Level`.

- [ ] **Step 1: Write the failing tests** in `tests/test_planner_nlp.py`.

```python
def swing_up(grade="mid", T=2.0, **kw):
    m = from_nominal(1, grade); q0, qT = endpoints((0,), (1,), (1,))
    return m, solve(m, q0, qT, T, linear_guess(q0, qT, T), time_limit=20.0, **kw)

def test_endpoints():
    q0, qT = endpoints((0, 1), (1, 1), (1, 0))
    assert np.allclose(q0, [0, np.pi, 0]) and np.allclose(qT, [0, 2 * np.pi, 0])
    q0, qT = endpoints((0,), (1,), (-1,))
    assert np.allclose(qT, [0, 0])
    with pytest.raises(ValueError): endpoints((0, 1), (1, 1), (0, 0))   # link 1 flips: net must be odd
    with pytest.raises(ValueError): endpoints((0, 1), (1, 1), (1, 1))   # link 2 stays: net must be even
    with pytest.raises(ValueError): endpoints((0, 1), (1,), (1,))

def test_one_link_swing_up_respects_everything():
    m, a = swing_up()
    k = a.knots; v = k.x[:, 2]; u = k.f / m.f_max; V = 0.8 * m.v_max
    assert a.ok and a.violation <= 1e-6 and a.scales == MARGIN
    assert np.allclose(k.x[0], [0, np.pi, 0, 0], atol=1e-8) and np.allclose(k.x[-1], [0, 2 * np.pi, 0, 0], atol=1e-8)
    assert k.f[0] == pytest.approx(0, abs=1e-8) and k.f[-1] == pytest.approx(0, abs=1e-8)
    assert np.abs(k.x[:, 0]).max() <= 0.7 * m.track_half + 1e-6 and np.abs(v).max() <= V + 1e-6
    assert (u <= 0.8 * (1 - v / V) + 1e-6).all() and (u >= -0.8 * (1 + v / V) - 1e-6).all()
    assert k.t[-1] == pytest.approx(2.0) and len(k.t) == 101 and k.xd.shape == k.x.shape

def test_failure_is_data_not_an_exception():                       # Review Focus 2
    m, a = swing_up("hobby", T=0.3)                                # too fast for the hobby limits
    assert not a.ok and a.status and a.violation > 1e-3 and a.seconds < 25
    q0, qT = endpoints((0,), (1,), (1,)); bad = linear_guess(q0, qT, 2.0)
    bad = dataclasses.replace(bad, x=bad.x * np.nan)
    b = solve(m, q0, qT, 2.0, bad)
    assert not b.ok and b.status == "Invalid_Guess"

def test_freed_force_limit_finds_what_is_needed():
    wide = swing_up("hobby", T=1.5, free=frozenset({"force"}))[1]
    tight = swing_up("hobby", T=1.5, free=frozenset({"force"}), scales=Limits(0.8, 0.8, 0.3))[1]
    assert wide.ok and tight.ok
    assert 0.05 < wide.scales.force < tight.scales.force           # less track needs more force
    assert np.abs(tight.knots.f).max() <= tight.scales.force * from_nominal(1, "hobby").f_max * (1 + 1e-6)
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_planner_nlp.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement `src/npend/planner/nlp.py`.** Call `casadi.nlpsol` directly, read the outcome from `solver.stats()`, and wrap the call so a CasADi exception becomes an `Attempt` with `ok = False`.
- [ ] **Step 4: Run them again.** Expected: 4 passed. If `test_one_link_swing_up_respects_everything` does not converge, stop and report the IPOPT status and iteration count. Do not change the limits or the tolerance.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: direct collocation solve for one transition"`

---

### Task 4: Verification against the simulator

**Files:**
- Create: `src/npend/planner/verify.py`
- Modify: `src/npend/planner/model.py` (add `SIM_EPS_JOINT`, `SIM_EPS_CART`), `src/npend/planner/nlp.py` (add `POLISH_H`, `polish`), `tests/test_planner_model.py`, `tests/test_planner_nlp.py`
- Test: `tests/test_planner_verify.py`

**Interfaces:**
- Consumes: `Knots`, `Limits`, `MARGIN`, `PlanModel`; `nominal`, `npend.dynamics.rk4`, `PHYS_DT`.
- Produces:

```python
def resample(knots: Knots, control_dt: float) -> tuple[np.ndarray, np.ndarray]   # x_ref (K+1, 2n+2), f_ref (K,)
def replay(p, x0, f_ref, substeps: int) -> Array                                 # (K+1, 2n+2)

@dataclass(frozen=True)
class Verdict:
    ok: bool
    window_angle: float      # rad, worst link-angle error at the end of any window
    window_cart: float       # m
    t_diverge: float | None  # s into one full open-loop replay when a link angle first errs by DIVERGE_ANGLE
    final_angle: float       # rad, worst link-angle error at the end of the full replay
    use: Limits              # peak fraction of the grade's force limit, top speed and track used
    x_ref: np.ndarray
    f_ref: np.ndarray
    x_open: np.ndarray       # the full open-loop replay, for the video ghost

def check(model: PlanModel, knots: Knots, scales: Limits = MARGIN) -> Verdict
```

`resample`: `K = round(T / control_dt)`. `x_ref` is `scipy.interpolate.CubicHermiteSpline(t, x, xd)` at the tick times. `f_ref[k]` is the knot force interpolated linearly at the middle of tick k. `replay` scans `rk4` at `PHYS_DT` with the force held across each tick, no external torque, simulator friction widths. `check` builds `p` and `substeps` from `nominal(model.n, model.grade)` and requires `model.control_dt` to match. Windows start every `WINDOW_S` along the reference; each restarts from `x_ref` and runs open loop for `WINDOW_S`. `use.speed` and `use.track` are the peaks of `|v| / v_max` and `|cart position| / track_half` over `x_ref`. `use.force` is the peak over ticks of `|f| / f_max + scales.force * w / (scales.speed * v_max)`, where `w` is the cart speed in the direction of the force, or zero when the force is braking. That is the sloped force limit rearranged, so a reference touching it reads exactly `scales.force`, and at low speed it is plain `|f| / f_max`. `ok` is true when both window errors are within tolerance and each `use` field is at most `USE_SLACK` times the matching field of `scales`.

- Produces, in `npend.planner.nlp` (added by this task after its calibration measurements):

```python
def polish(model: PlanModel, attempt: Attempt, time_limit: float = 60.0) -> Attempt
```

`polish` solves the same problem again from `attempt.knots`: same endpoints (read from the first and last knot), same duration and `attempt.scales`, nothing free, with the model's friction widths replaced by `SIM_EPS_JOINT` and `SIM_EPS_CART` and `h = POLISH_H`. It raises `ValueError` if `attempt.ok` is false.

- [ ] **Step 1: Write the failing tests.** In `tests/test_planner_model.py` add `test_sim_widths_match_the_simulator`: `(SIM_EPS_JOINT, SIM_EPS_CART) == (COULOMB_EPS_JOINT, COULOMB_EPS_CART)`. In `tests/test_planner_nlp.py` add:

```python
def test_polish_keeps_the_problem_and_narrows_friction():
    m, a = swing_up(); p = polish(m, a)
    assert p.ok and p.scales == a.scales and len(p.knots.t) == 201 and p.knots.t[-1] == pytest.approx(2.0)
    assert np.allclose(p.knots.x[[0, -1]], a.knots.x[[0, -1]], atol=1e-8)
    assert np.abs(p.knots.x[::2, :2] - a.knots.x[:, :2]).max() < 0.5   # the same motion, not a different one
    with pytest.raises(ValueError): polish(m, swing_up("hobby", T=0.3)[1])
```

The rest go in `tests/test_planner_verify.py`. A module-scoped fixture `up` solves the one-link `mid` swing-up at `T = 2.0` as in Task 3 and returns `(m, polish(m, a))`, and `down` does the same for `(1,) → (0,)` with `net = (1,)`.

```python
def test_resample_shapes_and_ends(up):
    m, a = up; x, f = resample(a.knots, m.control_dt)
    assert x.shape == (2001, 4) and f.shape == (2000,)
    assert np.allclose(x[0], a.knots.x[0]) and np.allclose(x[-1], a.knots.x[-1])
    assert f.sum() * m.control_dt == pytest.approx(np.trapezoid(a.knots.f, a.knots.t), rel=1e-6)

def test_planned_swing_up_passes(up):
    m, a = up; v = check(m, a.knots)
    assert v.ok and v.window_angle <= WINDOW_TOL_ANGLE and v.window_cart <= WINDOW_TOL_CART
    assert v.use.force <= 0.8 * USE_SLACK and v.use.speed <= 0.8 * USE_SLACK and v.use.track <= 0.7 * USE_SLACK
    assert v.x_open.shape == v.x_ref.shape and np.isfinite(v.final_angle)

def test_swing_down_passes(down):
    m, a = down; v = check(m, a.knots)
    assert v.ok and np.isfinite(v.final_angle)

def test_unpolished_plan_fails(up):                      # the wide friction smoothing alone is not good enough
    m, _ = up; q0, qT = endpoints((0,), (1,), (1,))
    a = solve(m, q0, qT, 2.0, linear_guess(q0, qT, 2.0), time_limit=20.0)
    v = check(m, a.knots)
    assert a.ok and not v.ok and v.window_angle > WINDOW_TOL_ANGLE

def test_scaled_force_is_caught(up):
    m, a = up; v = check(m, dataclasses.replace(a.knots, f=a.knots.f * 1.1))
    assert not v.ok and v.window_angle > 3 * WINDOW_TOL_ANGLE and v.t_diverge is not None

def test_wrong_model_is_caught():
    m = from_nominal(1, "mid"); wrong = dataclasses.replace(m, m=(m.m[0] * 1.3,))
    q0, qT = endpoints((0,), (1,), (1,))
    a = polish(wrong, solve(wrong, q0, qT, 2.0, linear_guess(q0, qT, 2.0), time_limit=20.0))
    v = check(m, a.knots)
    assert a.ok and not v.ok and v.window_angle > 3 * WINDOW_TOL_ANGLE   # fine inside the optimizer, wrong in the simulator

def test_limit_use_is_measured_between_knots(up):        # Review Focus 3
    m, a = up; k = a.knots; x = k.x.copy()
    x[len(x) // 2, 0] = 0.69 * m.track_half; xd = k.xd.copy(); xd[len(x) // 2, 0] = 80.0   # overshoots between knots
    v = check(m, dataclasses.replace(k, x=x, xd=xd))
    assert v.use.track > 0.7 * USE_SLACK and not v.ok

def test_hold_replays_exactly():
    m = from_nominal(3, "lab"); q = np.array([0, 0, np.pi, 0.0]); t = np.linspace(0, 1, 51)
    x = np.tile(np.concatenate([q, np.zeros(4)]), (51, 1))
    v = check(m, Knots(t, x, np.zeros(51), np.zeros_like(x)))
    assert v.ok and v.window_angle < 1e-9 and v.t_diverge is None and v.use == Limits(0.0, 0.0, 0.0)
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_planner_verify.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement `src/npend/planner/verify.py`.** `jax.vmap` the windows; jit `replay` per `(n, substeps)`.
- [ ] **Step 4: Run them again.** Expected: 8 passed in `tests/test_planner_verify.py`, plus the two new tests in the model and nlp files. If `test_planned_swing_up_passes` or `test_swing_down_passes` fails only on a window tolerance, report the measured values and stop; tolerances are revisited in Task 5, Step 5, not here.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: verify planned references by replay through the simulator"`

---

### Task 5: Search for one transition, and limit probes

**Files:**
- Create: `src/npend/planner/seeds.py`, `src/npend/planner/search.py`
- Test: `tests/test_planner_search.py`

**Interfaces:**
- Consumes: `solve`, `endpoints`, `linear_guess`, `Knots`, `Attempt`, `Limits`, `MARGIN`, `FULL`, `check`, `Verdict`.
- Produces, in `seeds`:

```python
class Source(NamedTuple):        # an earlier solution offered as an initial guess
    name: str                    # "lower_n" | "other_grade" | "reverse" | "probe"
    net: tuple[int, ...]
    knots: Knots

def adapt(src: Knots, q0, qT, T: float, h: float = H_TARGET) -> Knots
def pad_link(src: Knots, a0: float, aT: float) -> Knots        # append one link, angle linear in time
def reverse(src: Knots) -> Knots                               # same path run backwards: velocities negated, force kept
def mirror(src: Knots) -> Knots                                # x, angles, velocities and force negated
def wiggle(model: PlanModel, q0, qT, T: float, key: int, h: float = H_TARGET) -> Knots
```

`adapt` resamples `src` onto `[0, T]` by stretching time (velocities scaled by the stretch), then adds a correction linear in time so the positions meet `q0` and `qT` exactly; the cart position is also scaled down if it exceeds `0.7 * track_half`. `wiggle` is `linear_guess` plus a cart motion `A sin(2π j t / T)` with `A` uniform in 0.2 to 0.7 of `0.7 * track_half` and `j` in 1 to 3, drawn from `numpy.random.default_rng(key)`, and the force that motion needs on the total mass.

- Produces, in `search`:

```python
@dataclass(frozen=True)
class Result:
    start: tuple[int, ...]
    target: tuple[int, ...]
    status: str                  # "planned" | "hold" | "full_limits_only" | "unverified" | "not_found" | "error"
    net: tuple[int, ...] | None
    T: float | None              # duration of the stored reference
    T_fastest: float | None      # shortest duration that solved
    knots: Knots | None
    verdict: Verdict | None
    need: dict[str, float | None]   # per limit: smallest factor on the grade's limit, margin kept, found to make it solvable
    blocking: str | None            # "force" | "speed" | "track" | "all" | None
    seed: str | None                # which initial guess produced the stored reference
    attempts: tuple[tuple[float, tuple[int, ...], str, str, float], ...]   # (T, net, seed name, status, violation)
    seconds: float
    message: str = ""

def candidates(start, target, extended: bool = False) -> list[tuple[int, ...]]
def plan_transition(model: PlanModel, start, target, sources: Sequence[Source] = (),
                    budget_s: float | None = None, extended: bool = False) -> Result
def probe_limits(model: PlanModel, failed: Result, budget_s: float | None = None) -> Result
```

`candidates`: links that change state get `+1` or `-1`; links that keep it get `0`, or with `extended` any of `0, +2, -2`. Of each mirror pair (`net` and `-net`) keep the one whose first non-zero entry is positive. Order: `itertools.product` order with `+` before `-` and `0` before `±2`.

`plan_transition`:

1. `start == target`: return `status = "hold"`, `net` all zero, `T = HOLD_S`, constant state and zero force on a 0.02 s grid, verified with `check`. No solve.
2. For each `T` in `T_LADDER` from `T_START[n]` up, while the budget (`BUDGET_S[n]` unless given) lasts: for round `r` in `range(MAX_ROUNDS)`, for each candidate `net`: build that winding's guess list as every source whose `net` equals it (used as is) or equals its negative (used through `mirror`), each through `adapt`, then `linear_guess`, then `wiggle` with keys 0 and 1; take item `r` if there is one; `solve` under `MARGIN` with `time_limit = SOLVE_S[n]`. A solve that is `ok` is polished with `polish(model, attempt, time_limit=2 * SOLVE_S[n])`, and a polished attempt that is `ok` is verified with `check`. Only polished, verified solutions count; each of the two steps is logged in `attempts` (seed name suffixed `"+polish"` for the second). Stop the rounds for this `T` as soon as one round yields a verified solution, and keep the cheapest verified solution of that round.
3. With a verified solution at `T_fastest`: solve once more at the next ladder value, same `net`, from `adapt` of that solution, and polish it. If that verifies, store it; otherwise store the `T_fastest` one. Return `status = "planned"`.
4. If the ladder or budget runs out: `status = "unverified"` when some solve was `ok` but none verified (keep the best such `knots`), else `"not_found"`. Wiggle keys are `zlib.crc32(repr((n, grade, start, target, net, T, i)).encode())`, so runs repeat.

`probe_limits` takes a `"not_found"` or `"unverified"` result. At `T = 4.0` then `6.0`, for each candidate `net`, starting from `linear_guess`:

- for each of `"force"`, `"speed"`, `"track"`: `solve` with that limit free and the others at `MARGIN`. `need[limit]` is the smallest solved fraction divided by its `MARGIN` value, over solves that are `ok`, or `None`.
- If every single-limit probe is `None`: `solve` with `free = {"all"}`; `need["all"]` is the solved factor.
- `blocking` is the single limit with the smallest `need`, or `"all"`, or `None` when nothing solved.
- If any `need` value is at most 1, a solution inside the margins exists after all: return `plan_transition` again with that probe's solution as a `Source("probe", net, knots)`.
- Otherwise solve under `FULL` down the ladder from that probe's solution, polishing each solve that is `ok`. A verified one (`check(..., FULL)`) gives `status = "full_limits_only"` with its `knots` and `verdict`.

- [ ] **Step 1: Write the failing tests** in `tests/test_planner_search.py`.

```python
def test_candidates():
    assert candidates((0, 0, 0), (1, 1, 1)) == [(1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]
    assert candidates((0, 1), (0, 1)) == [(0, 0)]
    assert candidates((1, 0), (0, 0)) == [(1, 0)]
    assert candidates((0, 1), (1, 1), extended=True) == [(1, 0), (1, 2), (1, -2)]

def test_seed_helpers():
    q0, qT = endpoints((0,), (1,), (1,)); g = linear_guess(q0, qT, 2.0)
    r = reverse(g); assert np.allclose(r.x[0], g.x[-1] * [1, 1, -1, -1]) and np.allclose(r.f, g.f[::-1])
    assert np.allclose(mirror(g).x, -g.x)
    p = pad_link(g, np.pi, 0.0); assert p.x.shape[1] == 6 and np.allclose(p.x[[0, -1], 2], [np.pi, 0.0])
    a = adapt(g, q0 + [0, 2 * np.pi], qT, 3.0)
    assert a.t[-1] == pytest.approx(3.0) and np.allclose(a.x[0, :2], q0 + [0, 2 * np.pi]) and np.allclose(a.x[-1, :2], qT)
    w0, w1 = wiggle(from_nominal(1, "mid"), q0, qT, 2.0, 0), wiggle(from_nominal(1, "mid"), q0, qT, 2.0, 0)
    assert np.array_equal(w0.x, w1.x) and np.abs(w0.x[:, 0]).max() > 0.05

def test_hold_needs_no_solver(monkeypatch):               # Review Focus 1
    monkeypatch.setattr(search, "solve", lambda *a, **k: pytest.fail("solver called for a hold"))
    r = plan_transition(from_nominal(3, "mid"), (1, 0, 1), (1, 0, 1))
    assert r.status == "hold" and r.net == (0, 0, 0) and r.T == HOLD_S and not r.attempts
    assert np.abs(r.knots.f).max() == 0 and r.verdict.ok

@pytest.mark.parametrize("start, target", [((0,), (1,)), ((1,), (0,))])
def test_one_link_is_planned_on_hobby(start, target):
    r = plan_transition(from_nominal(1, "hobby"), start, target)
    assert r.status == "planned" and r.verdict.ok and r.T >= r.T_fastest and r.net in [(1,)]
    assert r.verdict.use.force <= 0.8 * USE_SLACK and r.seconds <= BUDGET_S[1] + SOLVE_S[1]

def test_motor_weaker_than_friction_is_blocked_by_force():
    weak = dataclasses.replace(from_nominal(1, "hobby"), f_max=0.3)   # Coulomb friction on the cart is 0.5 N
    r = plan_transition(weak, (0,), (1,), budget_s=30.0)
    assert r.status == "not_found" and r.knots is None and len(r.attempts) >= 1
    r = probe_limits(weak, r, budget_s=60.0)
    assert r.status == "not_found" and r.blocking == "force" and r.need["force"] > 1.5

@pytest.mark.slow
@pytest.mark.parametrize("n, grade", [(2, "mid"), (3, "lab")])
def test_all_down_to_all_up(n, grade):
    r = plan_transition(from_nominal(n, grade), (0,) * n, (1,) * n)
    assert r.status == "planned" and r.verdict.ok
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_planner_search.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement `seeds.py` and `search.py`.**
- [ ] **Step 4: Run them again.** Expected: 6 passed, 2 deselected.
- [ ] **Step 5: Calibrate on the slow cases.** Run: `./dev pytest tests/test_planner_search.py -q -m slow -s`, printing each result's `T`, `T_fastest`, `seconds`, `seed`, window errors and `use`. This is the one place the Tunables may change, within these bounds: `SOLVE_S` and `BUDGET_S` up to 3 times their values; `T_START` to any ladder value; `H_TARGET` down to 0.01; `PLAN_EPS_*` down to a tenth; `POLISH_H` between 0.005 and 0.02; the polish time limit up to `6 * SOLVE_S[n]`; `WINDOW_TOL_*` up to 3 times. Record the before and after values and the measurements in the commit message. If the two slow cases still do not plan and verify inside those bounds, stop and report the attempts table: that is information about the stop point, not a tuning problem.
- [ ] **Step 6: Commit.** `git add -A && git commit -m "feat: transition search with windings, warm starts and limit probes"`

---

### Task 6: Reference library and feasibility table

**Files:**
- Create: `src/npend/planner/library.py`
- Test: `tests/test_planner_library.py`

**Interfaces:**
- Consumes: `Result`, `Knots`, `Limits`, `resample`, `npend.dynamics.equilibrium`.
- Produces:

```python
class Reference(NamedTuple):
    start: tuple[int, ...]
    target: tuple[int, ...]
    net: tuple[int, ...]
    x: np.ndarray        # (K+1, 2n+2) at the control rate; x[k] is the state at the start of tick k
    f: np.ndarray        # (K,) force held across tick k, newtons
    control_dt: float

@dataclass(frozen=True)
class Library:
    n: int
    grade: str
    control_dt: float
    results: dict[tuple[tuple[int, ...], tuple[int, ...]], Result]   # after load, each verdict's three arrays are None
    def reference(self, start, target, allow_full_limits: bool = False) -> Reference

def save(results: Iterable[Result], n: int, grade: str, control_dt: float, root: str = "data/references") -> str
def load(n: int, grade: str, root: str = "data/references") -> Library
def mirror_reference(ref: Reference) -> Reference
def shift_to(ref: Reference, q_now: np.ndarray) -> Reference
def feasibility_markdown(libraries: Sequence[Library]) -> str
def stop_point(libraries: Sequence[Library]) -> tuple[bool, str]
```

`save` writes `n{n}_{grade}.npz`: per result with knots, arrays `t`, `x`, `f`, `xd` under keys prefixed by the transition id (`"011_101/"`, start then target, digits of the configs), plus one `meta` entry holding JSON for every result's scalar fields (the `Verdict` numbers and `use`, but not its arrays). `Library.reference` raises `KeyError` naming the status for anything but `planned` and `hold`, and for `full_limits_only` unless allowed. `shift_to` adds a whole number of turns to each link's angle so the reference's first angles are the nearest to `q_now[1:]`; cart position is untouched. `mirror_reference` negates `x` and `f`, then shifts by whole turns so it starts at `equilibrium(start)`, and negates `net`.

`feasibility_markdown`: per library a heading `## n = 3, lab`, a line of counts by status, and a grid with start configs as rows and targets as columns. Cells: the duration as `2.5 s` for `planned`; `hold`; `full 3.0 s` for `full_limits_only`; `sim ✗` for `unverified`; for `not_found`, the blocking limit and factor as `force ×1.35`, or `✗` when no probe solved; `error`. Under each grid, one line per transition that is not `planned` or `hold`, with every `need` value. The document opens with one paragraph stating the margins, that "not found" comes from a local solver and is not proof, and the `stop_point` sentence. `stop_point` returns `(True, ...)` when every three-link transition on `lab` is `planned` or `hold`, and otherwise `(False, ...)` listing the failed ones with their blocking limits.

- [ ] **Step 1: Write the failing tests** in `tests/test_planner_library.py`. A module-scoped fixture `lib1` plans all four one-link `hobby` transitions with `plan_transition`, saves them under `tmp_path_factory` and loads them back. A helper `fake(n, grade, failing)` builds a `Library` in memory in which every transition is `planned` with `T = T_fastest = 3.0`, every hold is `hold`, and `failing`, when given, is `not_found` with `blocking = "force"` and `need = {"force": 1.35, "speed": None, "track": None}`.

```python
def test_round_trip(lib1):
    assert set(lib1.results) == {((a,), (b,)) for a in (0, 1) for b in (0, 1)}
    up = lib1.reference((0,), (1,))
    K = round(lib1.results[(0,), (1,)].T / lib1.control_dt)
    assert up.x.shape == (K + 1, 4) and up.f.shape == (K,) and up.control_dt == 2e-3
    assert np.allclose(up.x[0], [0, np.pi, 0, 0]) and np.allclose(up.x[-1], [0, np.pi + up.net[0] * np.pi, 0, 0], atol=1e-8)
    assert lib1.reference((1,), (1,)).f.max() == 0

def test_unplanned_reference_raises(lib1, tmp_path):
    bad = dataclasses.replace(lib1.results[(0,), (1,)], status="not_found", knots=None, blocking="force", need={"force": 1.4})
    save([bad], 1, "hobby", 2e-3, root=str(tmp_path))
    with pytest.raises(KeyError, match="not_found"): load(1, "hobby", str(tmp_path)).reference((0,), (1,))

def test_references_chain_through_any_winding(lib1):       # Review Focus 5
    up, down = lib1.reference((0,), (1,)), lib1.reference((1,), (0,))
    assert np.allclose(mirror_reference(down).x[-1, 1], -np.pi)                # a down link left at -pi
    for first, second in [(up, down), (down, up), (mirror_reference(up), down), (mirror_reference(down), up)]:
        nxt = shift_to(second, first.x[-1, :2])
        assert np.allclose(nxt.x[0], first.x[-1], atol=1e-8)                   # cart at 0, at rest, same angle
        assert np.allclose(np.diff(nxt.x[:, 1]), np.diff(second.x[:, 1]))      # only whole turns were added

def test_mirror_is_as_good_as_the_original(lib1):
    m = from_nominal(1, "hobby"); up = mirror_reference(lib1.reference((0,), (1,)))
    assert up.net == tuple(-v for v in lib1.reference((0,), (1,)).net)
    assert np.allclose(up.x[0], [0, np.pi, 0, 0])
    _, p, _ = nominal(1, "hobby")
    x = np.asarray(replay(p, up.x[0], up.f[:50], 8))
    assert np.abs(x[-1] - up.x[50]).max() < WINDOW_TOL_ANGLE

def test_table_and_stop_point(lib1):
    ok, bad = fake(3, "lab", None), fake(3, "lab", ((0, 0, 0), (1, 1, 1)))
    assert stop_point([lib1, ok])[0] and not stop_point([lib1, bad])[0]
    assert "000" in stop_point([lib1, bad])[1] and "force" in stop_point([lib1, bad])[1]
    md = feasibility_markdown([lib1, bad])
    assert "## n = 1, hobby" in md and "## n = 3, lab" in md and "force ×1.35" in md and "hold" in md
    assert "local solver" in md
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_planner_library.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement `src/npend/planner/library.py`.**
- [ ] **Step 4: Run them again.** Expected: 5 passed.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: reference library, chaining across windings and feasibility table"`

---

### Task 7: Parallel, resumable planning run

**Files:**
- Create: `src/npend/planner/batch.py`, `scripts/plan_all.py`
- Test: `tests/test_planner_batch.py`

**Interfaces:**
- Consumes: `from_nominal`, `plan_transition`, `probe_limits`, `Source`, `pad_link`, `reverse`, `save`, `load`, `feasibility_markdown`, `stop_point`.
- Produces:

```python
GRADE_ORDER = ("lab", "mid", "hobby")     # most capable first, so its solutions seed the others

def plan_group(n: int, grade: str, workers: int, run_dir: str = "out/plan_runs",
               root: str = "data/references", only: Sequence[str] | None = None) -> Library
def plan_all(ns: Sequence[int] = (1, 2, 3), grades: Sequence[str] = GRADE_ORDER, workers: int | None = None,
             run_dir: str = "out/plan_runs", root: str = "data/references") -> list[Library]
```

`plan_group` plans every transition of one link count and grade, in three passes over a `multiprocessing` pool with the `spawn` start method:

1. Every transition with `plan_transition`. Sources: `"lower_n"`, when `n > 1` and the library for `n − 1` on this grade holds a `planned` or `hold` result for `(start[:-1], target[:-1])`, through `pad_link` with the last link's angle linear between its start and end, offered once per winding of the last link; `"other_grade"`, the same transition from the previous grade in `GRADE_ORDER` when planned.
2. Every result that is not `planned` or `hold`, again with `extended=True`, adding `"reverse"`: the opposite transition's reference from pass 1, when planned, through `reverse`, with `net` negated.
3. `probe_limits` on what still fails.

Each finished `Result` is pickled with the number of the pass that produced it to `{run_dir}/n{n}_{grade}/{id}.pkl` as soon as it returns, and a later pass replaces the file. A rerun continues each transition from the pass after the one in its file, so a finished group does no solving. An exception in a worker becomes a `Result` with `status = "error"` and the exception text in `message`, and is not written to `run_dir`, so a rerun tries it again. After pass 3 the group is saved with `save`. `plan_all` loops link counts in ascending order and grades in `GRADE_ORDER`, then writes `feasibility.md` and `feasibility.json` under `root`; the JSON is a list with one object per library (`n`, `grade`, and `results`: the same scalar fields per transition that `save` puts in `meta`). `workers` defaults to `os.cpu_count() - 4`.

`scripts/plan_all.py` sets `JAX_PLATFORMS=cpu` and `OMP_NUM_THREADS=1` in `os.environ` before importing anything else, parses `--n`, `--grades`, `--workers`, `--only` (transition ids) and `--redo` (delete the group's run files first), calls `plan_all`, and prints one line per group (`n=3 lab: planned 54, hold 8, not_found 2, 41 min`) and the `stop_point` sentence last.

- [ ] **Step 1: Write the failing tests** in `tests/test_planner_batch.py`.

```python
def test_group_plans_and_saves(tmp_path):
    lib = plan_group(1, "hobby", workers=2, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    assert sorted(r.status for r in lib.results.values()) == ["hold", "hold", "planned", "planned"]
    assert (tmp_path / "ref" / "n1_hobby.npz").exists()
    assert len(list((tmp_path / "run" / "n1_hobby").glob("*.pkl"))) == 4

def test_rerun_solves_nothing(tmp_path, monkeypatch):      # Review Focus 4
    args = dict(workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    plan_group(1, "hobby", **args)
    monkeypatch.setattr(batch, "plan_transition", lambda *a, **k: pytest.fail("planned again"))
    lib = plan_group(1, "hobby", **args)                   # workers=1 runs in-process, so the patch applies
    assert sum(r.status == "planned" for r in lib.results.values()) == 2

def test_worker_crash_is_one_error(tmp_path, monkeypatch): # Review Focus 4
    real = batch.plan_transition
    def flaky(model, start, target, *a, **k):
        if (start, target) == ((0,), (1,)): raise RuntimeError("boom")
        return real(model, start, target, *a, **k)
    monkeypatch.setattr(batch, "plan_transition", flaky)
    lib = plan_group(1, "hobby", workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    assert lib.results[(0,), (1,)].status == "error" and "boom" in lib.results[(0,), (1,)].message
    assert lib.results[(1,), (0,)].status == "planned"
    assert not (tmp_path / "run" / "n1_hobby" / "0_1.pkl").exists()

@pytest.mark.slow
def test_lower_n_solution_seeds_the_next(tmp_path):
    args = dict(workers=2, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    plan_group(1, "lab", **args)
    lib = plan_group(2, "lab", only=["00_11"], **args)
    r = lib.results[(0, 0), (1, 1)]
    assert r.status == "planned" and any(a[2] == "lower_n" for a in r.attempts)
```

- [ ] **Step 2: Run them.** Run: `./dev pytest tests/test_planner_batch.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement `batch.py` and `scripts/plan_all.py`.** `workers=1` runs in the calling process with no pool.
- [ ] **Step 4: Run the whole suite, then the slow tests.** Run: `./dev pytest -q -W error`, then `./dev pytest -q -W error -m slow`. Expected: all pass in both.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: parallel, resumable planning run"`

---

### Task 8: Plan everything, render, report the stop point

**Files:**
- Create: `scripts/render_plans.py`, `data/references/` (outputs of the run)
- Modify: `README.md`
- Test: `tests/test_render_plans.py`

**Interfaces:**
- Consumes: `plan_all`, `load`, `check`, `npend.render.render_mp4`, `nominal`.
- Produces: `render_reference(lib: Library, start, target, path: str) -> None`, which renders the reference with the full open-loop replay as the ghost, through `render_mp4(p, x_ref, path, control_dt, track_half, ghost=x_open)`.

- [ ] **Step 1: Write the failing test** in `tests/test_render_plans.py`: plan the one-link `hobby` group into `tmp_path`, call `render_reference` for `(0,) → (1,)`, and assert with `imageio_ffmpeg.count_frames_and_secs` that the video lasts within 0.1 s of the reference's `T`.
- [ ] **Step 2: Run it, implement `scripts/render_plans.py`, run it again.** Arguments: `--n`, `--grade`, `--only`, `--all`, `--out` (default `out/plans`). Without `--all` or `--only` it renders, per group, all-down to all-up, all-up to all-down, and the planned transition with the longest `T`. File names are `n3_lab_000_111.mp4`. Expected: 1 passed.
- [ ] **Step 3: Plan one and two links.** Run: `./dev python scripts/plan_all.py --n 1 2`. Expected: six group lines, a few minutes in total. Read `data/references/feasibility.md`. If a one-link transition is not planned on any grade, stop and report: that points to a bug, not a hardware limit.
- [ ] **Step 4: Plan three links, in the background.** Run: `./dev python scripts/plan_all.py --n 3`. Worst case is 168 transitions at 30 minutes on 12 workers, about 7 hours, plus probes; expect much less. The run resumes if interrupted: run the same command again.
- [ ] **Step 5: Render.** Run: `./dev python scripts/render_plans.py --n 3 --grade lab`, then the same for `mid` and `hobby`, then `--n 2 --grade mid`. Send Zach the three-link `lab` videos.
- [ ] **Step 6: Update `README.md`.** Add a "Trajectory planner" section: what it produces, the commands above, the margins, the meaning of each status and of `net`, how to load a reference and chain two with `shift_to`, and the measured run time. Add to "Known limits": not found is not proof of impossible; references use a wider friction smoothing than the simulator; an open-loop replay of a reference that ends upright drifts off, and that is expected. Change the first paragraph so it no longer says the repository covers stage 1 only.
- [ ] **Step 7: Run the whole suite.** Run: `./dev pytest -q -W error`. Expected: all pass.
- [ ] **Step 8: Commit.** `git add -A && git commit -m "feat: reference libraries, feasibility table and plan videos"`. `data/references/` is committed; `out/` is not.
- [ ] **Step 9: Report the stop point to Zach.** Give him: the `stop_point` sentence; the count of planned transitions per link count and grade; for every failed three-link transition, its blocking limit and factor; the `feasibility.md` path; the videos. If the stop point fails, say that the spec ends the project here and that the factors show how far the grade table is from passing, and wait for his decision. Do not start stage 3 either way.
- [ ] **Step 10: Update the vault.** `Projects/n-pendulum.md` (Now: stage 2 result and commit; Next: stage 3 plan or the stop decision) and one line prepended to `Projects/Handoff log.md`.

---

## Changes after the final review

The body above is the plan as executed; the final whole-branch review changed these points:

- `check` (Task 4) builds the simulator parameters from the `PlanModel` itself (masses, lengths, centres of mass, inertias, friction) with `substeps = round(control_dt / PHYS_DT)`, and raises `ValueError` only when `control_dt` is not a whole number of physics steps. It no longer calls `nominal`, and a `control_dt` that differs from the grade's is accepted. The allowed limit use is `min(USE_SLACK * scale, 1.0)`, so a `FULL` check never passes use above the real limit.
- `search.fingerprint(model)` (the model's fields plus `MARGIN`, `SIM_EPS_*`, `H_TARGET`, `POLISH_H`, `W_RATE`, `WINDOW_*`, `USE_SLACK`, `T_LADDER` and `T_START[n]`) is stored in every run file and library header. A run file with another fingerprint, or none, is planned again; `load(n, grade, root, model=None)` raises `ValueError` naming the fields that differ, or when there is no fingerprint.
- The guess list of a winding and duration drops a guess whose positions and force equal an earlier one, so `MAX_ROUNDS` counts distinct guesses.
- `probe_limits` finishes the single-limit probes before acting on them. A probe with `need <= 1` is solved again under `MARGIN` at its own duration and winding from its knots, polished and checked; the first that verifies is `planned` with `seed = "probe"` and `T = T_fastest` = the probe's duration, with no restart from `T_START`. `need` has a key only for limits that were probed; `blocking` is the limit with the smallest need above 1, or `"all"`, or `None`, never a need at or under 1.
- Global Constraints, imports: `model`, `nlp` and `seeds` add no JAX use of their own, but importing them loads `jax` through `npend/__init__.py`. Workers stay off the GPU through the environment `batch.plan_group` sets for them.

## After this plan

Stage 2 is done when the suite passes, `data/references/` holds a library for each of the nine link-count and grade pairs, Zach has seen the feasibility table and the videos, and he has decided on the stop point. The stage 3 plan (classical baseline) is written after that. It needs `linearize_at(p, x, f)` and a rollout that reduces inside the scan, both noted in the vault project note, and it is the first place a reference is tracked with feedback, so it is where a reference that is too aggressive will show. If that happens, references can be regenerated slower by raising `T_START`.
