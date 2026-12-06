# Task 4 report: randomized trials scored inside the rollout

## What I implemented

`src/npend/control/evaluate.py`:

- Constants `SETTLE_S = 2.0`, `HOLD_S = 10.0`, `BAND = math.radians(5)`, `TRIALS = 1000`.
- `TrialStats` (success, failed, hold_err, settle_s, track_use), as in the brief.
- `_conditions(n, grade, joint_friction, realism)`: the variant's nominal `(cfg, p, hw)`; `"nominal"` sets `push_rate = 0`, `jitter_steps = 0`; `"ideal"` also sets `delay_steps = 0`, `tau_motor = 1e-6`, `cart_res = 0`, `enc_res = 0`. Unknown realism raises `ValueError`.
- `_batched(n, grade, joint_friction, realism, K)`, cached with `functools.cache`: returns a `jax.jit` of a function taking the design tables (`z_ref`, `u_ff`, `K_fb`, `L`), the target angles, the per-trial keys and the per-trial start plant states, and running `jax.vmap` of `rollout_reduce` for `K + S + H` ticks. The tables are arguments, not constants, so a `d_edit`ed design reuses the compiled function. In `"full"`, each trial draws `sample(key_i, p, hw, uncertainty(grade))`; the policy always uses the realism level's nominal `p`, `hw`.
- Reducer carry: ever failed (`failed | s.failed`), worst link-angle error against `ref.x[-1]`'s angles for ticks `t >= K + S` (the last `H` ticks; no angle wrapping), last tick `t >= K` with a link outside `BAND`, peak `|x_cart| / hw_i.track_half`.
- `run_trials(...)`: loads the variant's library (`variant_root(jf)`, `from_nominal(n, grade, joint_friction=jf)`), builds the design on the realism level's hardware and nominal `p`, applies `d_edit` (and checks it left `n_ticks` and `delay` alone), splits `jax.random.key(seed)` into `trials` keys, builds `s0` with `jax.vmap(reset(cfg, key_i, start))`, runs the cached function, and returns NumPy `TrialStats`. `success = ~failed & (hold_err <= BAND)`. `settle_s = (last_out - K + 1) * dt`, 0 if never outside after K, `inf` if outside at the last tick.
- `summarize(stats)`: the keys in the resolutions (`rate`, `n`, `median_settle_s`, `failed_track`, `failed_band`, `worst_hold_deg`, `max_track_use`).

`tests/test_control_evaluate.py`: the brief's seven tests, copied verbatim. I did not use the `on_cpu` fixture, so the trials run on the GPU (`cuda:0`).

Two implementation notes:
- `make_policy` calls `nominal(...)`, which runs `checks.validate` with host-side NumPy conversions. Inside `jit` that raised `TracerArrayConversionError`, so the `make_policy` call in the traced function is wrapped in `jax.ensure_compile_time_eval()`. The policy closure itself is still traced normally.
- A choice the brief leaves open: `settle_s` is `inf` for a trial whose plant failed. The frozen state of a failed plant can sit inside the band, so it should not report a finite settle time. `median_settle_s` uses only successful trials, so this does not change any summary.

## TDD evidence

RED: `./dev pytest -q -W error tests/test_control_evaluate.py`
```
E   ModuleNotFoundError: No module named 'npend.control.evaluate'
ERROR tests/test_control_evaluate.py
1 error in 0.27s
```
This was expected because the module did not exist yet.

GREEN: same command
```
7 passed in 585.05s (0:09:45)
```
After renaming `conditions` to `_conditions` (a rename only), I re-ran `-k 'band or frozen'`. The result is in the appendix.

Full suite: `./dev pytest -q -W error`
```
311 passed, 6 deselected in 1816.00s (0:30:16)
```
No warnings. That run shared the GPU with the measurement script below, which ran at the same time.

## Measured numbers

### `summarize` of every `run_trials` call the tests make (GPU, same seeds as the tests)

| test call | summarize |
|---|---|
| 1-link mid (0,)->(1,), 200, full | rate 1.0, n 200, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 4.035, max_track_use 0.2151 |
| 1-link mid (1,)->(0,), 200, full | rate 1.0, n 200, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 0.483, max_track_use 0.2267 |
| 1-link hobby (0,)->(1,), 64, seed 3, full | rate 1.0, n 64, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 4.487, max_track_use 0.4661 |
| weak feedback (K_fb = 0), 1-link mid, 64, full | rate 0.0, n 64, median_settle_s nan, failed_track 0, failed_band 64, worst_hold_deg 301.26, max_track_use 0.2295 |
| shove (u_ff[-1] = 1e9, K_fb[-1] = 0), 1-link mid (1,)->(0,), 16, nominal | rate 0.0, n 16, median_settle_s nan, failed_track 16, failed_band 0, worst_hold_deg nan, max_track_use 0.9982 |
| band check, 1-link mid (0,)->(1,), 16, nominal | rate 1.0, n 16, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 0.0524, max_track_use 0.2026 |
| 2-link mid (0,0)->(1,1), 32, ideal, jf 0.02 | rate 1.0, n 32, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 0.229, max_track_use 0.3284 |
| 2-link mid (0,0)->(1,1), 32, nominal, jf 1.0 | rate 0.0, n 32, median_settle_s nan, failed_track 0, failed_band 32, worst_hold_deg 7.055, max_track_use 0.3698 |

`test_one_link_is_reliable_on_mid` passes, so Step 4's fallback was not needed. For reference, here are both one-link transitions at all three realism levels (200 trials):

| transition | realism | rate | worst_hold_deg | max_track_use |
|---|---|---|---|---|
| (0,)->(1,) | ideal | 1.0 | 1.873 | 0.2025 |
| (0,)->(1,) | nominal | 1.0 | 0.0524 | 0.2026 |
| (0,)->(1,) | full | 1.0 | 4.035 | 0.2151 |
| (1,)->(0,) | ideal | 1.0 | 0.0082 | 0.2023 |
| (1,)->(0,) | nominal | 1.0 | 0.0076 | 0.2022 |
| (1,)->(0,) | full | 1.0 | 0.483 | 0.2267 |

All of these had median_settle_s 0.0 and no failures. "Ideal" holds upright worse than "nominal" (1.87° vs 0.05°). This matches the about 1.8° default-friction limit cycle noted in the measured context. Removing quantization and delay does not remove that cycle on this plant.

Every successful trial in this report has `median_settle_s` 0.0: in the median trial, no link left the 5° band after the reference ended. The one-link full-realism worst hold of 4.0° to 4.5° (mid and hobby) is close to the 5° band.

### Timing, 200-trial one-link call (1-link mid (0,)->(1,), full realism, `cuda:0`)

- First call (compile + run): 76.2 s. Second call (cached, run only): 71.7 s. Third call with seed 1: 72.9 s. Compile time is about 4.5 s; run time is about 72 s.
- For comparison (not required): 1000 trials on the GPU took 81.8 s, then 81.1 s. The same 200 trials on the CPU (`JAX_PLATFORMS=cpu`) took 33.0 s, then 29.8 s.

### Extra: 3-link lab (0,0,0)->(1,1,1), 200 trials, `joint_friction = LOW_JOINT_FRICTION`

| realism | summarize | wall time |
|---|---|---|
| ideal | rate 1.0, n 200, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 0.855, max_track_use 0.7001 | 71.4 s |
| nominal | rate 1.0, n 200, median_settle_s 0.0, failed_track 0, failed_band 0, worst_hold_deg 0.862, max_track_use 0.7001 | 73.5 s |
| full | rate 0.6, n 200, median_settle_s 0.0, failed_track 80, failed_band 0, worst_hold_deg 4.828, max_track_use 0.99998 | 78.3 s |

Wall times include compile time and were measured while the full suite was also using the GPU. With full realism, three links succeed in 60% of trials. Every failure is the cart leaving the track; none is a band failure. The quiet plant already uses 70% of the track.

## Files changed

- `src/npend/control/evaluate.py` (new)
- `tests/test_control_evaluate.py` (new)

## Self-review and concerns

1. **The GPU is limited by per-tick overhead, not by the number of trials.** A one-link mid trial is about 13,300 ticks. 200 trials take about 72 s and 1000 take about 81 s, so the cost is roughly 5.4 ms per tick regardless of batch size. That cost comes from the sequential scan and its nested inner scans (plant substeps and the policy's delay prediction). The CPU is about 2.4 times faster at 200 trials, but the GPU should be faster at `TRIALS = 1000`. Speeding this up (for example, unrolling the inner scans in `env.rollout_reduce`, `realism.plant_step` or `control.model.tick`) would change files outside this task, so I left it alone.
2. **Suite time.** Every evaluate test pays the roughly 70 s per call, so the new module takes about 10 minutes (585 s). The full suite went from several minutes to 30 minutes, though part of that was contention with my parallel measurement run. The brief does not mark these tests slow, so I did not mark them. The controller may want to mark the module slow, or reduce trials where the brief allows it.
3. `settle_s = inf` for failed trials: this is my choice, explained above.
4. The cache key is `(n, grade, joint_friction, realism, K)` as specified. The start configuration enters as the batched `s0` argument and the target angles as an argument, so two transitions with the same `K` correctly share one compiled function.

## Appendix: re-run after the rename

`./dev pytest -q -W error tests/test_control_evaluate.py -k 'band or frozen'`
```
2 passed, 5 deselected in 186.30s (0:03:06)
```
