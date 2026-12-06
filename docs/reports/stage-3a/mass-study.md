# Mass study: link weight against joint friction (hold only)

Measured 2026-12-06 by a subagent at HEAD b7aca85; written down by the controller from its report. Scripts and raw outputs are in this folder (`common.py`, `repro.py`, `q1_grid.py`, `q2_last.py`, `q3_extra.py`, `q4_mismatch.py` and the `*_out.txt` files).

**Scope.** Hold test only: start at all-up with every link 0.02 rad off, estimator at the true state, quiet nominal plant (grade's delay, lag, quantization; no pushes or jitter), 10 s (30 s in Q4). No references were planned and the planner was not run. Smoothed friction, no true stiction. Says nothing about swing-ups, parameter spread or pushes at these masses. Committed controller weights unless stated (`Q_CART 0.2`, `Q_CART_RATE 2.0`, `R_FORCE 0.05`). `s` scales joint Coulomb friction (default 1e-3 N m); `k` scales every link's mass and inertia; the motor force limit is the grade's peak acceleration times the new total mass.

**Reproduction check.** All 15 numbers recorded by the earlier friction study reproduced (for example three links lab s = 0.1: 0.0856 rad against the recorded 0.086, original weights).

## Q1. Does only the ratio matter?

Three links, lab, largest link angle over the last 2 s (rad):

| s \ k | 1 | 3 | 10 | 30 |
|---|---|---|---|---|
| 1 | FAIL | 0.314 | 0.091 | 0.025 |
| 0.3 | 0.303 | 0.099 | 0.024 | 0.0027 |
| 0.1 | 0.105 | 0.030 | 0.0045 | 0.0019 |
| 0.03 | 0.028 | 0.0058 | 0.0015 | 0.0015 |

Points with the same `s / k` agree within about 15%, and the amplitude in radians is roughly `s / k` for `s / k >= 0.03`. Two links on mid (0.205 / 0.068 / 0.021 / 0.0072; 0.067 / 0.027 / 0.011 / 0.0045; 0.030 / 0.016 / 0.0085 / 0.0043; 0.017 / 0.013 / 0.0080 / 0.0041) collapse only for `s / k >= 0.3`: below that the cart's own Coulomb friction (0.5 N, unscaled) leaves a floor that only heavier links lower; with it set to zero both cases collapse. The largest error is always on link 1. The original weights give 10 to 20% smaller amplitudes.

## Q2. Is the last link the problem?

Three links, lab, default friction (s = 1):

| last link | mass (kg) | dead zone (rad) | last 2 s (rad) |
|---|---|---|---|
| nominal | 0.02 | 0.051 | FAIL |
| mass and inertia x3 | 0.06 | 0.017 | FAIL |
| x10 | 0.20 | 0.0051 | 0.151 |
| x30 | 0.60 | 0.0017 | 0.046 |
| tip mass 0.05 kg | 0.07 | 0.0085 | 0.203 |
| tip mass 0.15 kg | 0.17 | 0.0032 | 0.108 |
| tip mass 0.5 kg | 0.52 | 0.0010 | 0.051 |
| tip mass 1.0 kg | 1.02 | 0.0005 | 0.0245 |

A heavier last link turns the fall into a hold, but at the same last-link dead zone the light first two links still cost 1.7 to 1.9 times in amplitude (all links x10: 0.091; all x30: 0.025).

## Q3. Candidate designs that hold within 2 degrees

| design | link masses (kg), total | motor force limit | dead zone per link (rad) | hold |
|---|---|---|---|---|
| A: default friction, last tip 1.0 kg | 0.08 / 0.075 / 1.02, 1.175 | 158.75 N | 0.0052 / 0.0065 / 0.0005 | 0.0245 rad (1.4°) |
| B: friction 0.3 (3e-4 N m), last tip 0.3 kg | 0.08 / 0.075 / 0.32, 0.475 | 123.75 N | 0.0016 / 0.0020 / 0.0005 | 0.0124 rad (0.7°) |
| C: friction 0.1 (1e-4 N m), last tip 0.05 kg | 0.08 / 0.075 / 0.07, 0.225 | 111.25 N | 0.0005 / 0.0007 / 0.0008 | 0.0169 rad (1.0°) |

Near misses: default friction with links 1 and 2 x3 and a 0.5 kg tip holds 0.030 rad at 10 s but 0.0385 over 30 s; all links x30 holds 0.025 rad but needs 5.25 kg of links and 362.5 N.

## Q4. Friction mismatch (plant at 0.5x / 1x / 2x the controller's value, 30 s, none failed)

- B: 0.20° / 0.72° / 2.43°
- A: 0.72° / 1.39° / 4.44° (cart moves 0.17 m)
- C: 0.25° / 0.92° / 2.32°
- Friction 0.3 with a 0.5 kg last tip stays inside 2° at 2x (1.54°).

## Recommendation (the subagent's)

Plan references first for B (or its 0.5 kg tip variant for margin), then A as the option needing no special joints; A's 1 kg tip may make swing-ups hard, so check its feasibility early.

## Not established

Swing-ups at these masses; parameter spread beyond friction; encoder offsets, jitter, pushes; other nudges; whether these motor force limits correspond to real parts; `checks.validate` on the scaled parameter sets.
