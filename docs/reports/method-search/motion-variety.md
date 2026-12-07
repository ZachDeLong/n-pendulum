# Motion variety study: does the choice of planned motion decide tracking reliability?

Three links, `lab`, committed tracker, `full` realism, 200 trials. Case L: low-friction variant (joint friction 0.02), 010->101. Case B: design B (joint friction 0.3, 0.3 kg tip), 000->111. Code at e9dbce2. During the run HEAD moved to 69447a7, which changes README.md only. Throwaway scripts and outputs are in this folder; no tracked file was touched.

## 1. Pipeline validation

`common.score` rebuilds `run_trials`' pipeline: `_conditions`, `verify.resample` into a `Reference`, `design`, `_batched`, the same keys, `reset` and reductions. It takes our knots instead of the library's. For motion 0, the stored motion, every one of the 10 `TrialStats` arrays is identical to `run_trials`' on seed 1 (`validate_LB.json`):
- L, net (1,1,-1), T 2.5, seed `slower:lower_n`: rate 0.370 (ours) = 0.370 (`run_trials`).
- B, net (1,1,1), T 2.5, seed `slower:linear`: rate 0.185 (ours) = 0.185 (`run_trials`).
The parallel scorer (`score_par.py`, spawned CPU workers with one XLA thread each) gives the same rates for motion 0.

## 2. Candidates

Candidates: 4 windings (`candidates(..., extended=True)`, one of each mirror pair; every link changes state, so extended adds none) x T in {2.0, 2.5, 3.0, 4.0, 5.0} x 7 guesses (`linear_guess`, and `wiggle` with 6 keys from crc32 of (case, net, T, i)) = 140 per case. Each candidate went through solve under MARGIN (90 s limit), polish (180 s limit), then `check` under MARGIN, on 6 workers using `batch`'s `_Workers` and `_worker_env`.

| | tried | solve ok | polish ok | verified | distinct (0.05 rad) | scored |
|---|---|---|---|---|---|---|
| L | 140 | 137 (3 infeasible) | 135 (2 wall time) | 135 | 112 (+ motion 0 = 113) | all 113 |
| B | 140 | 61 (76 infeasible, 2 wall time, 1 max iter) | 59 | 35 (24 failed the window check) | 21 (+ motion 0 = 22) | all 22 |

Generation took 9 min (L) and 17 min (B). Duplicates were judged on link angles resampled to a 501-point normalised-time grid; duplicates were dropped and the cheaper motion kept. No generated motion duplicated motion 0. In case B only winding (1,1,1) verified, apart from one (1,-1,1) motion at T 2.0. The alternatives in case L really are different: within one (net, T) cell they differ by 3 to 12 rad somewhere, so they are separate local optima. Knots: `motions_L.npz`, `motions_B.npz` (load with `common.load_motions`); all verified candidates: `gen_*.npz`; per-candidate log: `gen_*.json`.

Predictor columns (from the motion and nominal model only): cost = the planner's effort objective on the polished knots. F/v/x use = `Verdict.use`. win err = `Verdict.window_angle`. fb dem = max over reference ticks and links of |K_fb[k,1+i]| x 0.01 / f_max. CL logσ and OL logσ = log of the largest singular value of the product of (A_k - B_k K_k), and of A_k, over the reference. The state is scaled by the controller's error scales (lqg.cost: 0.2 m, 0.05 rad, 2 m/s, 1 rad/s, force 0.05 f_max) because singular values in mixed units are arbitrary; that scaling is my choice. Predictors marked * are mine: OL win* and CL win* = the largest such log-gain over any 0.25 s window, stride 25 ms; travel* = the integral of |relative joint rate|, summed over joints, in rad; peak φ̇* = peak relative joint rate, rad/s; also OL logσ/s, fb mean (time-mean of the per-tick largest demand) and t_div (open-loop divergence time from `check`).

## 3. Motions sorted by rate (seed 1)

fail columns: plant failed during reference / settle / hold, and band failures; s7 = seed-7 rate where re-scored. Full-precision tables with all columns: analysis_L.md, analysis_B.md.

### Case B (22 motions)

| # | net | T | guess | rate | fail ref/set/hold, band | s7 | cost | F/v/x use | win err mrad | fb dem | CL win* | OL win* | CL logσ | OL logσ | travel* | peak φ̇* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | +++ | 5 | w2 | 0.550 | 5/0/0, 85 | 0.500 | 0.0106 | 0.36/0.25/0.69 | 0.22 | 0.76 | 3.10 | 6.83 | -2.82 | 46.7 | 19.6 | 12.3 |
| 1 | +++ | 5 | w3 | 0.545 | 4/1/0, 86 | 0.500 | 0.0106 | 0.36/0.25/0.69 | 0.11 | 0.76 | 3.10 | 6.83 | -2.80 | 46.7 | 19.4 | 12.2 |
| 3 | +++ | 5 | w5 | 0.545 | 3/0/0, 88 | 0.525 | 0.0141 | 0.36/0.30/0.70 | 0.27 | 0.76 | 3.10 | 6.83 | -2.09 | 70.4 | 11.0 | 10.3 |
| 8 | +++ | 5 | w1 | 0.545 | 5/0/0, 86 | 0.525 | 0.0141 | 0.37/0.29/0.70 | 0.20 | 0.76 | 3.10 | 6.83 | -2.05 | 71.6 | 10.9 | 10.2 |
| 4 | +++ | 5 | linear | 0.540 | 4/0/0, 88 |  | 0.0141 | 0.35/0.30/0.70 | 0.10 | 0.76 | 3.10 | 6.83 | -2.03 | 71.8 | 11.1 | 10.4 |
| 6 | +++ | 5 | w0 | 0.540 | 4/0/0, 88 |  | 0.0141 | 0.37/0.30/0.70 | 0.16 | 0.76 | 3.10 | 6.83 | -2.05 | 71.7 | 11.0 | 10.2 |
| 15 | +++ | 2.5 | w2 | 0.535 | 0/4/0, 89 |  | 0.0279 | 0.65/0.47/0.70 | 0.23 | 0.77 | 3.22 | 6.82 | 0.79 | 23.9 | 9.0 | 8.4 |
| 19 | +++ | 2.5 | w0 | 0.530 | 1/1/0, 92 |  | 0.0327 | 0.76/0.56/0.70 | 0.29 | 0.77 | 3.20 | 6.84 | 0.77 | 32.6 | 6.9 | 6.7 |
| 16 | +++ | 2.5 | w4 | 0.515 | 1/2/0, 94 |  | 0.0325 | 0.76/0.56/0.70 | 0.23 | 0.77 | 3.19 | 6.84 | 0.75 | 35.4 | 6.9 | 6.7 |
| 17 | +++ | 2.5 | w3 | 0.515 | 2/1/0, 94 |  | 0.0325 | 0.76/0.56/0.70 | 0.25 | 0.77 | 3.18 | 6.84 | 0.75 | 35.7 | 7.0 | 6.7 |
| 18 | +++ | 2.5 | w5 | 0.515 | 2/1/0, 94 |  | 0.0325 | 0.76/0.56/0.70 | 0.20 | 0.77 | 3.20 | 6.84 | 0.76 | 34.7 | 6.8 | 6.7 |
| 7 | +++ | 4 | w5 | 0.510 | 4/0/0, 94 |  | 0.0141 | 0.36/0.31/0.70 | 0.25 | 0.76 | 3.10 | 6.83 | -1.15 | 45.1 | 11.2 | 10.4 |
| 10 | +++ | 4 | w2 | 0.510 | 0/1/0, 97 |  | 0.0141 | 0.37/0.31/0.70 | 0.11 | 0.76 | 3.10 | 6.83 | -0.89 | 45.3 | 11.6 | 12.4 |
| 9 | +++ | 4 | w1 | 0.505 | 1/0/0, 98 |  | 0.0141 | 0.36/0.31/0.70 | 0.15 | 0.76 | 3.10 | 6.83 | -0.87 | 45.6 | 11.8 | 12.5 |
| 20 | +++ | 2 | w2 | 0.505 | 0/3/0, 96 |  | 0.0346 | 0.75/0.56/0.70 | 0.33 | 0.77 | 3.21 | 6.82 | 1.18 | 23.9 | 7.5 | 7.1 |
| 5 | +++ | 4 | w4 | 0.500 | 4/0/0, 96 |  | 0.0141 | 0.36/0.31/0.70 | 0.26 | 0.76 | 3.10 | 6.83 | -1.12 | 45.1 | 11.4 | 10.5 |
| 11 | +++ | 3 | w1 | 0.500 | 0/1/0, 99 |  | 0.0158 | 0.41/0.29/0.68 | 0.24 | 0.76 | 3.10 | 6.82 | 0.07 | 22.5 | 11.5 | 11.6 |
| 12 | +++ | 3 | w5 | 0.495 | 0/1/0, 100 |  | 0.0158 | 0.41/0.28/0.68 | 0.28 | 0.76 | 3.12 | 6.82 | 0.07 | 22.4 | 11.5 | 11.6 |
| 13 | +++ | 3 | linear | 0.290 | 5/81/1, 55 | 0.305 | 0.0171 | 0.50/0.36/0.61 | 0.59 | 2.74 | 4.16 | 6.83 | 0.26 | 26.6 | 17.3 | 34.4 |
| 14 | +++ | 3 | w2 | 0.290 | 6/83/0, 53 | 0.305 | 0.0172 | 0.50/0.36/0.57 | 0.40 | 2.75 | 4.21 | 6.83 | 0.26 | 27.2 | 17.0 | 33.4 |
| 0 | +++ | 2.5 | library | 0.185 | 70/64/0, 29 | 0.170 | 0.0264 | 0.69/0.53/0.70 | 0.11 | 3.33 | 4.53 | 6.82 | 0.78 | 25.3 | 13.3 | 16.3 |
| 21 | +-+ | 2 | w0 | 0.005 | 48/149/0, 2 | 0.000 | 0.3727 | 0.80/0.72/0.67 | 1.91 | 5.64 | 4.97 | 8.37 | 1.22 | 25.9 | 40.6 | 58.2 |

### Case L (113 motions)

| # | net | T | guess | rate | fail ref/set/hold, band | s7 | cost | F/v/x use | win err mrad | fb dem | CL win* | OL win* | CL logσ | OL logσ | travel* | peak φ̇* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 12 | +++ | 4 | w2 | 1.000 | 0/0/0, 0 | 1.000 | 0.0123 | 0.29/0.18/0.27 | 0.60 | 0.34 | 2.84 | 4.01 | -0.61 | 36.4 | 17.9 | 10.8 |
| 13 | +++ | 4 | w3 | 1.000 | 0/0/0, 0 | 1.000 | 0.0123 | 0.30/0.18/0.27 | 0.39 | 0.30 | 2.81 | 3.99 | -0.61 | 36.5 | 17.9 | 10.8 |
| 14 | +++ | 4 | linear | 1.000 | 0/0/0, 0 | 1.000 | 0.0123 | 0.29/0.18/0.25 | 0.35 | 0.31 | 2.81 | 3.99 | -0.58 | 36.4 | 17.8 | 10.8 |
| 19 | +++ | 3 | linear | 0.995 | 1/0/0, 0 |  | 0.0169 | 0.36/0.27/0.38 | 0.25 | 0.55 | 3.08 | 4.10 | 0.49 | 24.8 | 13.2 | 10.3 |
| 30 | +++ | 2 | w0 | 0.995 | 0/0/0, 1 |  | 0.0273 | 0.56/0.37/0.33 | 0.24 | 0.34 | 2.92 | 3.52 | 1.39 | 18.8 | 7.2 | 9.7 |
| 31 | +++ | 2 | w3 | 0.995 | 0/0/0, 1 |  | 0.0273 | 0.56/0.37/0.33 | 0.30 | 0.34 | 2.92 | 3.53 | 1.39 | 18.8 | 7.2 | 9.7 |
| 5 | +++ | 5 | w3 | 0.990 | 0/0/0, 2 |  | 0.0096 | 0.27/0.18/0.28 | 0.42 | 0.32 | 2.79 | 3.89 | -2.05 | 45.8 | 25.4 | 11.4 |
| 24 | +++ | 2.5 | w0 | 0.990 | 0/0/0, 2 |  | 0.0242 | 0.47/0.30/0.51 | 0.38 | 0.38 | 2.81 | 3.61 | 0.95 | 23.4 | 8.6 | 10.2 |
| 25 | +++ | 2.5 | w2 | 0.990 | 0/0/0, 2 |  | 0.0242 | 0.48/0.29/0.49 | 0.44 | 0.38 | 2.85 | 3.58 | 0.94 | 23.4 | 8.6 | 10.3 |
| 26 | +++ | 2.5 | w4 | 0.985 | 0/0/0, 3 |  | 0.0247 | 0.50/0.31/0.48 | 0.12 | 0.39 | 2.87 | 3.56 | 0.98 | 23.4 | 8.4 | 10.1 |
| 6 | +++ | 5 | w0 | 0.980 | 0/0/0, 4 |  | 0.0101 | 0.23/0.16/0.24 | 0.36 | 0.31 | 2.84 | 3.96 | -1.86 | 46.0 | 23.4 | 11.3 |
| 7 | +++ | 5 | w2 | 0.980 | 0/0/0, 4 |  | 0.0101 | 0.23/0.17/0.24 | 0.36 | 0.31 | 2.85 | 3.97 | -1.88 | 45.9 | 23.1 | 11.2 |
| 9 | +++ | 5 | w4 | 0.980 | 0/0/0, 4 |  | 0.0102 | 0.24/0.16/0.22 | 0.32 | 0.31 | 2.80 | 3.94 | -1.83 | 46.0 | 23.0 | 11.2 |
| 72 | +-+ | 2 | w5 | 0.970 | 6/0/0, 0 |  | 0.0789 | 0.80/0.65/0.70 | 0.68 | 1.04 | 3.67 | 3.80 | 1.13 | 16.1 | 32.0 | 61.9 |
| 90 | +-- | 2 | w1 | 0.965 | 0/7/0, 0 |  | 0.1098 | 0.80/0.62/0.70 | 0.21 | 0.69 | 3.04 | 4.70 | 1.20 | 19.5 | 31.9 | 36.5 |
| 29 | +-+ | 3 | w2 | 0.960 | 6/0/0, 2 |  | 0.0273 | 0.39/0.32/0.56 | 0.37 | 0.67 | 3.23 | 4.78 | 0.23 | 27.1 | 34.6 | 22.4 |
| 76 | +-- | 2 | w2 | 0.940 | 1/10/0, 1 |  | 0.0845 | 0.80/0.60/0.67 | 0.40 | 0.62 | 3.26 | 4.55 | 1.22 | 19.4 | 30.8 | 36.0 |
| 22 | +++ | 4 | w5 | 0.915 | 16/1/0, 0 |  | 0.0230 | 0.31/0.22/0.45 | 0.36 | 0.56 | 2.95 | 4.30 | -1.06 | 36.5 | 31.1 | 15.5 |
| 93 | ++- | 2 | w2 | 0.900 | 15/4/0, 1 |  | 0.1251 | 0.80/0.63/0.61 | 0.54 | 0.39 | 3.39 | 3.85 | 1.62 | 16.6 | 32.6 | 30.5 |
| 65 | +-- | 2.5 | w5 | 0.855 | 23/5/0, 1 |  | 0.0748 | 0.80/0.62/0.70 | 0.34 | 1.56 | 4.13 | 4.74 | 0.89 | 24.4 | 31.1 | 13.4 |
| 107 | +-- | 2.5 | w4 | 0.855 | 24/5/0, 0 |  | 0.2003 | 0.80/0.68/0.70 | 0.52 | 0.96 | 3.21 | 4.23 | 1.10 | 23.9 | 34.6 | 28.7 |
| 42 | ++- | 2 | linear | 0.850 | 27/3/0, 0 |  | 0.0463 | 0.68/0.43/0.54 | 0.17 | 0.28 | 3.05 | 3.86 | 1.28 | 16.5 | 14.8 | 22.8 |
| 61 | +++ | 2 | w4 | 0.850 | 23/7/0, 0 |  | 0.0730 | 0.62/0.50/0.50 | 0.44 | 0.54 | 3.16 | 3.84 | 0.39 | 18.5 | 14.6 | 10.7 |
| 4 | +-+ | 3 | linear | 0.825 | 35/0/0, 0 |  | 0.0082 | 0.27/0.19/0.35 | 0.42 | 0.55 | 3.32 | 3.77 | 0.55 | 25.0 | 22.7 | 46.1 |
| 58 | ++- | 3 | w4 | 0.820 | 30/3/0, 3 |  | 0.0694 | 0.80/0.63/0.70 | 0.17 | 0.98 | 3.54 | 4.94 | -0.16 | 25.6 | 34.8 | 16.7 |
| 40 | +++ | 2.5 | w5 | 0.810 | 36/1/0, 1 |  | 0.0439 | 0.68/0.47/0.58 | 0.24 | 0.49 | 2.83 | 4.08 | 0.15 | 23.4 | 22.4 | 15.5 |
| 41 | +++ | 2.5 | w1 | 0.810 | 37/0/0, 1 |  | 0.0439 | 0.68/0.47/0.58 | 0.16 | 0.49 | 2.82 | 4.08 | 0.15 | 23.4 | 22.3 | 15.4 |
| 95 | +-- | 3 | w4 | 0.810 | 32/3/0, 3 |  | 0.1835 | 0.80/0.70/0.70 | 0.83 | 1.59 | 4.20 | 4.77 | 0.10 | 28.8 | 41.8 | 19.1 |
| 109 | +-- | 2.5 | w2 | 0.810 | 37/1/0, 0 |  | 0.2013 | 0.80/0.67/0.70 | 0.34 | 1.06 | 3.21 | 4.24 | 1.11 | 24.0 | 33.6 | 27.5 |
| 79 | ++- | 2.5 | w4 | 0.800 | 34/5/0, 1 |  | 0.0913 | 0.80/0.65/0.70 | 0.45 | 1.04 | 3.57 | 4.69 | 1.25 | 21.4 | 30.0 | 17.8 |
| 27 | +-+ | 2.5 | w2 | 0.790 | 34/5/0, 3 |  | 0.0251 | 0.51/0.37/0.37 | 0.26 | 0.60 | 3.68 | 3.55 | 0.80 | 18.0 | 23.9 | 42.5 |
| 82 | ++- | 2.5 | w2 | 0.785 | 2/38/0, 3 |  | 0.0995 | 0.76/0.63/0.67 | 0.27 | 0.73 | 3.52 | 3.93 | 0.96 | 22.1 | 26.8 | 16.1 |
| 55 | ++- | 4 | w2 | 0.770 | 39/5/0, 2 |  | 0.0662 | 0.80/0.63/0.70 | 0.43 | 1.14 | 3.12 | 5.18 | -1.45 | 33.6 | 46.6 | 25.9 |
| 64 | +-+ | 2 | w1 | 0.765 | 41/6/0, 0 |  | 0.0738 | 0.80/0.61/0.67 | 0.38 | 0.61 | 3.20 | 3.82 | 1.32 | 14.0 | 42.8 | 42.1 |
| 71 | ++- | 3 | linear | 0.765 | 45/2/0, 0 |  | 0.0786 | 0.80/0.63/0.70 | 0.34 | 0.69 | 3.02 | 4.80 | -0.00 | 25.3 | 38.5 | 25.2 |
| 63 | +-+ | 3 | w3 | 0.710 | 51/7/0, 0 |  | 0.0733 | 0.80/0.59/0.67 | 0.37 | 0.93 | 3.65 | 4.19 | -0.02 | 23.5 | 32.9 | 53.9 |
| 45 | ++- | 2.5 | w0 | 0.705 | 42/15/0, 2 |  | 0.0480 | 0.71/0.48/0.53 | 0.21 | 1.13 | 3.72 | 4.45 | 0.46 | 22.2 | 24.1 | 11.8 |
| 67 | ++- | 2 | w3 | 0.695 | 16/44/0, 1 |  | 0.0761 | 0.67/0.49/0.43 | 0.17 | 0.94 | 3.53 | 3.94 | 0.96 | 17.2 | 20.9 | 14.9 |
| 23 | +-+ | 2 | linear | 0.665 | 62/5/0, 0 |  | 0.0233 | 0.51/0.36/0.43 | 0.34 | 0.42 | 3.22 | 3.42 | 1.54 | 13.7 | 19.4 | 42.8 |
| 16 | +++ | 3 | w2 | 0.660 | 68/0/0, 0 |  | 0.0143 | 0.23/0.18/0.29 | 0.36 | 0.55 | 4.01 | 4.56 | 0.43 | 29.3 | 19.1 | 12.7 |
| 102 | +-- | 2.5 | w0 | 0.660 | 68/0/0, 0 |  | 0.1973 | 0.80/0.67/0.67 | 0.67 | 1.35 | 3.32 | 4.30 | 1.08 | 24.4 | 31.4 | 24.4 |
| 46 | ++- | 5 | w3 | 0.620 | 47/28/0, 1 |  | 0.0582 | 0.80/0.63/0.70 | 0.22 | 0.82 | 3.19 | 5.21 | -3.08 | 38.5 | 52.3 | 21.4 |
| 69 | +-- | 2.5 | linear | 0.615 | 54/22/0, 1 |  | 0.0775 | 0.80/0.63/0.70 | 0.42 | 1.01 | 3.85 | 4.74 | 0.88 | 25.5 | 29.9 | 13.7 |
| 36 | +++ | 3 | w5 | 0.605 | 79/0/0, 0 |  | 0.0358 | 0.55/0.36/0.35 | 0.49 | 0.96 | 3.39 | 4.42 | -0.12 | 28.2 | 26.1 | 14.9 |
| 37 | +++ | 3 | w4 | 0.605 | 79/0/0, 0 |  | 0.0358 | 0.55/0.36/0.35 | 0.43 | 0.96 | 3.50 | 4.41 | -0.12 | 28.2 | 26.1 | 14.9 |
| 83 | ++- | 2.5 | linear | 0.605 | 39/38/0, 2 |  | 0.0997 | 0.80/0.61/0.62 | 0.32 | 0.56 | 3.25 | 4.25 | 1.23 | 20.8 | 29.4 | 19.7 |
| 98 | ++- | 2 | w5 | 0.590 | 61/20/0, 1 |  | 0.1929 | 0.80/0.65/0.52 | 0.24 | 1.27 | 3.62 | 4.66 | 0.95 | 16.0 | 22.7 | 22.9 |
| 68 | ++- | 2 | w1 | 0.565 | 18/68/0, 1 |  | 0.0765 | 0.64/0.53/0.52 | 0.26 | 1.33 | 3.52 | 3.88 | 0.67 | 19.0 | 19.5 | 14.8 |
| 39 | ++- | 3 | w0 | 0.560 | 85/3/0, 0 |  | 0.0422 | 0.69/0.49/0.70 | 0.25 | 0.97 | 3.15 | 4.59 | -0.25 | 25.9 | 30.4 | 25.2 |
| 75 | ++- | 3 | w2 | 0.555 | 60/27/0, 2 |  | 0.0822 | 0.80/0.65/0.70 | 0.14 | 0.85 | 3.32 | 4.76 | 0.80 | 23.8 | 36.7 | 20.4 |
| 66 | +++ | 2 | w5 | 0.525 | 82/13/0, 0 |  | 0.0750 | 0.64/0.53/0.52 | 0.37 | 0.77 | 3.67 | 3.67 | 0.43 | 16.8 | 17.3 | 10.6 |
| 47 | +-+ | 4 | w3 | 0.490 | 102/0/0, 0 |  | 0.0585 | 0.80/0.62/0.70 | 0.21 | 0.32 | 2.92 | 3.93 | -0.07 | 32.4 | 44.5 | 42.8 |
| 48 | ++- | 5 | w4 | 0.490 | 50/50/0, 2 |  | 0.0588 | 0.80/0.63/0.70 | 0.39 | 0.73 | 3.35 | 5.23 | -2.37 | 39.0 | 56.9 | 21.2 |
| 89 | ++- | 2 | w0 | 0.480 | 33/70/0, 1 |  | 0.1077 | 0.80/0.64/0.70 | 0.52 | 1.81 | 3.87 | 4.60 | 1.65 | 18.2 | 27.9 | 19.6 |
| 70 | +-+ | 2.5 | w1 | 0.460 | 77/31/0, 0 |  | 0.0776 | 0.80/0.62/0.70 | 0.20 | 0.74 | 3.57 | 4.10 | 0.44 | 23.6 | 35.5 | 32.2 |
| 111 | +-- | 2 | linear | 0.460 | 57/48/0, 3 |  | 0.3650 | 0.80/0.71/0.70 | 0.25 | 1.14 | 3.92 | 4.59 | 1.66 | 19.3 | 35.5 | 17.8 |
| 11 | +-+ | 4 | w5 | 0.455 | 100/9/0, 0 |  | 0.0123 | 0.35/0.28/0.50 | 0.20 | 0.85 | 3.47 | 4.64 | -0.90 | 27.9 | 52.2 | 35.5 |
| 57 | ++- | 5 | linear | 0.455 | 48/58/0, 3 |  | 0.0690 | 0.80/0.63/0.70 | 0.21 | 0.72 | 3.12 | 5.19 | -1.73 | 38.1 | 65.7 | 20.8 |
| 110 | +-- | 4 | w3 | 0.450 | 109/0/0, 1 |  | 0.2230 | 0.80/0.71/0.70 | 0.44 | 2.02 | 4.30 | 4.79 | -0.36 | 39.3 | 37.8 | 18.1 |
| 44 | ++- | 2.5 | w1 | 0.435 | 82/31/0, 0 |  | 0.0475 | 0.69/0.48/0.62 | 0.19 | 1.09 | 3.56 | 4.32 | 0.20 | 24.1 | 23.2 | 12.7 |
| 49 | +-+ | 5 | linear | 0.420 | 114/1/0, 1 |  | 0.0600 | 0.66/0.54/0.70 | 0.51 | 1.15 | 3.67 | 4.15 | -1.42 | 38.6 | 42.5 | 30.7 |
| 94 | +-- | 3 | w5 | 0.420 | 116/0/0, 0 |  | 0.1343 | 0.80/0.61/0.70 | 0.44 | 2.96 | 4.63 | 4.61 | 0.84 | 27.4 | 37.7 | 30.4 |
| 101 | +-- | 5 | w4 | 0.420 | 116/0/0, 0 |  | 0.1970 | 0.80/0.71/0.70 | 0.50 | 0.96 | 3.42 | 5.35 | -1.57 | 51.6 | 46.7 | 22.4 |
| 88 | +-- | 5 | linear | 0.405 | 118/0/0, 1 |  | 0.1076 | 0.80/0.62/0.70 | 0.32 | 2.22 | 4.36 | 5.03 | -1.29 | 47.1 | 43.5 | 14.5 |
| 51 | ++- | 4 | w1 | 0.400 | 43/75/0, 2 |  | 0.0602 | 0.80/0.64/0.70 | 0.26 | 1.10 | 3.58 | 5.26 | -1.96 | 31.3 | 47.4 | 19.5 |
| 87 | +-- | 5 | w1 | 0.400 | 120/0/0, 0 |  | 0.1057 | 0.80/0.62/0.70 | 0.33 | 2.19 | 4.42 | 5.07 | -1.25 | 47.5 | 44.2 | 14.7 |
| 50 | ++- | 4 | linear | 0.395 | 41/78/0, 2 |  | 0.0601 | 0.80/0.64/0.70 | 0.23 | 1.09 | 3.66 | 5.21 | -1.83 | 31.6 | 46.7 | 19.4 |
| 73 | ++- | 4 | w3 | 0.395 | 118/3/0, 0 |  | 0.0793 | 0.80/0.63/0.70 | 0.23 | 0.72 | 3.51 | 4.77 | -1.33 | 35.2 | 46.6 | 25.1 |
| 74 | +-+ | 2.5 | linear | 0.385 | 112/11/0, 0 |  | 0.0801 | 0.80/0.58/0.70 | 0.16 | 0.67 | 3.48 | 4.98 | 0.55 | 18.5 | 35.7 | 33.1 |
| 103 | +-- | 3 | w2 | 0.380 | 120/4/0, 0 |  | 0.1977 | 0.80/0.70/0.70 | 0.23 | 2.13 | 4.23 | 4.75 | 0.57 | 26.5 | 32.5 | 18.5 |
| 0 | ++- | 2.5 | library | 0.370 | 125/1/0, 0 | 0.425 | 0.0132 | 0.28/0.21/0.30 | 0.24 | 0.95 | 4.22 | 4.36 | 0.84 | 22.8 | 18.2 | 12.1 |
| 38 | ++- | 3 | w5 | 0.370 | 62/62/0, 2 |  | 0.0410 | 0.70/0.49/0.60 | 0.36 | 0.59 | 3.40 | 4.43 | -0.34 | 23.7 | 28.6 | 19.1 |
| 62 | ++- | 4 | w5 | 0.370 | 126/0/0, 0 |  | 0.0731 | 0.80/0.63/0.70 | 0.44 | 1.10 | 3.64 | 5.02 | -1.39 | 28.5 | 49.2 | 16.7 |
| 86 | +-- | 2.5 | w1 | 0.365 | 85/42/0, 0 |  | 0.1052 | 0.72/0.60/0.45 | 0.24 | 2.93 | 4.49 | 4.62 | 0.21 | 20.9 | 33.9 | 35.8 |
| 91 | +-- | 4 | linear | 0.365 | 127/0/0, 0 |  | 0.1146 | 0.80/0.62/0.70 | 0.31 | 2.15 | 4.26 | 4.89 | -0.53 | 38.4 | 41.1 | 21.5 |
| 92 | ++- | 2.5 | w5 | 0.365 | 94/32/0, 1 |  | 0.1220 | 0.80/0.69/0.66 | 0.15 | 2.00 | 4.03 | 4.56 | 1.22 | 20.5 | 32.4 | 20.2 |
| 3 | +-- | 4 | w5 | 0.360 | 128/0/0, 0 |  | 0.0074 | 0.17/0.13/0.27 | 0.32 | 1.10 | 3.50 | 4.20 | -0.70 | 35.7 | 41.3 | 30.9 |
| 97 | +-- | 4 | w1 | 0.340 | 132/0/0, 0 |  | 0.1900 | 0.80/0.62/0.66 | 0.24 | 2.91 | 4.67 | 4.67 | -0.22 | 32.3 | 45.8 | 26.4 |
| 17 | +-+ | 4 | w0 | 0.315 | 102/35/0, 0 |  | 0.0154 | 0.33/0.27/0.45 | 0.47 | 0.86 | 4.11 | 4.29 | -1.43 | 21.3 | 59.1 | 38.4 |
| 99 | +-- | 5 | w3 | 0.310 | 138/0/0, 0 |  | 0.1936 | 0.80/0.71/0.70 | 0.22 | 2.48 | 3.82 | 5.51 | -2.29 | 52.0 | 48.4 | 22.6 |
| 106 | +-- | 4 | w2 | 0.290 | 142/0/0, 0 |  | 0.1994 | 0.80/0.71/0.70 | 0.16 | 2.54 | 4.57 | 5.24 | -0.65 | 37.8 | 40.6 | 16.2 |
| 15 | +-+ | 3 | w1 | 0.265 | 137/10/0, 0 |  | 0.0125 | 0.30/0.20/0.20 | 0.16 | 0.63 | 3.35 | 3.98 | 0.32 | 23.3 | 29.3 | 37.6 |
| 105 | +-- | 4 | w4 | 0.265 | 147/0/0, 0 |  | 0.1993 | 0.80/0.71/0.70 | 0.29 | 2.55 | 4.59 | 5.24 | -0.65 | 37.8 | 40.6 | 16.1 |
| 81 | +-+ | 2.5 | w0 | 0.260 | 124/24/0, 0 |  | 0.0938 | 0.71/0.55/0.69 | 0.41 | 2.06 | 4.37 | 5.01 | 0.75 | 19.2 | 39.8 | 43.4 |
| 96 | +-+ | 2 | w3 | 0.255 | 65/84/0, 0 |  | 0.1863 | 0.80/0.51/0.37 | 0.17 | 0.64 | 3.64 | 4.33 | 1.41 | 18.5 | 39.6 | 34.6 |
| 100 | +-- | 5 | w0 | 0.255 | 149/0/0, 0 |  | 0.1951 | 0.80/0.71/0.70 | 0.35 | 2.13 | 3.70 | 5.45 | -2.25 | 52.4 | 48.8 | 21.5 |
| 59 | ++- | 5 | w2 | 0.230 | 116/37/0, 1 |  | 0.0713 | 0.80/0.63/0.70 | 0.22 | 1.13 | 4.30 | 4.79 | -1.96 | 40.7 | 58.5 | 19.7 |
| 56 | +-+ | 4 | linear | 0.225 | 155/0/0, 0 |  | 0.0666 | 0.66/0.54/0.70 | 0.36 | 1.35 | 4.05 | 4.14 | -1.31 | 30.3 | 48.6 | 33.1 |
| 21 | +-+ | 2.5 | w3 | 0.215 | 81/75/0, 1 |  | 0.0225 | 0.37/0.30/0.34 | 0.23 | 1.04 | 3.57 | 3.75 | 0.91 | 19.2 | 25.6 | 48.6 |
| 60 | +-- | 2.5 | w3 | 0.210 | 129/29/0, 0 |  | 0.0729 | 0.80/0.61/0.70 | 0.63 | 1.31 | 3.70 | 4.93 | 0.85 | 23.2 | 31.9 | 31.2 |
| 85 | +-+ | 5 | w5 | 0.210 | 156/1/0, 1 |  | 0.1037 | 0.80/0.63/0.70 | 0.37 | 1.04 | 3.60 | 5.12 | -2.02 | 42.9 | 79.7 | 58.2 |
| 104 | +-+ | 2 | w4 | 0.200 | 125/35/0, 0 |  | 0.1986 | 0.80/0.52/0.42 | 0.35 | 1.96 | 3.58 | 4.54 | 0.96 | 15.9 | 33.1 | 42.6 |
| 43 | ++- | 3 | w1 | 0.195 | 152/9/0, 0 |  | 0.0468 | 0.64/0.53/0.70 | 0.22 | 2.02 | 4.52 | 4.30 | 0.50 | 25.6 | 32.9 | 21.0 |
| 18 | +-+ | 5 | w3 | 0.190 | 161/0/0, 1 |  | 0.0160 | 0.26/0.19/0.47 | 0.19 | 1.17 | 4.34 | 4.00 | -1.34 | 39.3 | 63.3 | 28.9 |
| 32 | +-+ | 3 | w0 | 0.175 | 110/55/0, 0 |  | 0.0275 | 0.45/0.37/0.47 | 0.12 | 1.51 | 3.77 | 3.85 | -1.60 | 22.1 | 50.2 | 59.8 |
| 20 | +-+ | 2.5 | w4 | 0.150 | 159/11/0, 0 |  | 0.0185 | 0.50/0.32/0.48 | 0.49 | 0.89 | 3.53 | 4.35 | 0.62 | 17.9 | 30.5 | 38.9 |
| 2 | +++ | 5 | w5 | 0.135 | 171/0/0, 2 |  | 0.0072 | 0.16/0.10/0.20 | 0.34 | 1.72 | 4.45 | 4.25 | -1.65 | 46.1 | 37.2 | 24.4 |
| 8 | ++- | 4 | w0 | 0.135 | 173/0/0, 0 |  | 0.0102 | 0.26/0.21/0.33 | 0.43 | 1.20 | 4.33 | 4.43 | -0.75 | 38.2 | 29.9 | 12.2 |
| 28 | +-+ | 2 | w0 | 0.130 | 2/170/0, 2 |  | 0.0258 | 0.40/0.32/0.47 | 0.31 | 1.02 | 4.14 | 3.49 | 1.41 | 15.4 | 27.2 | 35.3 |
| 33 | +-+ | 4 | w4 | 0.125 | 169/5/0, 1 |  | 0.0322 | 0.35/0.28/0.41 | 0.39 | 1.03 | 4.11 | 4.75 | -1.53 | 29.8 | 58.0 | 49.0 |
| 108 | +-- | 5 | w5 | 0.125 | 175/0/0, 0 |  | 0.2010 | 0.80/0.71/0.70 | 0.32 | 2.08 | 4.10 | 5.35 | -1.20 | 52.4 | 61.4 | 27.9 |
| 54 | +-+ | 5 | w4 | 0.110 | 178/0/0, 0 |  | 0.0635 | 0.66/0.54/0.70 | 0.42 | 1.14 | 3.47 | 4.60 | -1.51 | 41.2 | 44.4 | 52.4 |
| 52 | +-+ | 3 | w5 | 0.105 | 42/137/0, 0 |  | 0.0628 | 0.66/0.47/0.54 | 0.29 | 2.14 | 3.68 | 4.70 | -0.79 | 20.7 | 55.5 | 42.5 |
| 80 | +-- | 2 | w3 | 0.105 | 148/31/0, 0 |  | 0.0920 | 0.80/0.61/0.65 | 0.38 | 2.80 | 4.53 | 4.60 | 1.71 | 18.8 | 32.7 | 34.4 |
| 1 | ++- | 5 | w1 | 0.100 | 177/3/0, 0 |  | 0.0066 | 0.26/0.21/0.35 | 0.24 | 1.14 | 4.27 | 4.53 | -1.65 | 41.8 | 42.9 | 21.5 |
| 10 | ++- | 5 | w0 | 0.100 | 179/0/0, 1 |  | 0.0108 | 0.27/0.21/0.54 | 0.25 | 1.31 | 4.46 | 4.31 | -1.74 | 43.6 | 45.2 | 20.5 |
| 112 | +-+ | 4 | w2 | 0.100 | 177/3/0, 0 |  | 0.5070 | 0.80/0.73/0.70 | 0.37 | 1.54 | 4.02 | 6.58 | -1.66 | 38.8 | 71.6 | 44.2 |
| 84 | +-+ | 5 | w0 | 0.095 | 181/0/0, 0 |  | 0.1024 | 0.80/0.63/0.70 | 0.26 | 1.13 | 3.49 | 4.91 | -2.00 | 43.7 | 59.4 | 56.5 |
| 35 | ++- | 5 | w5 | 0.075 | 185/0/0, 0 |  | 0.0334 | 0.36/0.27/0.40 | 0.34 | 1.15 | 4.45 | 4.38 | -1.51 | 40.8 | 53.8 | 24.7 |
| 34 | +-+ | 2.5 | w5 | 0.065 | 124/63/0, 0 | 0.025 | 0.0323 | 0.54/0.40/0.36 | 0.29 | 1.18 | 4.33 | 4.27 | 1.02 | 16.4 | 28.0 | 40.9 |
| 78 | +-+ | 3 | w4 | 0.065 | 181/6/0, 0 | 0.120 | 0.0882 | 0.80/0.60/0.69 | 0.38 | 1.44 | 4.04 | 4.10 | 0.39 | 26.9 | 35.8 | 52.0 |
| 53 | +-+ | 5 | w1 | 0.050 | 189/0/0, 1 | 0.100 | 0.0635 | 0.66/0.54/0.70 | 0.32 | 1.15 | 3.46 | 5.00 | -1.35 | 42.6 | 41.9 | 49.1 |
| 77 | +-+ | 4 | w1 | 0.015 | 193/4/0, 0 | 0.000 | 0.0871 | 0.80/0.63/0.70 | 0.58 | 1.37 | 4.34 | 4.16 | -0.88 | 30.0 | 71.1 | 58.2 |

## 4. Spread

| | motions | min | median | max | motion 0 | alternatives better / worse than motion 0 |
|---|---|---|---|---|---|---|
| L | 113 | 0.015 | 0.455 | 1.000 (#12, #13, #14: net +++, T 4) | 0.370 (68th of 113) | 70 / 40 (2 equal); 19 at 0.90 or more |
| B | 22 | 0.005 | 0.512 | 0.550 (#2: +++, T 5) | 0.185 (21st of 22) | 20 / 1 |

The best motion beats the stored one by +0.63 in L (1.000 against 0.370) and by +0.365 in B (0.550 against 0.185). With 200 trials the binomial standard error is about 0.035 at p = 0.5, so both gaps are far outside noise. In B, 18 motions sit at 0.495 to 0.55, which is within noise of one another. Their failures are almost all band failures in the hold (85 to 100 of 200 trials hold with an error over 5° without the plant failing), and that happens whatever the motion. B's ceiling of about 0.55 therefore comes from holding 111 on that rig, not from the motion. In L, failures of bad motions are plant failures during the reference (`fail_ref`). In both cases the stored motion is the cheapest one found for its (net, T) cell (L 0.0132 against at least 0.0475 for alternatives in the cell; B 0.0264 against at least 0.0279), and it tracks worse than most alternatives.

## 5. Seed-7 re-scores (200 trials)

| case | motion | seed 1 | seed 7 |
|---|---|---|---|
| L best | 13 / 12 / 14 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| L stored | 0 | 0.370 | 0.425 |
| L worst | 78 / 34 / 53 / 77 | 0.065 / 0.065 / 0.050 / 0.015 | 0.120 / 0.025 / 0.100 / 0.000 |
| B best | 2 / 1 / 8 / 3 | 0.550 / 0.545 / 0.545 / 0.545 | 0.500 / 0.500 / 0.525 / 0.525 |
| B worst | 13 / 14 / 0 / 21 | 0.290 / 0.290 / 0.185 / 0.005 | 0.305 / 0.305 / 0.170 / 0.000 |

Ties at the edges were all included. The ranking holds on the new draws: the best and worst groups move by at most 0.07 and do not come close to each other.

## 6. Predictors

Spearman rho against the seed-1 rate (full lists in `analysis_L.md` and `analysis_B.md`):

| predictor | L (n = 113) | B (n = 22) |
|---|---|---|
| T | -0.31 | +0.58 |
| cost | -0.17 (p 0.07) | -0.51 |
| F / v / x use | -0.10 / -0.13 / -0.17 (n.s.) | -0.38 / -0.40 / +0.39 (p 0.06 to 0.08) |
| window error | +0.13 (n.s.) | -0.46 |
| fb demand | **-0.68** | -0.42 (p 0.054) |
| OL logσ (whole motion) | -0.20 | +0.69 |
| CL logσ (whole motion) | +0.31 | -0.60 |
| OL logσ/s* | +0.26 | +0.45 |
| OL 0.25 s window max* | -0.39 | +0.41 |
| CL 0.25 s window max* | **-0.71** | -0.43 |
| fb mean* | -0.29 | +0.46 |
| t_diverge* | -0.01 | +0.52 |
| joint travel* | -0.63 | -0.35 |
| peak relative joint rate* | -0.54 | -0.53 |

What a predictor would have picked (`select.py`; random pick averages 0.517 in L and 0.462 in B):

| rule | L pick | L mean of its top 11 (worst of the 11) | B pick |
|---|---|---|---|
| lowest cost (the planner's criterion) | #1: **0.100** | 0.549 (0.100) | #1: 0.545 |
| lowest fb demand | #42: 0.850 | 0.933 (0.490) | #5: 0.500 |
| lowest CL window max* | #5: 0.990 | 0.957 (0.810) | #5: 0.500 |
| lowest joint travel* | #31: 0.995 | 0.925 (0.525) | #18: 0.515 |

Thresholds: in L, the 18 motions with fb demand ≤ 0.5 average 0.912 (minimum 0.490) against 0.442 for the rest; the 16 with CL window max ≤ 3.0 average 0.932 (minimum 0.490). In B, fb demand ≤ 0.8 separates the two groups exactly. The 18 motions with fb demand 0.76 to 0.77 average 0.522 (minimum 0.495). The 4 with fb demand 2.7 to 5.6 (#13, #14, motion 0, #21) average 0.192. B's Spearman values mostly reflect noise in how the 18 good motions are ordered among themselves; the separation is the meaningful result.

Not just a proxy for winding or duration: within the 19 (net, T) cells of L that have 4 or more motions, fb demand correlates negatively with rate in all 19 (mean rho -0.56) and CL window max in 17 of 19 (mean -0.51). Cost does in only 11 of 19 (mean -0.18). fb demand and CL window max are strongly related (Spearman +0.83 in L, +0.96 in B); both come from the same LQR gains, so they are best read as one signal. A cross-check: fb demand for the stored L motion is 0.948, matching the 0.95 quoted in `lqg.py`'s comment for that reference.

Which predictors would have picked a good motion: fb demand and closed-loop window growth, both from the tracker's `design` on the nominal model, at a few seconds per motion. In L they pick motions at 0.85 to 0.99 where the planner's choice scores 0.37 and the cheapest motion 0.10. In B they reject all four bad motions. Peak force, speed and track use, the window error, the open-loop divergence time and the planner cost would not have helped. Lowest cost picks one of the worst motions in L. Reliability of this conclusion: the L correlations come from 113 motions with p < 1e-15 for both leading predictors, and they hold within cells. That is strong evidence for this transition on this rig. B gives only 22 motions in 2 well-separated clusters, so it supports the separation rule but not a fine ranking. Both are single transitions; nothing here shows the predictors generalise to other transitions or rigs.

## 7. What is and is not established

Established, for these two transitions:
- The hypothesis holds. Feasible, verified motions for the same transition on the same rig differ widely in how reliably the committed tracker follows them. In L, rates run from 0.015 to 1.000; 19 of 112 alternatives reach 0.90 or more, against 0.370 for the stored one. In B, rates run from 0.005 to 0.55; 20 of 21 alternatives beat the stored 0.185, and the best is about 3 times its rate. The ranking repeats on seed 7.
- In both cases the planner's stored motion is among the poor ones. Effort cost does not indicate trackability: the cheapest motion in L scores 0.100.
- A cheap, design-based measure picks good motions: the largest feedback demand per 0.01 rad of link error along the reference, or the closed-loop gain over 0.25 s windows.
- B's remaining failures, about 45% band failures in the hold, do not depend on the motion.

Not established:
- Whether this holds for other transitions, link counts and grades.
- Whether a selected motion stays good with 1000 trials and more seeds. Only seeds 1 and 7 at 200 trials were run.
- Whether the predictors cause the failures or only accompany them.
- Whether the singular-value scaling I chose is the right one.
- Why fb demand matters. One guess: large gains amplify encoder noise, offsets and the friction mismatch (the controller's linearization has no Coulomb friction). It is not tested.
- The duplicate rule (0.05 rad on normalised time) counts local optima, not physically distinct strategies. Many L motions share winding and duration.

Next steps I would take:
1. Re-plan with selection. Generate several verified candidates per transition, as here, and keep the one with the lowest fb demand or CL window max instead of the cheapest. Rescore the whole three-link lab library for both variants on several seeds and 1000 trials.
2. If selection is not enough, add a trackability term to the NLP, for example a penalty on a smooth proxy of the feedback demand, and compare.
3. Separately, find out why the design B hold at 111 fails the band in about 45% of trials, since that caps case B at about 0.55 whatever the motion.

Deviations: the predictor scripts ran as single light processes alongside the parallel scorer, which used 6 workers, to save wall time. Generation and scoring never overlapped. Nothing was cut from the requested scope. Wall time was about 2 h 20 min.
