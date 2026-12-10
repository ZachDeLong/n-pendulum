"""Feedback and observer gains for the classical tracker (host side, NumPy float64).

The control is u = u_ff - K (z - z_ref); the filter is predict-then-correct with gain
L = S C^T (C S C^T + V)^-1, where S is the covariance of the prediction.
"""

import numpy as np
from scipy.linalg import solve_discrete_are

# error scales; cost weights are 1 / scale^2
Q_CART = 0.2           # m
Q_ANGLE = 0.05         # rad
Q_CART_RATE = 2.0      # m/s
Q_ANGLE_RATE = 1.0     # rad/s
Q_FORCE = 1e3          # fraction of f_max (so the applied-force state is almost free)
R_FORCE = 0.05         # fraction of f_max
# Task 5 tuning (three links, lab, joint friction 0.02, full realism, seed 0, 200 trials): Q_CART
# 0.05 -> 0.2, Q_CART_RATE 0.5 -> 2.0 and R_FORCE 0.3 -> 0.05 (the best of 13 candidates in the
# Task 5 report) took 000->111 from 0.600 to 0.875 and 010->101 from 0.190 to 0.325.  Measured
# with the committed values: the largest feedback a 0.01 rad link error asks for along these
# references is 0.79 and 0.95 of f_max (3.66 and 4.15 with the original ones); why the change helps
# is not established.  What it cost (final fix wave, 000->111, 64 trials, seed 7): the cart's peak
# excursion in the hold window of successful trials went from median 0.036 m, max 0.063 m to median
# 0.104 m, max 0.204 m.  The success rule does not look at the cart.
Q_ANGLE_HOLD = 0.01    # rad: the angle scale of the gain that holds the target after the reference
# Hold study (three links, lab, joint friction 0.02, 200 trials, seed 1): with Q_ANGLE the hold of a
# target whose last link is up leaves little of the 5 deg band.  The largest error is on the link
# below the upright ones, which tilts when the cart moves to catch a push (no motor saturation).
# Hold-only at 011, full realism: 0.760 with 0.05, 0.955 with 0.02, 0.980 with 0.01, 0.940 with 0.005
# (plant failures appear).  Whole transitions with the adaptive tracker: 000->011 0.715 -> 0.970,
# 110->011 0.740 -> 0.975, 000->111 0.965 -> 0.995, 010->001 0.985 -> 1.000, 000->101 and 111->000
# unchanged.  What it costs: the cart's peak excursion in the hold window, largest of 200 trials,
# went from 0.20-0.24 m to 0.39-0.70 m (track half-length 1 m).  The filter's noise scales
# (W_ANGLE_RATE 0.01 .. 0.5) made no difference to the hold.
# On other plants (0.05 -> 0.01; nominal hold error of one run, and full realism over 100 trials, seed 1):
# one link mid 0.51 -> 1.11 deg, 0.98 -> 1.00; one link hobby 2.25 -> 1.30 deg, 0.43 -> 0.49; one link
# lab 1.64 -> 1.15 deg, 1.00 -> 1.00; two links lab at the default joint friction 00->11 0.00 -> 0.23,
# 00->01 0.10 -> 0.50; two links lab at joint friction 0.02 00->11 1.00 -> 1.00.
HOLD_DOWN_ANGLE = 1.0  # multiplier on the hold gain's angle scale for links that hang at the target
HOLD_DOWN_RATE = 1.0   # the same on their rate scale.  1.0 leaves the hold gain as it was; other values are a
# probe's knob (probe 12 in docs/reports/method-search/probes.md) and are recorded in a run's settings.
Q_CART_INT = 0.2        # m s: error scale of the time integral of the cart's position in the hold (`hold_integral`)
INT_FORCE_CAP = 0.3     # share of f_max the integral term may ask for; the integral stops growing there
# Why the hold can carry an integral state (ruling of 2026-12-10 in docs/reports/rulings.md): without one the hold
# balances the links around whatever cart position cancels a constant error.  A fixed encoder offset of 0.1 degrees
# on the last joint of three then moves the cart 0.5 to 0.6 m and 0.2 degrees takes it off the track (review of
# 2026-12-10).  Published controllers for these rigs carry the state.  Q_CART_INT is a first value, not tuned.
# process noise per tick, as standard deviations, scaled by sqrt(control_dt / 1e-3)
W_POS = 1e-6           # m and rad
W_CART_RATE = 0.01     # m/s
W_ANGLE_RATE = 0.05    # rad/s
W_FORCE = 0.02         # fraction of f_max
V_FLOOR = 1e-5         # m and rad, floor on the measurement standard deviation (resolution / sqrt(12))


def cost(n: int, f_max: float, hold: bool = False, down=None) -> tuple[np.ndarray, float]:
    """Diagonal state cost Q (2n+3, 2n+3) and scalar input cost R; `hold`: of the gain that holds the target.
    `down` (n booleans, with `hold`): the links that hang at the target, whose scales take HOLD_DOWN_ANGLE and
    HOLD_DOWN_RATE."""
    angles = np.full(n, Q_ANGLE_HOLD if hold else Q_ANGLE)
    rates = np.full(n, Q_ANGLE_RATE)
    if hold and down is not None:
        down = np.asarray(down, bool)
        angles = np.where(down, angles * HOLD_DOWN_ANGLE, angles)
        rates = np.where(down, rates * HOLD_DOWN_RATE, rates)
    scales = np.concatenate([[Q_CART], angles, [Q_CART_RATE], rates, [Q_FORCE * f_max]])
    return np.diag(1.0 / scales**2), 1.0 / (R_FORCE * f_max) ** 2


def noise(n: int, f_max: float, control_dt: float, cart_res: float, enc_res: float) -> tuple[np.ndarray, np.ndarray]:
    """Process noise covariance W (2n+3, 2n+3) and measurement noise covariance V (n+1, n+1), both diagonal."""
    std = np.concatenate([np.full(n + 1, W_POS), [W_CART_RATE], np.full(n, W_ANGLE_RATE), [W_FORCE * f_max]])
    W = np.diag(std**2 * (control_dt / 1e-3))
    v_std = np.maximum(np.concatenate([[cart_res], np.full(n, enc_res)]) / np.sqrt(12.0), V_FLOOR)
    return W, np.diag(v_std**2)


def _sym(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)


def steady_filter_cov(A, C, W, V) -> np.ndarray:
    """Steady-state covariance S of the filter's prediction."""
    return _sym(solve_discrete_are(np.asarray(A).T, np.asarray(C).T, W, V))


def steady(A, B, C, Q, R, W, V) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steady LQR gain K (2n+3,), Kalman gain L (2n+3, n+1) and control Riccati solution P."""
    A, B, C = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64), np.asarray(C, dtype=np.float64)
    P = _sym(solve_discrete_are(A, B[:, None], Q, np.array([[R]])))
    K = (B @ P @ A) / (R + B @ P @ B)
    S = steady_filter_cov(A, C, W, V)
    L = S @ C.T @ np.linalg.inv(C @ S @ C.T + V)
    return K, L, P


def hold_integral(A, B, Q, R, control_dt: float) -> tuple[np.ndarray, float]:
    """Steady LQR gain for the hold with one more state, the time integral of the cart's position error
    (xi' = xi + control_dt * cart error, cost scale Q_CART_INT).  Returns (K over the 2n+3 states, the gain on xi)."""
    A, B = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)
    d = A.shape[0]
    Aa = np.zeros((d + 1, d + 1))
    Aa[:d, :d] = A
    Aa[d, 0], Aa[d, d] = control_dt, 1.0
    Ba = np.concatenate([B, [0.0]])
    Qa = np.zeros((d + 1, d + 1))
    Qa[:d, :d] = Q
    Qa[d, d] = 1.0 / Q_CART_INT**2
    P = _sym(solve_discrete_are(Aa, Ba[:, None], Qa, np.array([[R]])))
    K = (Ba @ P @ Aa) / (R + Ba @ P @ Ba)
    return K[:d], float(K[d])


def lqr_along(As, Bs, Q, R, P_end) -> np.ndarray:
    """Backward Riccati along K ticks; K_k uses the P of tick k + 1 (the last uses P_end). Returns (K, 2n+3)."""
    P = np.asarray(P_end, dtype=np.float64)
    Ks = np.zeros((len(As), P.shape[0]))
    for k in range(len(As) - 1, -1, -1):
        A, B = np.asarray(As[k], dtype=np.float64), np.asarray(Bs[k], dtype=np.float64)
        PB = P @ B
        K = (A.T @ PB) / (R + B @ PB)
        Ks[k] = K
        P = _sym(Q + A.T @ P @ A - np.outer(A.T @ PB, K))
    return Ks


def kalman_along(As, C, W, V, S0) -> np.ndarray:
    """Forward Riccati from prediction covariance S0; returns the K + 1 gains of ticks 0 .. K, (K+1, 2n+3, n+1)."""
    C = np.asarray(C, dtype=np.float64)
    S = np.asarray(S0, dtype=np.float64)
    I = np.eye(S.shape[0])
    Ls = np.zeros((len(As) + 1, S.shape[0], C.shape[0]))
    for k in range(len(As) + 1):
        L = S @ C.T @ np.linalg.inv(C @ S @ C.T + V)
        Ls[k] = L
        if k < len(As):
            A = np.asarray(As[k], dtype=np.float64)
            S = _sym(A @ ((I - L @ C) @ S) @ A.T + W)
    return Ls
