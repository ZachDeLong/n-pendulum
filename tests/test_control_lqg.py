import itertools

import numpy as np
import pytest

import npend  # noqa: F401  (enables float64)
from npend.control.lqg import cost, kalman_along, lqr_along, noise, steady
from npend.control.model import linearize_tick, measure_matrix
from npend.dynamics import equilibrium
from npend.params import nominal

pytestmark = pytest.mark.usefixtures("on_cpu")


def eq_system(n, grade, config):
    cfg, p, hw = nominal(n, grade)
    q = np.asarray(equilibrium(config))
    z = np.concatenate([q, np.zeros(n + 2)])
    A, B = linearize_tick(cfg, p, hw, z, 0.0)
    C = np.asarray(measure_matrix(n))
    Q, R = cost(n, float(hw.f_max))
    W, V = noise(n, float(hw.f_max), float(cfg.control_dt), float(hw.cart_res), float(hw.enc_res))
    return np.asarray(A), np.asarray(B), C, Q, R, W, V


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
    Ks = lqr_along([A] * 10000, [B] * 10000, Q, R, np.zeros_like(P))
    Ls = kalman_along([A] * 10000, C, W, V, np.eye(len(A)) * 1e-2)
    assert np.allclose(Ks[0], K, rtol=1e-6) and np.allclose(Ls[-1], L, rtol=1e-6)
    assert not np.allclose(Ks[-1], K, rtol=1e-2)          # the last gains still feel P_end = 0


def test_terminal_cost_makes_the_hand_over_seamless():
    A, B, C, Q, R, W, V = eq_system(3, "lab", (1, 1, 1)); K, _, P = steady(A, B, C, Q, R, W, V)
    assert np.allclose(lqr_along([A] * 5, [B] * 5, Q, R, P), np.tile(K, (5, 1)), rtol=1e-8)


def test_cost_and_noise_values():
    Q, R = cost(1, 10.0); W, V = noise(1, 10.0, 2e-3, 2.5e-5, 2 * np.pi / 4096)
    assert np.allclose(np.diag(Q), [25, 400, 0.25, 1, 1e-8]) and R == pytest.approx(4.0)
    assert np.allclose(np.sqrt(np.diag(W)), np.array([1e-6, 1e-6, 0.01, 0.05, 0.2]) * np.sqrt(2))
    assert np.allclose(np.sqrt(np.diag(V)), [1e-5, 2 * np.pi / 4096 / np.sqrt(12)])
