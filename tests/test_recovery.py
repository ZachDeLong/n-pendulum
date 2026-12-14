from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from npend.control import identify
from npend.control.evaluate import BAND, HOLD_S, _conditions
from npend.control.tracker import Design
from npend.env import reset, rollout
from npend.params import BASE_RIG
from scripts.score_recovery import (CAL_S, DOWN, align, inside_gate, load_checkpoint, parse_route,
                                    reset_for_replay, same_run, save_checkpoint, score, walk_route)

pytestmark = pytest.mark.usefixtures("on_cpu")


def test_replay_keeps_disturbances_and_clears_mechanics():
    cfg, _, _ = _conditions(3, "mid", **BASE_RIG)
    rest = reset(cfg, jax.random.key(4), DOWN)
    moving = rest._replace(x=rest.x.at[4].set(0.3), f_applied=jnp.array(1.2),
                           cmd_buf=jnp.ones_like(rest.cmd_buf), push=rest.push.at[0].set(3.0),
                           push_left=jnp.asarray(20, dtype=jnp.int32))
    replay = reset_for_replay(cfg, moving)
    np.testing.assert_array_equal(replay.x, rest.x)
    np.testing.assert_array_equal(replay.cmd_buf, rest.cmd_buf)
    assert replay.f_applied == 0
    assert replay.push_left == moving.push_left
    np.testing.assert_array_equal(replay.push, moving.push)
    np.testing.assert_array_equal(jax.random.key_data(replay.key), jax.random.key_data(moving.key))


def test_gate_checks_every_sample_of_every_absolute_angle():
    offsets = np.array([0.01, -0.02, 0.01])
    y = np.array([[0., np.pi, 2 * np.pi, -2 * np.pi]] * 3)
    y[:, 1:] += offsets
    assert inside_gate(y, offsets)
    y[1, 1:] += np.radians([15., 14.8, 0.])
    assert inside_gate(y, offsets)
    y[1, 3] += np.radians(0.3)
    assert not inside_gate(y, offsets)


def test_reference_alignment_changes_only_whole_turns():
    z = jnp.zeros((2, 9)).at[:, 1:4].set(np.pi)
    d = Design(z, None, None, None, 1, 0, offsets=(0., 0., 0.))
    aligned = align(d, np.array([0.2, -np.pi, 4 * np.pi, -2 * np.pi]))
    np.testing.assert_allclose(aligned.z_ref[0, 1:4], [-np.pi, 3 * np.pi, np.pi])
    np.testing.assert_allclose(np.diff(aligned.z_ref, axis=0), np.diff(z, axis=0))
    np.testing.assert_allclose(aligned.z_ref[:, 4:], z[:, 4:])


def test_score_separates_hold_cart_and_earlier_failure():
    dt = 0.1
    x = np.zeros((round(HOLD_S / dt) + 2, 8))
    tr = SimpleNamespace(x=x, failed=[False])
    goal = np.zeros(8)
    x[1, 1] = 2 * BAND  # final settle tick
    x[2, 1] = BAND
    assert score(tr, goal, dt)["success_cart"]
    x[2, 1] += 1e-6
    assert not score(tr, goal, dt)["success"]
    x[2, 1] = 0
    x[-1, 0] = 0.5
    assert score(tr, goal, dt)["success"]
    assert not score(tr, goal, dt)["success_cart"]
    tr.failed[-1] = True
    assert not score(tr, goal, dt)["success"]


def test_split_calibration_matches_uninterrupted_cart_loop():
    cfg, p, hw = _conditions(3, "mid", **BASE_RIG)
    key = jax.random.key(42)
    s = reset(cfg, key, DOWN)
    cart, k = identify.calibration_policy(cfg, p, hw, CAL_S)
    initial = jnp.zeros(())
    first, after, prev = rollout(cfg, p, hw, s, cart, initial, k)
    rec = identify.calibration_run(cfg, p, p, hw, key, CAL_S)
    np.testing.assert_allclose(first.y, rec.y)
    np.testing.assert_allclose(first.cmd, rec.u)
    _, split, _ = rollout(cfg, p, hw, after, lambda a, y, t: cart(a, y, t + k), prev, 50)
    _, whole, _ = rollout(cfg, p, hw, s, cart, initial, k + 50)
    np.testing.assert_allclose(split.x, whole.x, atol=1e-12)
    np.testing.assert_array_equal(jax.random.key_data(split.key), jax.random.key_data(whole.key))
    np.testing.assert_allclose(split.f_applied, whole.f_applied)
    np.testing.assert_allclose(split.cmd_buf, whole.cmd_buf)
    np.testing.assert_allclose(split.push, whole.push)
    assert split.push_left == whole.push_left


def test_alignment_without_known_offsets():
    z = jnp.zeros((2, 9)).at[:, 1:4].set(np.pi)
    d = Design(z, None, None, None, 1, 0)
    aligned = align(d, np.array([0., 3 * np.pi, 0., -2 * np.pi]))
    np.testing.assert_allclose(aligned.z_ref[0, 1:4], [3 * np.pi, 3 * np.pi, np.pi])


def test_stored_record_must_belong_to_the_run():
    stored = dict(trial=3, seed=21, trials=60, grade="mid", **BASE_RIG)  # as written before the rig options
    want = dict(stored, hold="stage6", catch_only=False, route=["000", "111"], gate_deg=30, walk=0)
    assert same_run(stored, want)
    assert same_run(dict(stored, hold="plain"), dict(want, hold="plain"))
    for other in (dict(hold="plain"), dict(catch_only=True), dict(seed=1), dict(trials=120),
                  dict(joint_friction=0.02), dict(trial=4), dict(route=["000", "101", "111"]), dict(gate_deg=45.0),
                  dict(walk=20)):
        assert not same_run(dict(stored, **other), want)


def test_replay_can_start_at_any_configuration():
    cfg, _, _ = _conditions(3, "mid", **BASE_RIG)
    moving = reset(cfg, jax.random.key(4), DOWN)
    moving = moving._replace(x=moving.x.at[4].set(0.3))
    np.testing.assert_array_equal(reset_for_replay(cfg, moving, (1, 0, 1)).x, reset(cfg, moving.key, (1, 0, 1)).x)


def test_route_starts_hanging_and_moves_at_every_step():
    assert parse_route(["000", "101", "111"]) == [(0, 0, 0), (1, 0, 1), (1, 1, 1)]
    for bad in (["000"], ["101", "111"], ["000", "000"], ["000", "101", "101"], ["000", "11"], ["000", "121"],
                ["000", "abc"]):
        with pytest.raises(ValueError):
            parse_route(bad)


def test_gate_width_can_be_set():
    y = np.array([[0., np.pi + np.radians(40.), 0., 0.]])
    assert not inside_gate(y, np.zeros(3))
    assert inside_gate(y, np.zeros(3), 45.)


def test_walk_is_the_one_the_chained_scorer_draws():
    # scripts/score_calibrated_chains.py walk(21, 0, 3, 6) and walk(21, 7, 3, 4), written out
    assert walk_route(21, 0, 6) == [(0, 0, 0), (0, 1, 1), (1, 1, 0), (0, 1, 0), (1, 0, 1), (0, 1, 1), (1, 0, 1)]
    assert walk_route(21, 7, 4) == [(0, 0, 0), (1, 1, 1), (0, 1, 1), (0, 0, 1), (1, 0, 0)]
    assert all(a != b for a, b in zip(walk_route(3, 5, 50), walk_route(3, 5, 50)[1:]))


def test_checkpoint_gives_back_the_same_plant_states(tmp_path):
    cfg, p, hw = _conditions(3, "mid", **BASE_RIG)
    _, state, _ = rollout(cfg, p, hw, reset(cfg, jax.random.key(9), DOWN), lambda a, y, t: (a, 20.0), None, 40)
    path = tmp_path / "07.partial.npz"
    assert load_checkpoint(path) is None
    save_checkpoint(path, dict(next=3, row=dict(trial=7, legs=[dict(start="000")])), state, None)
    meta, back, chain = load_checkpoint(path)
    assert meta == dict(next=3, row=dict(trial=7, legs=[dict(start="000")])) and chain is None
    save_checkpoint(path, meta, state, state._replace(x=state.x + 1))
    _, back, chain = load_checkpoint(path)
    for name in ("x", "f_applied", "cmd_buf", "push", "push_left", "failed"):
        np.testing.assert_array_equal(getattr(back, name), getattr(state, name))
        assert getattr(back, name).dtype == getattr(state, name).dtype
    np.testing.assert_array_equal(jax.random.key_data(back.key), jax.random.key_data(state.key))
    np.testing.assert_array_equal(chain.x, state.x + 1)
    again = rollout(cfg, p, hw, back, lambda a, y, t: (a, 20.0), None, 40)[1]
    np.testing.assert_array_equal(again.x, rollout(cfg, p, hw, state, lambda a, y, t: (a, 20.0), None, 40)[1].x)
