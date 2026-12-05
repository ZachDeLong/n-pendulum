import subprocess
import sys

import imageio_ffmpeg
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import npend  # noqa: F401  (enables float64)
from npend.dynamics import com_positions
from npend.env import ZERO_POLICY, reset, rollout
from npend.params import nominal
from npend.render import _points, render_mp4


def test_importing_render_changes_no_global_matplotlib_state():
    code = ("import matplotlib; before = dict(matplotlib.rcParams); import npend.render; "
            "after = dict(matplotlib.rcParams); "
            "assert before == after, {k: (before[k], after[k]) for k in before if before[k] != after[k]}")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_drawn_joints_are_the_physics_joints():
    # With the centre of mass at the far joint (c = l), com_positions gives the joints.
    _, p, _ = nominal(3, "mid")
    p = p._replace(c=p.l)
    row = np.array([0.2, 0.3, -0.5, 2.0, 0.0, 0.0, 0.0, 0.0])
    xs, ys = _points(row, np.asarray(p.l))
    com = np.asarray(com_positions(p, jnp.asarray(row[:4])))
    assert np.allclose(np.stack([xs[1:], ys[1:]], axis=1), com, rtol=0, atol=1e-12)
    assert xs[0] == 0.2 and ys[0] == 0.0


@pytest.fixture(scope="module")
def one_second_rollout():
    cfg, p, hw = nominal(3, "mid")
    s0 = reset(cfg, jax.random.key(0), (1, 1, 1), angle_offset=1e-3)
    n_ticks = round(1.0 / float(cfg.control_dt))
    tr, _, _ = rollout(cfg, p, hw, s0, ZERO_POLICY, None, n_ticks)
    return cfg, p, hw, tr


def test_render_writes_a_playable_video(tmp_path, one_second_rollout):
    cfg, p, hw, tr = one_second_rollout
    out = tmp_path / "a.mp4"
    render_mp4(p, tr.x, str(out), cfg.control_dt, float(hw.track_half))
    frames, secs = imageio_ffmpeg.count_frames_and_secs(str(out))
    assert 55 <= frames <= 65 and 0.9 <= secs <= 1.1


def test_render_with_ghost(tmp_path, one_second_rollout):
    cfg, p, hw, tr = one_second_rollout
    render_mp4(p, tr.x, str(tmp_path / "b.mp4"), cfg.control_dt, float(hw.track_half), ghost=tr.x)
    assert (tmp_path / "b.mp4").stat().st_size > 10_000
