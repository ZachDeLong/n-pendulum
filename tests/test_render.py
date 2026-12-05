import imageio_ffmpeg
import jax
import pytest

import npend  # noqa: F401  (enables float64)
from npend.env import ZERO_POLICY, reset, rollout
from npend.params import nominal
from npend.render import render_mp4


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
