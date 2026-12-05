import imageio_ffmpeg
import jax
import jax.numpy as jnp

import npend  # noqa: F401  (enables float64)
from npend.dynamics import equilibrium
from npend.env import ZERO_POLICY, rollout
from npend.params import nominal
from npend.realism import plant_init
from npend.render import render_mp4


def _one_second_rollout():
    cfg, p, hw = nominal(3, "mid")
    q0 = equilibrium((1, 1, 1)).at[1:].add(1e-3)
    s0 = plant_init(cfg, jnp.concatenate([q0, jnp.zeros(4)]), jax.random.key(0))
    n_ticks = round(1.0 / float(cfg.control_dt))
    tr = rollout(cfg, p, hw, s0, ZERO_POLICY, None, n_ticks)
    return cfg, p, hw, tr


def test_render_writes_a_playable_video(tmp_path):
    cfg, p, hw, tr = _one_second_rollout()
    out = tmp_path / "a.mp4"
    render_mp4(p, tr.x, str(out), cfg.control_dt, float(hw.track_half))
    frames, secs = imageio_ffmpeg.count_frames_and_secs(str(out))
    assert 55 <= frames <= 65 and 0.9 <= secs <= 1.1


def test_render_with_ghost(tmp_path):
    cfg, p, hw, tr = _one_second_rollout()
    render_mp4(p, tr.x, str(tmp_path / "b.mp4"), cfg.control_dt, float(hw.track_half), ghost=tr.x)
    assert (tmp_path / "b.mp4").stat().st_size > 10_000
