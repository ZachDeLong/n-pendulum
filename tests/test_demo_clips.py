import importlib.util
import json
import os
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("on_cpu")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_clips.py"


def _load_script(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", os.environ.get("JAX_PLATFORMS", "cpu"))   # restored after the test
    spec = importlib.util.spec_from_file_location("demo_clips", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_file(path, plant: str, failure=None):
    """A made-up run: 1 s of calibration, then 000 to 111 in 1 s with a push in its 1 s hold."""
    dt, n = 0.01, 3
    ticks = 200
    q = np.zeros((ticks + 1, 2 * n + 2))
    q[:, 1:n + 1] = np.linspace(np.pi, 0.0, ticks + 1)[:, None]
    cal = np.zeros((101, n + 1))
    cal[:, 1] = np.pi
    info = dict(plant=plant, level="parity" if plant == "mujoco" else None, effects=[], rig=0, seed=21, grade="mid", chain=["000", "111"], hold_s=1.0, ok=True,
                control_dt=dt, track_half=0.75, f_max=200.0, calibrated=failure is None, failure=failure, lengths=[0.3, 0.25, 0.2], identify_s=1.0,
                events=[dict(kind="push", tick=150, coordinate=0, size=140.0, seconds=0.1),
                        dict(kind="transition", start="000", target="111", tick=0, reference_ticks=100, end_tick=ticks,
                             end_error_deg=0.1, ok=True, replan="verified")])
    np.savez_compressed(path, x=q, u=np.zeros(ticks), calibration_y=cal, calibration_u=np.zeros(100), info=json.dumps(info))


def test_steps_are_the_calibration_then_the_chain_with_its_push(tmp_path, monkeypatch):
    demo = _load_script(monkeypatch)
    _run_file(tmp_path / "a.npz", "npend")
    steps = demo._steps(demo._load(str(tmp_path / "a.npz"))["info"])
    assert [s[0] for s in steps] == ["calibration", "000 \u2192 111", "push"]
    assert steps[0][3] == 0.0 and steps[-1][4] == pytest.approx(1.0 + demo.CUT_S + 2.0)
    assert all(a[4] == b[3] for a, b in zip(steps, steps[1:]))


@pytest.mark.parametrize("plants", [("npend",), ("npend", "mujoco")])
def test_rendered_clip_lasts_as_long_as_the_run(tmp_path, monkeypatch, plants):
    demo = _load_script(monkeypatch)
    files = []
    for plant in plants:
        files.append(str(tmp_path / f"{plant}.npz"))
        _run_file(files[-1], plant)
    out = tmp_path / "clip.mp4"
    monkeypatch.setattr("sys.argv", ["demo_clips.py", "render", *files, "--out", str(out), "--width", "320", "--fps", "10"])
    demo.main()
    _, seconds = imageio_ffmpeg.count_frames_and_secs(str(out))
    assert seconds == pytest.approx(1.0 + demo.CUT_S + 2.0, abs=0.15)


def test_comparison_with_an_uncalibrated_run_that_failed_renders(tmp_path, monkeypatch):
    demo = _load_script(monkeypatch)
    _run_file(tmp_path / "a.npz", "npend", failure=dict(tick=120, why="the cart reached the end of the track"))
    _run_file(tmp_path / "b.npz", "npend")
    assert demo._load(str(tmp_path / "a.npz"))["fail_s"] == pytest.approx(1.0 + demo.CUT_S + 1.2)
    out = tmp_path / "clip.mp4"
    monkeypatch.setattr("sys.argv", ["demo_clips.py", "render", str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), "--out", str(out),
                                     "--width", "320", "--fps", "10"])
    demo.main()
    _, seconds = imageio_ffmpeg.count_frames_and_secs(str(out))
    assert seconds == pytest.approx(1.0 + demo.CUT_S + 2.0, abs=0.15)
