import importlib.util
import os
from pathlib import Path

import imageio_ffmpeg
import pytest

from npend.planner.batch import plan_group

pytestmark = pytest.mark.usefixtures("on_cpu")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_plans.py"


def _load_script(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", os.environ.get("JAX_PLATFORMS", "cpu"))   # restored after the test
    spec = importlib.util.spec_from_file_location("render_plans", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rendered_video_lasts_as_long_as_the_reference(tmp_path, monkeypatch):
    render_plans = _load_script(monkeypatch)
    lib = plan_group(1, "hobby", workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    path = tmp_path / "n1_hobby_0_1.mp4"
    render_plans.render_reference(lib, (0,), (1,), str(path))
    _, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
    assert seconds == pytest.approx(lib.results[(0,), (1,)].T, abs=0.1)

