import importlib.util
import json
import os
from pathlib import Path

import pytest

from npend.control.evaluate import controller_settings

pytestmark = pytest.mark.usefixtures("on_cpu")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_routes.py"


@pytest.fixture
def score_routes(monkeypatch):
    for name in ("JAX_PLATFORMS", "OMP_NUM_THREADS", "XLA_FLAGS"):      # the script sets them; restored after the test
        monkeypatch.setenv(name, os.environ.get(name, ""))
    spec = importlib.util.spec_from_file_location("score_routes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _table(tmp_path, **group):
    transitions = {"00_01": {"chosen": 1, "candidates": [{"rate": 0.2}, {"rate": 0.6}]},
                   "01_00": {"chosen": 0, "candidates": [{"rate": 1.0}]}}
    (tmp_path / "selected_candidates.json").write_text(json.dumps({"n2_lab": dict(group, transitions=transitions)}))
    return str(tmp_path)


def test_direct_rates_reads_the_chosen_motion_of_each_transition(score_routes, tmp_path):
    root = _table(tmp_path, tracker="adaptive", controller=controller_settings("adaptive"))
    assert score_routes.direct_rates(root, 2, "lab", "adaptive") == {((0, 0), (0, 1)): 0.6, ((0, 1), (0, 0)): 1.0}


def test_direct_rates_refuses_a_table_made_with_other_settings(score_routes, tmp_path):
    root = _table(tmp_path, tracker="adaptive", controller=controller_settings("adaptive"))
    with pytest.raises(SystemExit, match="other settings"):
        score_routes.direct_rates(root, 2, "lab", "classical")                 # another tracker
    stale = dict(controller_settings("adaptive"), Q_ANGLE_HOLD=0.05)
    with pytest.raises(SystemExit, match="other settings"):
        score_routes.direct_rates(_table(tmp_path, tracker="adaptive", controller=stale), 2, "lab", "adaptive")
    with pytest.raises(SystemExit, match="other settings"):                    # a table from before the fingerprint
        score_routes.direct_rates(_table(tmp_path), 2, "lab", "classical")


def test_direct_rates_refuses_a_missing_table_or_group(score_routes, tmp_path):
    with pytest.raises(SystemExit, match="is missing"):
        score_routes.direct_rates(str(tmp_path), 2, "lab", "classical")
    root = _table(tmp_path, tracker="classical", controller=controller_settings("classical"))
    with pytest.raises(SystemExit, match="has no n3_lab"):
        score_routes.direct_rates(root, 3, "lab", "classical")
