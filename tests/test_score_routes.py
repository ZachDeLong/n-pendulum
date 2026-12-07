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


def test_library_identity_names_the_library_and_refuses_the_selection_seed(score_routes, tmp_path):
    root = _table(tmp_path, tracker="adaptive", controller=controller_settings("adaptive"), seed=3, trials=200)
    (tmp_path / "n2_lab.npz").write_bytes(b"one library")
    a = score_routes.library_identity(root, 2, "lab", seed=1)
    assert (a["selection_seed"], a["selection_trials"]) == (3, 200) and len(a["library_sha256"]) == 16
    (tmp_path / "n2_lab.npz").write_bytes(b"another library")
    assert score_routes.library_identity(root, 2, "lab", seed=1)["library_sha256"] != a["library_sha256"]
    with pytest.raises(SystemExit, match="selected on"):
        score_routes.library_identity(root, 2, "lab", seed=3)


def test_chain_sequences_are_walks_that_always_move(monkeypatch):
    import sys

    import numpy as np
    monkeypatch.syspath_prepend(str(SCRIPT.parent))                      # score_chains imports score_routes by name
    for name in ("JAX_PLATFORMS", "OMP_NUM_THREADS", "XLA_FLAGS"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    spec = importlib.util.spec_from_file_location("score_chains", SCRIPT.parent / "score_chains.py")
    score_chains = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score_chains)
    monkeypatch.delitem(sys.modules, "score_routes", raising=False)
    walk = score_chains.sequence(np.random.default_rng(0), 3, 200)
    assert len(walk) == 201 and walk[0] == (0, 0, 0)
    assert all(a != b for a, b in zip(walk, walk[1:])) and len(set(walk)) == 8
    assert score_chains.sequence(np.random.default_rng(0), 3, 200) == walk
