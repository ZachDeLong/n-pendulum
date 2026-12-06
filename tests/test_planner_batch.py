import dataclasses
import json
import os
import pickle
import signal

import pytest

from npend.planner import batch
from npend.planner.batch import plan_all, plan_group, write_feasibility
from npend.planner.library import load
from npend.planner.model import from_nominal
from npend.planner.search import Result, fingerprint

pytestmark = pytest.mark.usefixtures("on_cpu")


def test_group_plans_and_saves(tmp_path):
    lib = plan_group(1, "hobby", workers=2, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    assert sorted(r.status for r in lib.results.values()) == ["hold", "hold", "planned", "planned"]
    assert (tmp_path / "ref" / "n1_hobby.npz").exists()
    assert len(list((tmp_path / "run" / "n1_hobby").glob("*.pkl"))) == 4


def test_rerun_solves_nothing(tmp_path, monkeypatch):      # Review Focus 4
    args = dict(workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    plan_group(1, "hobby", **args)
    monkeypatch.setattr(batch, "plan_transition", lambda *a, **k: pytest.fail("planned again"))
    lib = plan_group(1, "hobby", **args)                   # workers=1 runs in-process, so the patch applies
    assert sum(r.status == "planned" for r in lib.results.values()) == 2


def test_worker_crash_is_one_error(tmp_path, monkeypatch): # Review Focus 4
    real = batch.plan_transition
    def flaky(model, start, target, *a, **k):
        if (start, target) == ((0,), (1,)): raise RuntimeError("boom")
        return real(model, start, target, *a, **k)
    monkeypatch.setattr(batch, "plan_transition", flaky)
    lib = plan_group(1, "hobby", workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    assert lib.results[(0,), (1,)].status == "error" and "boom" in lib.results[(0,), (1,)].message
    assert lib.results[(1,), (0,)].status == "planned"
    assert not (tmp_path / "run" / "n1_hobby" / "0_1.pkl").exists()


def _killed_on_0_1(job):          # a task for spawned workers, which monkeypatching cannot reach
    if job[2:4] == ((0,), (1,)):
        os.kill(os.getpid(), signal.SIGKILL)               # as the out-of-memory killer would
    return batch._work(job)


def test_dead_worker_is_one_error(tmp_path):
    lib = plan_group(1, "hobby", workers=2, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"),
                     _task=_killed_on_0_1)
    dead = lib.results[(0,), (1,)]
    assert dead.status == "error" and "worker died" in dead.message
    assert sorted(r.status for k, r in lib.results.items() if k != ((0,), (1,))) == ["hold", "hold", "planned"]
    assert not (tmp_path / "run" / "n1_hobby" / "0_1.pkl").exists()


def test_bad_run_file_is_planned_again(tmp_path, capsys):
    args = dict(workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    pkl = tmp_path / "run" / "n1_hobby" / "0_1.pkl"
    plan_group(1, "hobby", **args)
    pkl.write_bytes(b"")                                   # as a power loss could leave it
    capsys.readouterr()
    lib = plan_group(1, "hobby", **args)
    out = capsys.readouterr().out
    assert out.count("warning") == 1 and "0_1.pkl" in out
    assert "n=1 hobby 0_1 pass 1: planned" in out and "1_0 pass" not in out
    assert lib.results[(0,), (1,)].status == "planned" and batch._read(str(pkl))[1].status == "planned"


def test_feasibility_covers_every_stored_library(tmp_path):
    args = dict(workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    plan_all(ns=[1], grades=["hobby"], **args)
    libs = plan_all(ns=[1], grades=["mid"], **args)        # a later call, one other group
    assert [(lib.n, lib.grade) for lib in libs] == [(1, "mid")]
    md = (tmp_path / "ref" / "feasibility.md").read_text(encoding="utf-8")
    assert "## n = 1, hobby" in md and "## n = 1, mid" in md
    table = json.loads((tmp_path / "ref" / "feasibility.json").read_text(encoding="utf-8"))
    assert sorted((t["n"], t["grade"]) for t in table) == [(1, "hobby"), (1, "mid")]
    assert all(len(t["results"]) == 4 for t in table)
    assert not any("joint_friction" in t for t in table)    # the default table is written as before


def test_variant_feasibility_files_name_the_variant(tmp_path):
    plan_all(ns=[1], grades=["hobby"], workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"),
             joint_friction=0.02)
    md = (tmp_path / "ref" / "feasibility.md").read_text(encoding="utf-8")
    assert "0.02 times the default joint Coulomb friction (2e-05 N m per joint)" in md
    table = json.loads((tmp_path / "ref" / "feasibility.json").read_text(encoding="utf-8"))
    assert table and all(t["joint_friction"] == 0.02 and t["mu_joint"] == pytest.approx(2e-5) for t in table)


def test_failure_runs_three_passes_and_resumes_after_its_pass(tmp_path, monkeypatch):
    args = dict(workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    pkl = str(tmp_path / "run" / "n1_hobby" / "0_1.pkl")
    real, calls = batch.plan_transition, []
    def planner(model, start, target, sources=(), budget_s=None, extended=False):
        if (start, target) != ((0,), (1,)):
            return real(model, start, target, sources=sources, budget_s=budget_s, extended=extended)
        calls.append(("plan", extended, tuple(s.name for s in sources)))
        return Result(start, target, "not_found", None, None, None, None, None, {}, None, None, (), 0.0)
    def prober(model, failed, budget_s=None):
        calls.append(("probe", failed.status))
        return dataclasses.replace(failed, need={"force": 1.3}, blocking="force")
    monkeypatch.setattr(batch, "plan_transition", planner)
    monkeypatch.setattr(batch, "probe_limits", prober)

    lib = plan_group(1, "hobby", **args)
    assert calls == [("plan", False, ()), ("plan", True, ("reverse",)), ("probe", "not_found")]
    assert lib.results[(0,), (1,)].blocking == "force" and batch._read(pkl)[0] == 3

    calls.clear()
    plan_group(1, "hobby", **args)                         # pass 3 done: nothing runs
    assert calls == []
    batch._write(pkl, 1, dataclasses.replace(lib.results[(0,), (1,)], need={}, blocking=None),
                 fingerprint(from_nominal(1, "hobby")))
    plan_group(1, "hobby", **args)                         # a pass-1 file continues with pass 2
    assert calls == [("plan", True, ("reverse",)), ("probe", "not_found")]


def test_stale_run_files_are_planned_again(tmp_path, monkeypatch, capsys):     # F3
    args = dict(workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    folder = tmp_path / "run" / "n1_hobby"
    lib = plan_group(1, "hobby", **args)
    fp = fingerprint(from_nominal(1, "hobby"))
    batch._write(str(folder / "0_1.pkl"), 1, lib.results[(0,), (1,)], dict(fp, MARGIN=[0.9, 0.8, 0.7]))
    with open(folder / "1_0.pkl", "wb") as fh:
        pickle.dump((1, lib.results[(1,), (0,)]), fh)     # the format before fingerprints
    calls = []
    def planner(model, start, target, *a, **k):
        calls.append((start, target))
        return lib.results[start, target]
    monkeypatch.setattr(batch, "plan_transition", planner)
    capsys.readouterr()
    plan_group(1, "hobby", **args)
    out = capsys.readouterr().out
    assert sorted(calls) == [((0,), (1,)), ((1,), (0,))]
    assert out.count("warning") == 1 and "n=1 hobby: 2 run files" in out
    assert batch._read(str(folder / "0_1.pkl"))[2] == fp and batch._read(str(folder / "1_0.pkl"))[2] == fp


def test_variant_group_is_planned_for_its_own_model(tmp_path):
    args = dict(workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    plan_group(1, "hobby", joint_friction=0.02, **args)
    low = from_nominal(1, "hobby", joint_friction=0.02)
    assert load(1, "hobby", str(tmp_path / "ref"), model=low).reference((0,), (1,)).f.shape[0] > 0
    with pytest.raises(ValueError, match="mu_joint"): load(1, "hobby", str(tmp_path / "ref"))


def test_tip_mass_group_is_planned_for_its_own_model(tmp_path):
    args = dict(workers=1, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    plan_group(1, "hobby", last_tip_mass=0.3, **args)
    heavy = from_nominal(1, "hobby", last_tip_mass=0.3)
    assert load(1, "hobby", str(tmp_path / "ref"), model=heavy).reference((0,), (1,)).f.shape[0] > 0
    with pytest.raises(ValueError, match=r"differ: .*\bm\b"): load(1, "hobby", str(tmp_path / "ref"))
    # its feasibility files name both variant parameters
    write_feasibility(str(tmp_path / "ref"), last_tip_mass=0.3)
    md = (tmp_path / "ref" / "feasibility.md").read_text(encoding="utf-8")
    assert ("1 times the default joint Coulomb friction (0.001 N m per joint) and a 0.3 kg point mass at the far "
            "end of the last link") in md
    table = json.loads((tmp_path / "ref" / "feasibility.json").read_text(encoding="utf-8"))
    assert table and all(t["joint_friction"] == 1.0 and t["mu_joint"] == pytest.approx(1e-3)
                         and t["last_tip_mass"] == 0.3 for t in table)


def test_variant_run_dirs():
    assert batch.default_run_dir() == "out/plan_runs" and batch.default_run_dir(0.02) == "out/plan_runs_jf0.02"
    assert batch.default_run_dir(0.3, 0.3) == "out/plan_runs_jf0.3_tip0.3"


@pytest.mark.slow
def test_lower_n_solution_seeds_the_next(tmp_path):
    args = dict(workers=2, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    plan_group(1, "lab", **args)
    lib = plan_group(2, "lab", only=["00_11"], **args)
    r = lib.results[(0, 0), (1, 1)]
    assert r.status == "planned" and any(a[2] == "lower_n" for a in r.attempts)
