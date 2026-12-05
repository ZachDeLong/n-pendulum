import dataclasses
import os
import signal

import pytest

from npend.planner import batch
from npend.planner.batch import plan_group
from npend.planner.search import Result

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
    batch._write(pkl, 1, dataclasses.replace(lib.results[(0,), (1,)], need={}, blocking=None))
    plan_group(1, "hobby", **args)                         # a pass-1 file continues with pass 2
    assert calls == [("plan", True, ("reverse",)), ("probe", "not_found")]


@pytest.mark.slow
def test_lower_n_solution_seeds_the_next(tmp_path):
    args = dict(workers=2, run_dir=str(tmp_path / "run"), root=str(tmp_path / "ref"))
    plan_group(1, "lab", **args)
    lib = plan_group(2, "lab", only=["00_11"], **args)
    r = lib.results[(0, 0), (1, 1)]
    assert r.status == "planned" and any(a[2] == "lower_n" for a in r.attempts)
