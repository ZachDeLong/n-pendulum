"""Planning every transition of a link count and grade: in parallel, resumable, seeded by earlier runs.

`plan_group` runs three passes over the 2^n x 2^n transitions of one (n, grade): `plan_transition`
with the lower link count's and the previous grade's solutions as initial guesses; then the
failures again with extended windings and the opposite transition's solution reversed; then
`probe_limits` on what still fails.  Each result is pickled with its pass number and the
fingerprint of the model and tunables (`search.fingerprint`) under `run_dir` as soon as it
returns, so an interrupted run continues where it stopped; a run file with another fingerprint
is ignored and its transition planned again.  `plan_all` runs every
group in order and writes the feasibility table.  Every function plans or loads one hardware
variant, given by its joint friction (`joint_friction`, default 1.0) and the tip mass on its last
link (`last_tip_mass`, kg, default 0.0); a variant's libraries and run files live in their own
directories (`params.variant_root`, `default_run_dir`).

Worker processes are spawned with JAX_PLATFORMS=cpu and OMP_NUM_THREADS=1 in their environment:
`plan_transition` verifies in JAX, and workers must not touch the GPU.  A worker that dies without
answering turns its transition into an "error" result; the rest of the group carries on.

Imports `search` and `library`, and so runs JAX.
"""

import contextlib
import glob
import itertools
import json
import math
import multiprocessing
import multiprocessing.connection
import os
import pickle
import re
import signal
import time
from collections.abc import Callable, Sequence

from npend.params import MU_JOINT, variant_root, variant_suffix
from npend.planner.library import (STATUS_ORDER, USABLE, Library, feasibility_markdown, load,
                                   result_meta, save, transition_id)
from npend.planner.model import PlanModel, from_nominal
from npend.planner.search import Result, fingerprint, plan_transition, probe_limits
from npend.planner.seeds import Source, pad_link, reverse

GRADE_ORDER = ("lab", "mid", "hobby")     # planning order: most capable first, so its solutions seed the others
FINISHED = ("planned", "hold", "full_limits_only")   # never planned again, whatever pass produced it
LAST_PASS = 3
TASKS_PER_WORKER = 4      # a worker is replaced after this many transitions, to bound its memory
WORKER_ENV = {"JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1"}
XLA_CAP = "--xla_cpu_multi_thread_eigen=false"      # one XLA compute thread per worker, added to XLA_FLAGS

Key = tuple[tuple[int, ...], tuple[int, ...]]


def group_dir(run_dir: str, n: int, grade: str) -> str:
    """Where one group's run files live."""
    return os.path.join(run_dir, f"n{n}_{grade}")


@contextlib.contextmanager
def _worker_env():
    """WORKER_ENV and XLA_CAP set in os.environ, so that spawned processes inherit them; restored on exit."""
    old = {k: os.environ.get(k) for k in (*WORKER_ENV, "XLA_FLAGS")}
    os.environ.update(WORKER_ENV)
    flags = old["XLA_FLAGS"] or ""
    if XLA_CAP not in flags.split():
        os.environ["XLA_FLAGS"] = f"{flags} {XLA_CAP}".strip()
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _error(start, target, message: str, seconds: float) -> Result:
    return Result(start=start, target=target, status="error", net=None, T=None, T_fastest=None,
                  knots=None, verdict=None, need={}, blocking=None, seed=None, attempts=(),
                  seconds=seconds, message=message)


def _work(job) -> tuple[int, Result, bool]:
    """One transition of one pass: (pass, result, ok).  An exception becomes an "error" result."""
    pass_no, model, start, target, payload = job
    t0 = time.perf_counter()
    try:
        if pass_no == LAST_PASS:
            r = probe_limits(model, payload)
        else:
            r = plan_transition(model, start, target, sources=payload, extended=pass_no == 2)
    except Exception as exc:
        return pass_no, _error(start, target, f"{type(exc).__name__}: {exc}",
                               time.perf_counter() - t0), False
    return pass_no, r, True


def _serve(conn, task: Callable, max_tasks: int) -> None:
    """A worker process: run up to `max_tasks` jobs received on `conn`, sending back each output."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # Ctrl-C is the parent's to handle
    for _ in range(max_tasks):
        try:
            job = conn.recv()
        except EOFError:                              # the parent closed the pipe: no more work
            return
        conn.send(task(job))


def _stop(p, grace_s: float = 5.0) -> None:
    """Join a worker that has finished or died, killing it if its exit stalls (atexit, threads)."""
    p.join(grace_s)
    if p.is_alive():
        p.kill()
        p.join()


class _Workers:
    """Spawned worker processes, each given one job at a time over its own pipe.

    Because every running job belongs to a known process, a process that dies without
    answering (segfault, out-of-memory kill, `os._exit`) is pinned on its job, which becomes
    an "error" result; the others carry on.  No timeout is involved, so a slow job is never
    taken for a dead one.  A worker exits after TASKS_PER_WORKER jobs and is replaced when
    needed.  Use as a context manager: leaving it stops every worker.
    """

    def __init__(self, size: int, task: Callable):
        self.size, self.task = size, task
        self.ctx = multiprocessing.get_context("spawn")
        self.idle: list = []          # (process, conn, jobs done)
        self.busy: dict = {}          # conn -> (process, jobs done, job, start time)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        procs = []
        for p, conn, _ in self.idle:
            conn.close()              # an idle worker reads EOF and returns
            procs.append(p)
        for conn, (p, *_) in self.busy.items():
            conn.close()
            p.terminate()             # a busy one (interrupted run) is stopped
            procs.append(p)
        for p in procs:
            _stop(p)
        self.idle, self.busy = [], {}

    def _spawn(self):
        mine, theirs = self.ctx.Pipe()
        p = self.ctx.Process(target=_serve, args=(theirs, self.task, TASKS_PER_WORKER), daemon=True)
        p.start()
        theirs.close()
        return p, mine, 0

    def _start(self, job) -> None:
        """Hand `job` to an idle worker, or to a new one if none is idle (or alive)."""
        while self.idle:
            p, conn, done = self.idle.pop()
            try:
                conn.send(job)
            except OSError:               # it died while idle: drop it
                conn.close()
                _stop(p)
                continue
            self.busy[conn] = (p, done, job, time.perf_counter())
            return
        p, conn, done = self._spawn()
        try:
            conn.send(job)
        except OSError:                   # it died at once; `run` reports the job as a death
            pass
        self.busy[conn] = (p, done, job, time.perf_counter())

    def run(self, jobs: Sequence):
        """Yield the task's output for every job, in the order they finish."""
        queue = list(jobs)[::-1]
        while queue or self.busy:
            while queue and len(self.busy) < self.size:
                self._start(queue.pop())
            multiprocessing.connection.wait(list(self.busy) + [p.sentinel for p, *_ in self.busy.values()])
            for conn in list(self.busy):
                p, done, job, t0 = self.busy[conn]
                alive = p.is_alive()      # read first: a worker that answered and then exited has answered
                out = None
                if conn.poll():
                    try:
                        out = conn.recv()
                    except (EOFError, OSError):   # died before or while answering
                        pass
                elif alive:
                    continue                      # still working
                del self.busy[conn]
                if out is not None:
                    retire = done + 1 >= TASKS_PER_WORKER   # it exits by itself after its last job
                    if not retire:
                        self.idle.append((p, conn, done + 1))
                    try:
                        yield out                         # hand the finished result on first
                    finally:
                        if retire:
                            conn.close()
                            _stop(p)
                    continue
                conn.close()
                _stop(p)
                pass_no, _, start, target, _ = job
                yield pass_no, _error(start, target, f"worker died without returning (exit code "
                                      f"{p.exitcode})", time.perf_counter() - t0), False


def _read(path: str) -> tuple[int, Result, dict | None]:
    """(pass, result, fingerprint) from a run file; the fingerprint is None in files written before
    run files carried one."""
    # Run files are written only by `_write` in this module, on this machine; never load others.
    with open(path, "rb") as fh:
        data = pickle.load(fh)
    if len(data) == 2:
        (pass_no, r), fp = data, None
    else:
        pass_no, fp, r = data
    return int(pass_no), r, fp


def _write(path: str, pass_no: int, r: Result, fp: dict) -> None:
    """Pickle (pass, fingerprint, result) to `path`, replacing it whole so an interruption never
    leaves half a file."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump((pass_no, fp, r), fh)
        fh.flush()
        os.fsync(fh.fileno())         # on disk before the rename, so a power loss cannot leave it empty
    os.replace(tmp, path)


def _read_runs(paths: dict, fp: dict, label: str) -> dict:
    """{key: (pass, result)} for every run file that exists and was planned for fingerprint `fp`.

    An unreadable file counts as absent, and so does a stale one (another fingerprint, or none);
    the stale ones get one warning for the group.
    """
    state, stale = {}, 0
    for key, path in paths.items():
        if not os.path.exists(path):
            continue
        try:
            pass_no, r, got = _read(path)
        except Exception as exc:      # truncated or corrupt: plan the transition again from pass 1
            print(f"warning: unreadable run file {path} ({type(exc).__name__}: {exc}); "
                  "planning it again", flush=True)
            continue
        if got != fp:
            stale += 1
            continue
        state[key] = (pass_no, r)
    if stale:
        print(f"warning: {label}: {stale} run files were planned for a different model or tunables "
              "(or carry no fingerprint); planning them again", flush=True)
    return state


def _load_or_none(n: int, grade: str, root: str, joint_friction: float,
                  last_tip_mass: float, link_mass: float = 1.0, cart_mass: float = 1.0, cart_drive: float | None = None) -> Library | None:
    """A library to seed from, or None if there is none or it is stale (seeds are only guesses)."""
    try:
        return load(n, grade, root, model=from_nominal(n, grade, joint_friction=joint_friction,
                                                       last_tip_mass=last_tip_mass, link_mass=link_mass, cart_mass=cart_mass, cart_drive=cart_drive))
    except FileNotFoundError:
        return None
    except ValueError as exc:
        print(f"warning: not seeding from n={n} {grade}: {exc}", flush=True)
        return None


def _base_sources(key: Key, lower: Library | None, other: Library | None) -> list[Source]:
    """Pass 1 sources: the lower link count's solution with a last link added, the previous grade's."""
    start, target = key
    out = []
    if lower is not None:
        r = lower.results.get((start[:-1], target[:-1]))
        if r is not None and r.status in USABLE and r.knots is not None:
            a0 = math.pi * (1 - start[-1])
            for k in ((1, -1) if start[-1] != target[-1] else (0,)):
                out.append(Source("lower_n", tuple(r.net) + (k,),
                                  pad_link(r.knots, a0, a0 + k * math.pi)))
    if other is not None:
        r = other.results.get(key)
        if r is not None and r.status == "planned" and r.knots is not None:
            out.append(Source("other_grade", tuple(r.net), r.knots))
    return out


def _line(n: int, grade: str, pass_no: int, r: Result) -> str:
    T = "" if r.T is None else f", T {r.T:.1f} s"
    text = (f"n={n} {grade} {transition_id(r.start, r.target)} pass {pass_no}: "
            f"{r.status}{T}, {r.seconds:.1f} s")
    return text + (f" ({r.message})" if r.status == "error" else "")


def default_run_dir(joint_friction: float = 1.0, last_tip_mass: float = 0.0, link_mass: float = 1.0, cart_mass: float = 1.0, cart_drive: float | None = None) -> str:
    """Where a hardware variant's run files live by default: "out/plan_runs" plus the
    variant's suffix."""
    return "out/plan_runs" + variant_suffix(joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive)


def plan_group(n: int, grade: str, workers: int, run_dir: str | None = None,
               root: str | None = None, only: Sequence[str] | None = None,
               joint_friction: float = 1.0, last_tip_mass: float = 0.0, link_mass: float = 1.0, cart_mass: float = 1.0, cart_drive: float | None = None, *,
               _task: Callable = _work) -> Library:
    """Plan every transition of `n` links on `grade` (or the ids in `only`); see the module docstring.

    Plans for the hardware variant whose joint Coulomb friction is `joint_friction` times the
    default, whose last link carries a `last_tip_mass` kg point mass and whose links weigh
    `link_mass` times the default (`params.nominal`);
    `run_dir` and `root` left at None become that variant's
    `default_run_dir` and `params.variant_root`.  Saves and returns every result the group's run
    directory holds, plus this call's errors.  `workers=1` runs in the calling process with no
    pool.  `_task` runs one job; it must be a module-level function so spawned workers can import
    it (tests pass one that crashes).
    """
    if grade not in GRADE_ORDER:
        raise ValueError(f"unknown grade {grade!r}; known: {GRADE_ORDER}")
    run_dir = default_run_dir(joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive) if run_dir is None else run_dir
    root = variant_root(joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive) if root is None else root
    model: PlanModel = from_nominal(n, grade, joint_friction=joint_friction, last_tip_mass=last_tip_mass,
                                    link_mass=link_mass, cart_mass=cart_mass, cart_drive=cart_drive)
    configs = list(itertools.product((0, 1), repeat=n))
    keys: list[Key] = list(itertools.product(configs, configs))
    if only is not None:
        wanted = set(only)
        unknown = wanted - {transition_id(*k) for k in keys}
        if unknown:
            raise ValueError(f"unknown transition ids for n={n}: {sorted(unknown)}")
        work = [k for k in keys if transition_id(*k) in wanted]
    else:
        work = keys

    folder = group_dir(run_dir, n, grade)
    os.makedirs(folder, exist_ok=True)

    def path(key: Key) -> str:
        return os.path.join(folder, transition_id(*key) + ".pkl")

    fp = fingerprint(model)
    state: dict[Key, tuple[int, Result]] = _read_runs({k: path(k) for k in keys}, fp, f"n={n} {grade}")
    errors: dict[Key, Result] = {}

    def due(key: Key, pass_no: int) -> bool:
        """Whether `key` takes part in `pass_no`, given what is done so far."""
        if key in errors:
            return False
        if key not in state:
            return pass_no == 1
        done, r = state[key]
        return r.status not in FINISHED and done == pass_no - 1

    pending = [k for k in work if any(due(k, p) for p in range(1, LAST_PASS + 1))]
    lower = _load_or_none(n - 1, grade, root, joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive) if n > 1 and pending else None
    i = GRADE_ORDER.index(grade)
    other = (_load_or_none(n, GRADE_ORDER[i - 1], root, joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive)
             if i > 0 and pending else None)

    def jobs(pass_no: int) -> list:
        out = []
        for key in work:
            if not due(key, pass_no):
                continue
            start, target = key
            if pass_no == LAST_PASS:
                payload = state[key][1]                   # the failed result, for probe_limits
            else:
                sources = _base_sources(key, lower, other)
                opposite = state.get((target, start))
                if pass_no == 2 and opposite is not None and opposite[0] == 1 \
                        and opposite[1].status == "planned":
                    r = opposite[1]
                    sources.append(Source("reverse", tuple(-v for v in r.net), reverse(r.knots)))
                payload = tuple(sources)
            out.append((pass_no, model, start, target, payload))
        # The transitions that move the most links take longest: start them first.
        out.sort(key=lambda job: -sum(s != g for s, g in zip(job[2], job[3])))
        return out

    with contextlib.ExitStack() as stack:
        pool = None
        if workers > 1 and pending:
            stack.enter_context(_worker_env())      # held while the pool lives: it respawns workers
            pool = stack.enter_context(_Workers(min(workers, len(pending)), _task))
        for pass_no in range(1, LAST_PASS + 1):
            todo = jobs(pass_no)
            if not todo:
                continue
            outputs = map(_task, todo) if pool is None else pool.run(todo)
            for done, r, ok in outputs:
                key = (r.start, r.target)
                if ok:
                    _write(path(key), done, r, fp)
                    state[key] = (done, r)
                else:
                    errors[key] = r
                print(_line(n, grade, done, r), flush=True)

    results = {k: r for k, (_, r) in state.items()}
    results.update(errors)
    results = dict(sorted(results.items()))
    save(results.values(), n, grade, model.control_dt, root=root, model=model)
    return Library(n=n, grade=grade, control_dt=model.control_dt, results=results)


def plan_all(ns: Sequence[int] = (1, 2, 3), grades: Sequence[str] = GRADE_ORDER,
             workers: int | None = None, run_dir: str | None = None,
             root: str | None = None, only: Sequence[str] | None = None,
             on_group: Callable[[Library, float], None] | None = None,
             joint_friction: float = 1.0, last_tip_mass: float = 0.0, link_mass: float = 1.0, cart_mass: float = 1.0, cart_drive: float | None = None) -> list[Library]:
    """Every group, link counts ascending and grades in GRADE_ORDER; then the feasibility files.

    Plans the hardware variant (`joint_friction`, `last_tip_mass`, `link_mass`), with `run_dir` and `root`
    defaulting as in `plan_group`.  `on_group(library, wall_seconds)` is called as each group finishes.  Then
    writes `feasibility.md` and `feasibility.json` under `root` from every library stored there,
    including those of earlier calls.  Returns this call's libraries.
    """
    unknown = set(grades) - set(GRADE_ORDER)
    if unknown:
        raise ValueError(f"unknown grades {sorted(unknown)}; known: {GRADE_ORDER}")
    if workers is None:
        workers = max(1, (os.cpu_count() or 1) - 4)
    root = variant_root(joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive) if root is None else root
    libraries = []
    for n in sorted(set(ns)):
        for grade in (g for g in GRADE_ORDER if g in grades):
            t0 = time.perf_counter()
            lib = plan_group(n, grade, workers, run_dir=run_dir, root=root, only=only,
                             joint_friction=joint_friction, last_tip_mass=last_tip_mass, link_mass=link_mass, cart_mass=cart_mass, cart_drive=cart_drive)
            libraries.append(lib)
            if on_group is not None:
                on_group(lib, time.perf_counter() - t0)

    write_feasibility(root, joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive)
    return libraries


def stored_libraries(root: str | None = None, joint_friction: float = 1.0,
                     last_tip_mass: float = 0.0, link_mass: float = 1.0, cart_mass: float = 1.0, cart_drive: float | None = None) -> list[Library]:
    """Every `n{n}_{grade}.npz` library under `root` (default `variant_root(joint_friction,
    last_tip_mass)`), whichever call planned it, loaded for that hardware variant; by n, then grade."""
    root = variant_root(joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive) if root is None else root
    found = []
    for path in glob.glob(os.path.join(root, "n*_*.npz")):
        m = re.fullmatch(r"n(\d+)_(\w+)\.npz", os.path.basename(path))
        if m:
            n, grade = int(m[1]), m[2]
            model = from_nominal(n, grade, joint_friction=joint_friction, last_tip_mass=last_tip_mass,
                                 link_mass=link_mass, cart_mass=cart_mass, cart_drive=cart_drive)
            found.append(load(n, grade, root, model=model))
    order = {g: i for i, g in enumerate(GRADE_ORDER)}
    return sorted(found, key=lambda lib: (lib.n, order.get(lib.grade, len(order)), lib.grade))


def write_feasibility(root: str | None = None, joint_friction: float = 1.0,
                      last_tip_mass: float = 0.0, link_mass: float = 1.0, cart_mass: float = 1.0, cart_drive: float | None = None) -> list[Library]:
    """`feasibility.md` and `feasibility.json` under `root` (default `variant_root(joint_friction,
    last_tip_mass)`), from every library stored there for that hardware variant; returns them.

    For a variant other than the default, each JSON entry also carries `joint_friction` and
    `mu_joint` (N m per joint), and, for a variant with a tip mass on its last link, also
    `last_tip_mass` (kg); the default table is written as before.
    """
    root = variant_root(joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive) if root is None else root
    libraries = stored_libraries(root, joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive)
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "feasibility.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(feasibility_markdown(libraries, joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive))
    variant = {}
    if joint_friction != 1.0 or last_tip_mass != 0.0 or link_mass != 1.0 or cart_mass != 1.0:
        variant = {"joint_friction": joint_friction, "mu_joint": MU_JOINT * joint_friction}
    if last_tip_mass != 0.0:
        variant["last_tip_mass"] = last_tip_mass
    if link_mass != 1.0:
        variant["link_mass"] = link_mass
    if cart_mass != 1.0:
        variant["cart_mass"] = cart_mass
    if cart_drive is not None and cart_drive != cart_mass:
        variant["cart_drive"] = cart_drive
    table = [{"n": lib.n, "grade": lib.grade, **variant,
              "results": {transition_id(*k): result_meta(r) for k, r in lib.results.items()}}
             for lib in libraries]
    with open(os.path.join(root, "feasibility.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(table, fh, indent=1)
        fh.write("\n")
    return libraries


def group_summary(lib: Library, seconds: float) -> str:
    """One line per group: "n=3 lab: planned 54, hold 8, not_found 2, 41 min"."""
    counts = {s: 0 for s in STATUS_ORDER}
    for r in lib.results.values():
        counts[r.status] = counts.get(r.status, 0) + 1
    parts = [f"{s} {c}" for s, c in counts.items() if c]
    return f"n={lib.n} {lib.grade}: " + ", ".join(parts + [f"{seconds / 60:.0f} min"])
