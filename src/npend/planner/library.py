"""Reference library: planned transitions stored per link count and grade, and the feasibility table.

`save` and `load` move `Result`s through one `.npz` per (n, grade), without pickle: knot arrays
under keys `"<start>_<target>/<t|x|f|xd>"` and one JSON `meta` entry, which also holds the
fingerprint of the model and tunables they were planned for; `load` refuses a library whose
fingerprint differs from the current one or is missing.  A `Library` hands out
control-rate `Reference`s; `mirror_reference` and `shift_to` let references chain across
whole-turn differences in link angle.  `feasibility_markdown` and `stop_point` summarise which
transitions are possible.

Imports `verify`, and so runs JAX.
"""

import itertools
import json
import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from npend.dynamics import equilibrium
from npend.params import MU_JOINT
from npend.planner.model import PlanModel, from_nominal
from npend.planner.nlp import H_TARGET, LIMIT_NAMES, MARGIN, Knots, Limits
from npend.planner.search import Result, fingerprint, fingerprint_diff
from npend.planner.verify import WINDOW_S, Verdict, resample

TABLE_ORDER = ("hobby", "mid", "lab")     # grades in the feasibility table, least capable first
STATUS_ORDER = ("planned", "hold", "full_limits_only", "unverified", "not_found", "error")
USABLE = ("planned", "hold")              # statuses a Library hands out by default
SHIFT_TOL = math.pi / 2                   # rad; how far `shift_to` lets a reference start from q_now
Config = tuple[int, ...]


class Reference(NamedTuple):
    start: tuple[int, ...]
    target: tuple[int, ...]
    net: tuple[int, ...]
    x: np.ndarray        # (K+1, 2n+2) at the control rate; x[k] is the state at the start of tick k
    f: np.ndarray        # (K,) force held across tick k, newtons
    control_dt: float


@dataclass(frozen=True)
class Library:
    n: int
    grade: str
    control_dt: float
    results: dict[tuple[Config, Config], Result]   # after load, each verdict's three arrays are None

    def reference(self, start, target, allow_full_limits: bool = False) -> Reference:
        start, target = tuple(int(v) for v in start), tuple(int(v) for v in target)
        r = self.results.get((start, target))
        if r is None:
            raise KeyError(f"no result for {transition_id(start, target)} in n={self.n} {self.grade}")
        ok = r.status in USABLE or (allow_full_limits and r.status == "full_limits_only")
        if not ok or r.knots is None:
            raise KeyError(f"{transition_id(start, target)} has status {r.status}, no reference")
        x, f = resample(r.knots, self.control_dt)
        return Reference(start, target, tuple(r.net), x, f, self.control_dt)


def transition_id(start, target) -> str:
    """"0_1", "00_11", "011_101": start and target configurations, one digit per link."""
    return "".join(str(int(v)) for v in start) + "_" + "".join(str(int(v)) for v in target)


def _num(v):
    """A float for JSON: None for None and for non-finite values."""
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _num_back(v) -> float:
    return math.nan if v is None else float(v)


def result_meta(r: Result) -> dict:
    """The JSON-ready fields of a result, everything but the knot arrays, as `save` stores them."""
    m = {
        "start": list(r.start), "target": list(r.target), "status": r.status,
        "net": None if r.net is None else list(r.net),
        "T": _num(r.T), "T_fastest": _num(r.T_fastest),
        "need": {k: _num(v) for k, v in r.need.items()},
        "blocking": r.blocking, "seed": r.seed, "seconds": _num(r.seconds), "message": r.message,
        "attempts": [[_num(T), list(net), seed, status, _num(viol)]
                     for T, net, seed, status, viol in r.attempts],
        "verdict": None,
    }
    v = r.verdict
    if v is not None:
        m["verdict"] = {"ok": bool(v.ok), "window_angle": _num(v.window_angle),
                        "window_cart": _num(v.window_cart), "t_diverge": _num(v.t_diverge),
                        "final_angle": _num(v.final_angle), "use": [_num(u) for u in v.use]}
    return m


def save(results: Iterable[Result], n: int, grade: str, control_dt: float,
         root: str = "data/references", model: PlanModel | None = None) -> str:
    """Write `n{n}_{grade}.npz` under `root` (created if missing); returns its path.

    The header carries `fingerprint(model)` (default `from_nominal(n, grade)`): the model and
    tunables the results were planned for, which `load` checks.
    """
    model = from_nominal(n, grade) if model is None else model
    arrays: dict[str, np.ndarray] = {}
    metas = {}
    for r in results:
        tid = transition_id(r.start, r.target)
        metas[tid] = result_meta(r)
        if r.knots is not None:
            arrays[f"{tid}/t"] = np.asarray(r.knots.t, dtype=float)
            arrays[f"{tid}/x"] = np.asarray(r.knots.x, dtype=float)
            arrays[f"{tid}/f"] = np.asarray(r.knots.f, dtype=float)
            if r.knots.xd is not None:
                arrays[f"{tid}/xd"] = np.asarray(r.knots.xd, dtype=float)
    header = {"n": n, "grade": grade, "control_dt": control_dt, "fingerprint": fingerprint(model),
              "results": metas}
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, f"n{n}_{grade}.npz")
    np.savez(path, meta=np.array(json.dumps(header)), **arrays)
    return path


def load(n: int, grade: str, root: str = "data/references", model: PlanModel | None = None) -> Library:
    """Read `n{n}_{grade}.npz` under `root`.

    Raises ValueError if the library was planned for anything other than `model` (default
    `from_nominal(n, grade)`) and the current tunables, naming the fields that differ, or if it
    carries no fingerprint: such a library is stale and must be planned again.
    """
    path = os.path.join(root, f"n{n}_{grade}.npz")
    model = from_nominal(n, grade) if model is None else model
    with np.load(path, allow_pickle=False) as z:
        header = json.loads(str(z["meta"]))
        if "fingerprint" not in header:
            raise ValueError(f"{path} has no fingerprint of the model and tunables it was planned "
                             "for: it is stale; plan it again")
        differ = fingerprint_diff(header["fingerprint"], fingerprint(model))
        if differ:
            raise ValueError(f"{path} was planned for a different model or tunables (fields that "
                             f"differ: {', '.join(differ)}); plan it again")
        results = {}
        for tid, m in header["results"].items():
            knots = None
            if f"{tid}/x" in z.files:
                knots = Knots(t=z[f"{tid}/t"], x=z[f"{tid}/x"], f=z[f"{tid}/f"],
                              xd=z[f"{tid}/xd"] if f"{tid}/xd" in z.files else None)
            verdict = None
            if m["verdict"] is not None:
                v = m["verdict"]
                verdict = Verdict(ok=v["ok"], window_angle=_num_back(v["window_angle"]),
                                  window_cart=_num_back(v["window_cart"]), t_diverge=v["t_diverge"],
                                  final_angle=_num_back(v["final_angle"]),
                                  use=Limits(*(_num_back(u) for u in v["use"])),
                                  x_ref=None, f_ref=None, x_open=None)
            start, target = tuple(m["start"]), tuple(m["target"])
            results[(start, target)] = Result(
                start=start, target=target, status=m["status"],
                net=None if m["net"] is None else tuple(m["net"]),
                T=m["T"], T_fastest=m["T_fastest"], knots=knots, verdict=verdict,
                need=dict(m["need"]), blocking=m["blocking"], seed=m["seed"],
                attempts=tuple((_num_back(T), tuple(net), seed, status, _num_back(viol))
                               for T, net, seed, status, viol in m["attempts"]),
                seconds=_num_back(m["seconds"]), message=m["message"])
        return Library(n=int(header["n"]), grade=header["grade"],
                       control_dt=float(header["control_dt"]), results=results)


def _shift_turns(x: np.ndarray, turns: np.ndarray) -> np.ndarray:
    out = np.array(x, dtype=float)
    out[:, 1:1 + len(turns)] += 2 * np.pi * turns
    return out


def mirror_reference(ref: Reference) -> Reference:
    """The reference with the cart and every link swinging the other way, starting at `equilibrium(start)`."""
    n = len(ref.start)
    x = -np.asarray(ref.x)
    eq = np.asarray(equilibrium(ref.start))
    turns = np.round((eq[1:] - x[0, 1:1 + n]) / (2 * np.pi))
    return ref._replace(net=tuple(-v for v in ref.net), x=_shift_turns(x, turns), f=-np.asarray(ref.f))


def shift_to(ref: Reference, q_now: np.ndarray) -> Reference:
    """Add whole turns to each link angle so the reference starts at the angles nearest `q_now[1:]`.

    Raises ValueError if, after the shift, a link's start angle is still more than SHIFT_TOL from
    `q_now`: the reference does not start where the links are.
    """
    n = len(ref.start)
    q_now = np.asarray(q_now, dtype=float)
    turns = np.round((q_now[1:1 + n] - ref.x[0, 1:1 + n]) / (2 * np.pi))
    x = _shift_turns(ref.x, turns)
    off = np.abs(x[0, 1:1 + n] - q_now[1:1 + n])
    if (off > SHIFT_TOL).any():
        i = int(np.argmax(off))
        raise ValueError(f"link {i + 1} of {transition_id(ref.start, ref.target)} starts {off[i]:.2f} rad "
                         f"from q_now after whole-turn shifts (more than {SHIFT_TOL:.2f})")
    return ref._replace(x=x)


def _grid(lib: Library) -> list[str]:
    configs = list(itertools.product((0, 1), repeat=lib.n))
    names = ["".join(map(str, c)) for c in configs]
    rows = ["| start \\ target | " + " | ".join(names) + " |",
            "|" + "---|" * (len(names) + 1)]
    for s, sn in zip(configs, names):
        cells = []
        for g in configs:
            r = lib.results.get((s, g))
            cells.append("" if r is None else _cell(r))
        rows.append(f"| {sn} | " + " | ".join(cells) + " |")
    return rows


def _cell(r: Result) -> str:
    if r.status == "planned":
        return f"{r.T:.1f} s"
    if r.status == "hold":
        return "hold"
    if r.status == "full_limits_only":
        return f"full {r.T:.1f} s"
    if r.status == "unverified":
        return "sim ✗"
    if r.status == "not_found":
        if not r.need:
            return "not probed"
        factor = None if r.blocking is None else r.need.get(r.blocking)
        return "✗" if factor is None else f"{r.blocking} ×{factor:.2f}"
    return "error"


def _need_text(name: str, need: dict) -> str:
    if name not in need:
        return f"{name} not probed"
    return f"{name} " + ("none" if need[name] is None else f"×{need[name]:.2f}")


def _need_line(r: Result) -> str:
    text = f"- {transition_id(r.start, r.target)}: {r.status}"
    if r.blocking:
        text += f", blocking {r.blocking}"
    if r.status != "error":
        names = list(LIMIT_NAMES)
        if "all" in r.need or all(r.need.get(k) is None for k in LIMIT_NAMES):
            names.append("all")                   # probed only when no single limit solves
        text += "; need " + ", ".join(_need_text(k, r.need) for k in names)
    if r.message:
        text += f"; {r.message}"
    return text


def _sorted(libraries: Sequence[Library]) -> list[Library]:
    order = {g: i for i, g in enumerate(TABLE_ORDER)}
    return sorted(libraries, key=lambda lib: (lib.n, order.get(lib.grade, len(order))))


def feasibility_markdown(libraries: Sequence[Library], joint_friction: float = 1.0,
                         last_tip_mass: float = 0.0, link_mass: float = 1.0, cart_mass: float = 1.0,
                         cart_drive: float | None = None) -> str:
    """The feasibility document: opening paragraph, then a section per library.

    For a hardware variant other than the default, the paragraph opens by naming it: its joint
    friction, and, when it has one, the tip mass on its last link.
    """
    _, sentence = stop_point(libraries)
    friction = (f"{joint_friction:g} times the default joint Coulomb friction "
                f"({MU_JOINT * joint_friction:g} N m per joint)")
    if link_mass != 1.0:
        tip = "" if last_tip_mass == 0.0 else f", a {last_tip_mass:g} kg point mass at the far end of the last link"
        variant = (f"These tables are for the hardware variant with links {link_mass:g} times the default weight"
                   f"{tip} and {friction}. ")
        if cart_mass != 1.0:
            variant = variant[:-2] + f", on a cart {cart_mass:g} times the grade's own (its friction with it). "
        if cart_drive is not None and cart_drive != cart_mass:
            variant = (variant[:-2] + f", on a cart {cart_mass:g} times the grade's own mass with the friction and force "
                       f"limit of a cart {cart_drive:g} times the grade's. ")
    elif last_tip_mass != 0.0:
        variant = (f"These tables are for the hardware variant with {friction} and a {last_tip_mass:g} kg "
                   "point mass at the far end of the last link. ")
    elif joint_friction != 1.0:
        variant = f"These tables are for the hardware variant with {friction}. "
    else:
        variant = ""
    out = [
        "# Feasibility of planned transitions",
        "",
        variant + f"Plans keep force within {MARGIN.force:g}, top speed within {MARGIN.speed:g} and track "
        f"half-length within {MARGIN.track:g} of each grade's limits. `planned` means consistent "
        f"with the idealized simulator at nominal parameters over {WINDOW_S:g} s open-loop windows, "
        "with no motor lag, delay, noise or parameter spread; it is not evidence that a controller "
        "can track the reference. \"Not found\" comes from a local solver and is not proof that no "
        "motion exists; a `need` factor comes from search-grade solves (wide friction smoothing, "
        f"{H_TARGET:g} s grid) that were neither polished nor verified, so it is an estimate of an upper "
        "bound. " + sentence,
        "",
    ]
    for lib in _sorted(libraries):
        counts = {s: 0 for s in STATUS_ORDER}
        for r in lib.results.values():
            counts[r.status] = counts.get(r.status, 0) + 1
        out += [f"## n = {lib.n}, {lib.grade}", "",
                ", ".join(f"{s} {c}" for s, c in counts.items() if c), ""]
        out += _grid(lib)
        failed = [r for _, r in sorted(lib.results.items()) if r.status not in USABLE]
        if failed:
            out.append("")
            out += [_need_line(r) for r in failed]
        out.append("")
    return "\n".join(out)


def stop_point(libraries: Sequence[Library]) -> tuple[bool, str]:
    """Whether every three-link transition on the lab grade is planned or a hold."""
    lab = next((lib for lib in libraries if lib.n == 3 and lib.grade == "lab"), None)
    if lab is None:
        return False, "Three-link lab has not been planned."
    configs = list(itertools.product((0, 1), repeat=3))
    failed = []
    for s, g in itertools.product(configs, configs):
        r = lab.results.get((s, g))
        if r is None:
            failed.append(f"{transition_id(s, g)} (not planned)")
        elif r.status not in USABLE:
            detail = r.status if r.blocking is None else f"{r.status}, blocked by {r.blocking}"
            failed.append(f"{transition_id(s, g)} ({detail})")
    if not failed:
        return True, "Every three-link transition on lab is planned or a hold."
    return False, (f"{len(failed)} three-link lab transitions are not planned: "
                   + "; ".join(failed) + ".")
