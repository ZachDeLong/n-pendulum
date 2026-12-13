"""Stage 6: score one point of a sensitivity sweep, or write the table of every point scored so far.

usage (from the repository root):
  ./dev python scripts/stage6.py run --point base
  ./dev python scripts/stage6.py run --point push_0.10 --set push_scale=0.10
  ./dev python scripts/stage6.py report [--out docs/reports/stage-6/results.md]

A point is the base of stage 6 (docs/reports/stage-6/plan.md) with the --set figures changed: three links
on `mid`, the base rig (`params.BASE_RIG`), each rig identified from a 2 s calibration run, the motion
planned again for the fit, the classical tracker with the integral hold and the measured encoder offsets,
`full` realism, 60 rigs on seed 21.  `run` scores the eight transitions of TRANSITIONS on those rigs with
`scripts/score_calibrated.py`, one after another, into out/stage6/<point>/<start>_<target>.jsonl; the
rigs are identified once, in the first transition's run, and the others take their fits from it.
Everything is appended and resumable: a rerun does only what is missing.  --grade, --seed, --rigs,
--transitions, --identify, --rig, --joint-friction, --link-mass, --cart-mass, --cart-drive and --plain-hold change the base itself (give such a run
its own --point name).

`report` reads every point under out/stage6 and writes one table: per transition the successes under the
links-only rule and with the cart judged, and the pooled rate over the transitions that do not end at 011
with its 95% Wilson interval, taken at an effective number of trials because the transitions share
their rigs (`clustered`); `--pool A,B` adds rows that pool points, such as two seeds.  000 to 011 is reported on its own: holding 011 on `mid` is the known weak
case and would otherwise set every pooled figure.
"""

import argparse
import glob
import json
import math
import os
import subprocess
import sys

TRANSITIONS = ("000_111", "101_111", "111_000", "010_101", "110_001", "100_010", "011_100", "000_011")
SEED, RIGS, GRADE, IDENTIFY = 21, 60, "mid", 2.0
RIGS_OF = {"base": dict(joint_friction=0.2, link_mass=10.0, cart_mass=5.0),    # params.BASE_RIG
           "cart1": dict(joint_friction=0.2, link_mass=10.0, cart_mass=1.0),   # the base before the cart ruling: the grade's cart
           "light": dict(joint_friction=0.02, link_mass=1.0, cart_mass=1.0)}   # the low-friction variant of probes 4 to 21
ROOT = "out/stage6"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of k successes in n."""
    return (math.nan, math.nan) if n == 0 else wilson_float(k / n, n, z)


def clustered(records: list) -> tuple[int, int, float, float, float]:
    """(successes, trials, low, high, design effect) of trials that share rigs.

    The transitions of a point are scored on the same 60 rigs, so the trials of one rig are not independent:
    a rig that is hard for one transition tends to be hard for another.  The interval is the 95% Wilson
    interval at the effective number of trials, n / deff, where deff is the design effect of the rigs as
    clusters (the ratio estimator's variance over rigs against the binomial variance; at least 1, and 1 when
    there is no failure to estimate it from).  A rig is (seed, trial)."""
    k, n = sum(bool(r["success"]) for r in records), len(records)
    if n == 0:
        return 0, 0, math.nan, math.nan, math.nan
    rigs: dict = {}
    for r in records:
        key = (r.get("seed"), r["trial"])
        y, m = rigs.get(key, (0, 0))
        rigs[key] = (y + bool(r["success"]), m + 1)
    ph, c = k / n, len(rigs)
    deff = 1.0
    if 0 < k < n and c > 1:
        var_clu = c / (c - 1) * sum((y - ph * m) ** 2 for y, m in rigs.values()) / n ** 2
        deff = max(1.0, var_clu / (ph * (1 - ph) / n))
    lo, hi = wilson_float(ph, n / deff)
    return k, n, lo, hi, deff


def wilson_float(ph: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a rate ph over n trials, n not necessarily whole."""
    d = 1 + z * z / n
    mid, half = (ph + z * z / (2 * n)) / d, z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def run(args):
    folder = os.path.join(ROOT, args.point)
    os.makedirs(folder, exist_ok=True)
    rig = RIGS_OF[args.rig]
    first = None
    for tid in args.transitions:
        start, target = tid.split("_")
        out = os.path.join(folder, tid + ".jsonl")
        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "score_calibrated.py"), "--n", str(args.n),
               "--grade", args.grade, "--joint-friction", f"{rig['joint_friction']:g}", "--link-mass", f"{rig['link_mass']:g}",
               "--cart-mass", f"{rig['cart_mass']:g}", "--start", start, "--target", target, "--trials", str(args.rigs), "--seed", str(args.seed),
               "--identify", f"{args.identify:g}", "--workers", str(args.workers), "--out", out]
        if not args.plain_hold:
            cmd += ["--integral", "--use-offsets"]
        if args.joint_friction is not None:
            cmd[cmd.index("--joint-friction") + 1] = f"{args.joint_friction:g}"
        if args.link_mass is not None:
            cmd[cmd.index("--link-mass") + 1] = f"{args.link_mass:g}"
        if args.cart_mass is not None:
            cmd[cmd.index("--cart-mass") + 1] = f"{args.cart_mass:g}"
        if args.cart_drive is not None:
            cmd += ["--cart-drive", f"{args.cart_drive:g}"]
        if args.keep_unverified:
            cmd += ["--keep-unverified"]
        if args.set:
            cmd += ["--set", *args.set]
        if first is not None:
            cmd += ["--fits-from", first]
        print("+ " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        first = out if first is None else first


def _point(folder: str) -> dict:
    """{transition id: list of records} of one point's folder."""
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        with open(path, encoding="utf-8") as fh:
            out[os.path.basename(path)[:-6]] = [json.loads(line) for line in fh if line.strip()]
    return out


def _pooled_cells(rs: list) -> list[str]:
    """The two pooled cells of a row: links-only and cart judged, each with its rigs-as-clusters interval."""
    if not rs:
        return ["", ""]
    k, n, lo, hi, deff = clustered(rs)
    kc, _, loc, hic, _ = clustered([dict(r, success=r.get("success_cart", False)) for r in rs])
    return [f"{k} of {n}, {100 * k / n:.1f}% ({100 * lo:.1f} to {100 * hi:.1f}; deff {deff:.2f})",
            f"{kc} of {n}, {100 * kc / n:.1f}% ({100 * loc:.1f} to {100 * hic:.1f})"]


def _all_transitions(folder: str, name: str = "the base point") -> list[str]:
    """The section for a point once more than TRANSITIONS has been scored there: every transition's count
    under both rules, as a start-by-target table, and the totals by target."""
    recs = {t: rs for t, rs in _point(folder).items() if len(rs) == RIGS}
    if len(recs) <= len(TRANSITIONS):
        return []
    cfgs = [f"{i:03b}" for i in range(8)]
    lines = ["", f"## Every transition scored on {name}", "",
             f"{len(recs)} of 56 transitions scored. Each cell is successes of {RIGS} under the links-only rule, then with "
             "the cart judged (in brackets); rows are the start, columns the target. A transition passes at 57 or more. "
             "Intervals in the second table take rigs as clusters, as above.", "",
             "| start | " + " | ".join(cfgs) + " |", "|" + "---|" * 9]
    for a in cfgs:
        row = [a]
        for b in cfgs:
            rs = recs.get(f"{a}_{b}")
            row.append("" if rs is None else
                       f"{sum(r['success'] for r in rs)} ({sum(r.get('success_cart', False) for r in rs)})")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "| target | transitions scored | passing | trials | cart judged |", "|---|---|---|---|---|"]
    groups = [(b, [t for t in recs if t.endswith("_" + b)]) for b in cfgs]
    groups += [("not 011", [t for t in recs if not t.endswith("_011")]), ("all", list(recs))]
    for name, ts in groups:
        if not ts:
            continue
        rs = [r for t in ts for r in recs[t]]
        passing = sum(sum(r["success"] for r in recs[t]) >= 0.95 * len(recs[t]) for t in ts)
        lines.append(f"| {name} | {len(ts)} | {passing} | " + " | ".join(_pooled_cells(rs)) + " |")
    return lines


def _both_seeds(a: str, b: str) -> list[str]:
    """The section pooling two points transition by transition, once both have more than TRANSITIONS scored."""
    ra = {t: rs for t, rs in _point(a).items() if len(rs) == RIGS}
    rb = {t: rs for t, rs in _point(b).items() if len(rs) == RIGS}
    both = sorted(set(ra) & set(rb))
    if len(both) <= len(TRANSITIONS):
        return []
    count = lambda rs: sum(r["success"] for r in rs)
    low = [f"{t.replace('_', ' to ')} {count(ra[t])} and {count(rb[t])}" for t in both
           if count(ra[t]) + count(rb[t]) < 0.95 * 2 * RIGS]
    lines = ["", "## Both seeds of the base point, transition by transition", "",
             f"{len(both)} transitions scored on both seeds, {2 * RIGS} rigs each. A transition passes here when its two "
             "counts together are 95% or more. Intervals take rigs as clusters.", "",
             "| target | transitions | passing on both seeds | passing pooled | trials | cart judged |", "|" + "---|" * 6]
    cfgs = [f"{i:03b}" for i in range(8)]
    groups = [(c, [t for t in both if t.endswith("_" + c)]) for c in cfgs]
    groups += [("not 011", [t for t in both if not t.endswith("_011")]), ("all", both)]
    for name, ts in groups:
        if not ts:
            continue
        each = sum(count(ra[t]) >= 0.95 * RIGS and count(rb[t]) >= 0.95 * RIGS for t in ts)
        pooled = sum(count(ra[t]) + count(rb[t]) >= 0.95 * 2 * RIGS for t in ts)
        rs = [r for t in ts for r in ra[t] + rb[t]]
        lines.append(f"| {name} | {len(ts)} | {each} | {pooled} | " + " | ".join(_pooled_cells(rs)) + " |")
    lines += ["", "Under 95% with the two seeds together (counts of 60 on each seed): " + ("; ".join(low) or "none") + "."]
    return lines


def _other_links(folders: list[str]) -> list[str]:
    """The section for the points with one or two links: one row a point."""
    rows = []
    for folder in folders:
        recs = {t: rs for t, rs in _point(folder).items() if len(rs) == RIGS}     # finished transitions only
        if not recs:
            continue
        any_rec = next(iter(recs.values()))[0]
        low = [f"{t.replace('_', ' to ')} {sum(r['success'] for r in rs)} of {len(rs)}" for t, rs in recs.items()
               if sum(r["success"] for r in rs) < 0.95 * len(rs)]
        passing = len(recs) - len(low)
        rows.append(f"| {os.path.basename(folder)} | {any_rec['n']} | {any_rec['grade']} | {len(recs)} | {passing} | "
                    + " | ".join(_pooled_cells([r for rs in recs.values() for r in rs])) + f" | {'; '.join(low) or 'none'} |")
    if not rows:
        return []
    return ["", "## One and two links", "",
            "The base rig's links and joint friction on a cart five times the grade's own, every transition of the link "
            "count, 60 rigs each. Pooled over all of a point's transitions, rigs as clusters.", "",
            "| point | links | grade | transitions | passing | trials | cart judged | under 95% |", "|" + "---|" * 8] + rows


def _chains(path: str) -> list[str]:
    """The section for the chained runs of `scripts/score_calibrated_chains.py` on the base rig."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        recs = [json.loads(line) for line in fh if line.strip()]
    if not recs:
        return []
    length = recs[0]["length"]
    rigs: dict = {}
    for r in recs:
        rigs.setdefault(r["rig"], []).append(r)
    whole = sum(len(v) == length and v[-1]["success"] for v in rigs.values())
    bad = [v[-1] for v in rigs.values() if not v[-1]["success"]]
    ok = sum(r["success"] for r in recs)
    lo, hi = wilson(ok, len(recs))
    lines = ["", "## Chains", "",
             f"Each rig does a random walk of {length} transitions from all-down, each starting from the plant state the "
             "last one ended in; a rig's chain stops at its first failure.", "",
             "| rigs | finished the chain | steps | steps passed | failed steps by target | failed steps by kind |", "|" + "---|" * 6]
    by_target, by_kind = {}, {}
    for r in bad:
        t = r["transition"].split("_")[1]
        by_target[t] = by_target.get(t, 0) + 1
        kind = ("not replanned" if r.get("replan_status") not in (None, "verified") else
                "plant failed" if r["failed"] else "links outside the band")
        by_kind[kind] = by_kind.get(kind, 0) + 1
    fmt = lambda d: ", ".join(f"{k}: {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])) or "none"  # noqa: E731
    lines.append(f"| {len(rigs)} | {whole} | {len(recs)} | {ok}, {100 * ok / len(recs):.1f}% ({100 * lo:.1f} to "
                 f"{100 * hi:.1f}) | {fmt(by_target)} | {fmt(by_kind)} |")
    return lines


def report(args):
    lines = ["# Stage 6 results", "",
             "Written by `scripts/stage6.py report` from the trial records under `out/stage6`. Each cell is successes "
             "of trials under the links-only rule, then with the cart judged as well (in brackets). \"Pooled\" is over "
             "the transitions that do not end at 011, links-only rule, with its 95% Wilson interval taken at the "
             "effective number of trials: the transitions of a point share their rigs, so trials of one rig are "
             "not independent, and the trials are divided by the design effect (deff) of the rigs as clusters. "
             "The last column is the same with the cart judged.", ""]
    points = sorted(d for d in glob.glob(os.path.join(ROOT, "*")) if os.path.isdir(d))
    fewer = [d for d in points if any(rs[0]["n"] != 3 for rs in _point(d).values() if rs)]
    points = [d for d in points if d not in fewer]                       # three links only in the tables below
    tids = [t for t in TRANSITIONS]
    head = ["point", "set"] + [t.replace("_", " to ") for t in tids] + ["pooled", "pooled, cart judged"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for folder in points:
        recs = _point(folder)
        if not recs:
            continue
        any_rec = next(iter(recs.values()))[0]
        what = [f"{k}={v:g}" for k, v in any_rec.get("overrides", {}).items()]
        if any_rec["grade"] != GRADE:
            what.append(f"grade {any_rec['grade']}")
        if (any_rec["joint_friction"], any_rec.get("link_mass", 1.0)) != (0.2, 10.0):
            what.append(f"joint friction {any_rec['joint_friction']:g}, link weight {any_rec.get('link_mass', 1.0):g}")
        if any_rec.get("cart_mass", 1.0) != 5.0:
            what.append(f"cart {any_rec.get('cart_mass', 1.0):g} times the grade's")
        if any_rec.get("cart_drive") is not None:
            what.append(f"cart friction and force of one {any_rec['cart_drive']:g} times the grade's")
        if "rest_s" not in any_rec.get("cart_rule", {}):
            what.append("cart speed judged at the last tick")
        if not any_rec.get("integral", False):
            what.append("plain hold")
        if any_rec.get("keep_unverified"):
            what.append("unverified replans tracked")
        row = [os.path.basename(folder), ", ".join(what) or "none"]
        pooled = []
        for t in tids:
            rs = recs.get(t)
            if not rs:
                row.append("")
                continue
            ok, okc = sum(r["success"] for r in rs), sum(r.get("success_cart", False) for r in rs)
            row.append(f"{ok} of {len(rs)} ({okc})")
            if not t.endswith("_011"):
                pooled += rs
        row += _pooled_cells(pooled)
        lines.append("| " + " | ".join(row) + " |")
    if args.pool:
        lines += ["", "## Points pooled", "",
                  "The same columns over several points (for a second seed: other rigs), rigs as clusters.", "",
                  "| points | " + " | ".join(head[2:]) + " |", "|" + "---|" * (len(head) - 1)]
        for group in args.pool:
            names = group.split(",")
            if not all(os.path.isdir(os.path.join(ROOT, nm)) for nm in names):
                continue
            recs = [_point(os.path.join(ROOT, nm)) for nm in names]
            row, pooled = [" + ".join(names)], []
            for t in tids:
                rs = [r for pt in recs for r in pt.get(t, [])]
                if not rs:
                    row.append("")
                    continue
                k, n, lo, hi, _ = clustered(rs)
                row.append(f"{k} of {n} ({sum(r.get('success_cart', False) for r in rs)}), "
                           f"{100 * k / n:.1f}% ({100 * lo:.1f} to {100 * hi:.1f})")
                if not t.endswith("_011"):
                    pooled += rs
            row += _pooled_cells(pooled)
            lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Failures by kind", "",
              "| point | trials | calibration left the track | not replanned | plant failed (track end or fall) | "
              "links outside the band | cart not at rest near the centre only | median cart at end, cm | "
              "largest cart excursion in the hold, cm |", "|" + "---|" * 9]
    for folder in points:
        rs = [r for v in _point(folder).values() for r in v]
        if not rs:
            continue
        cal = sum(r.get("replan_status") == "calibration left the track" for r in rs)
        unplanned = sum(r.get("replan_status") not in (None, "verified", "not verified, kept", "calibration left the track") for r in rs)
        plant = sum(r["failed"] for r in rs) - cal - unplanned
        band = sum((not r["failed"]) and (not r["success"]) for r in rs)
        cart = sum(r["success"] and not r.get("success_cart", False) for r in rs)
        ends = sorted(abs(r["end_cart_m"]) for r in rs if r["success"] and "end_cart_m" in r)
        holds = [r["hold_cart_m"] for r in rs if r["success"] and "hold_cart_m" in r]
        lines.append(f"| {os.path.basename(folder)} | {len(rs)} | {cal} | {unplanned} | {plant} | {band} | {cart} | "
                     f"{100 * ends[len(ends) // 2]:.1f} | {100 * max(holds):.0f} |" if ends else
                     f"| {os.path.basename(folder)} | {len(rs)} | {cal} | {unplanned} | {plant} | {band} | {cart} | | |")
    lines += _all_transitions(os.path.join(ROOT, "base"))
    lines += _all_transitions(os.path.join(ROOT, "base_seed22"), "the base point's second seed (22)")
    lines += _both_seeds(os.path.join(ROOT, "base"), os.path.join(ROOT, "base_seed22"))
    lines += _other_links(fewer)
    lines += _chains(os.path.join(os.path.dirname(ROOT), "stage6_chains", "base.jsonl"))
    text = "\n".join(lines) + "\n"
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("--point", required=True, help="name of the point: its folder under out/stage6")
    r.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="as scripts/score_calibrated.py --set")
    r.add_argument("--rig", default="base", choices=sorted(RIGS_OF))
    r.add_argument("--n", type=int, default=3, choices=[1, 2, 3], help="links (give --transitions for 1 and 2)")
    r.add_argument("--grade", default=GRADE, choices=["lab", "mid", "hobby"])
    r.add_argument("--seed", type=int, default=SEED)
    r.add_argument("--rigs", type=int, default=RIGS)
    r.add_argument("--identify", type=float, default=IDENTIFY, help="s of calibration run")
    r.add_argument("--transitions", nargs="+", default=list(TRANSITIONS))
    r.add_argument("--plain-hold", action="store_true",
                   help="the hold of probes 4 to 21: no integral state, encoder offsets not removed")
    r.add_argument("--joint-friction", type=float, default=None,
                   help="another joint friction than the rig's (multiple of MU_JOINT); its library must be planned")
    r.add_argument("--link-mass", type=float, default=None,
                   help="another link weight than the rig's (multiple of the starting links); its library must be planned")
    r.add_argument("--cart-mass", type=float, default=None, help="cart as a multiple of the grade's, in place of the rig's")
    r.add_argument("--cart-drive", type=float, default=None,
                   help="cart friction and force limit of a cart this multiple of the grade's, with the mass of --cart-mass "
                        "(or the rig's): the cart's mass alone changes; its library must be planned with the same --cart-drive")
    r.add_argument("--keep-unverified", action="store_true",
                   help="diagnostic: track replanned motions that fail their check (scripts/score_calibrated.py)")
    r.add_argument("--workers", type=int, default=4)
    r.set_defaults(fn=run)
    t = sub.add_parser("report")
    t.add_argument("--out", default=None)
    t.add_argument("--pool", nargs="*", default=["base,base_seed22"], metavar="A,B",
                   help="points to pool, comma-separated (default: the base on seeds 21 and 22)")
    t.set_defaults(fn=report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
