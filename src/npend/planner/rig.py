"""Plan a library motion again for one rig's own physical parameters.

`replan` repeats the polish solve of each leg's stored motion for the rig's model, warm-started
from the stored motion, checks it against that model and joins the legs into one reference.
What the rig's parameters are (given, or fitted by `npend.control.identify`) is the caller's
business.
"""

import dataclasses

from npend.planner.library import Library, Reference
from npend.planner.model import PlanModel
from npend.planner.nlp import MARGIN, Attempt, polish
from npend.planner.route import join
from npend.planner.verify import check, resample

POLISH_S = 180.0      # wall-clock limit of each leg's solve


def rig_model(model: PlanModel, p) -> PlanModel:
    """`model` with the physical parameters of `p` (a PhysParams); limits and timing unchanged."""
    def tup(a):
        return tuple(float(v) for v in a)

    return dataclasses.replace(model, m_cart=float(p.m_cart), m=tup(p.m), l=tup(p.l), c=tup(p.c), J=tup(p.J),
                               b_joint=tup(p.b_joint), mu_joint=tup(p.mu_joint), b_cart=float(p.b_cart),
                               mu_cart=float(p.mu_cart))


def replan(model: PlanModel, lib: Library, p, chain, keep_unverified: bool = False) -> tuple[Reference | None, str]:
    """(reference, "verified") for the chain of configurations `chain` on the rig `p`, or (None, why)
    when a leg's solve fails or its motion does not pass `check` against the rig's model.
    With `keep_unverified` a solved leg that fails `check` is kept and the note is "not verified, kept"
    (a diagnostic: what the tracker makes of motions the check would refuse)."""
    kept = False
    rig = rig_model(model, p)
    legs = []
    for a, b in zip(chain, chain[1:]):
        stored = lib.reference(a, b)
        attempt = polish(rig, Attempt(True, "stored", 0.0, 0.0, 0, 0.0, lib.results[(tuple(a), tuple(b))].knots, MARGIN),
                         time_limit=POLISH_S)
        if not attempt.ok:
            return None, attempt.status
        if not check(rig, attempt.knots).ok:
            if not keep_unverified:
                return None, "not verified"
            kept = True
        x, f = resample(attempt.knots, lib.control_dt)
        legs.append(Reference(stored.start, stored.target, stored.net, x, f, lib.control_dt))
    return join(legs), "not verified, kept" if kept else "verified"
