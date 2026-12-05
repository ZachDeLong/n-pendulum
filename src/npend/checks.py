"""Host-side checks that a parameter set is one the simulator handles faithfully.

Run these on any parameters a sweep builds outside `nominal` (which calls `validate`
itself); the jitted code cannot raise, so it clips or smooths instead and would quietly
simulate something other than what was asked for.
"""

from npend.dynamics import stiffness
from npend.params import D_MAX, PHYS_DT, HardwareParams, PhysParams, SimConfig

# RK4 is stable on the negative real axis up to PHYS_DT * |eig| = 2.785; keep a margin.
STIFFNESS_LIMIT = 2.5


def worst_case(p: PhysParams, frac: float) -> PhysParams:
    """A near-worst per-trial sample for the stiffness check: every friction
    coefficient doubled, cart mass, link masses and inertias at 1 - frac.
    Not the absolute worst: `sample` also varies `l` and `c`, which this leaves nominal."""
    return p._replace(
        m_cart=p.m_cart * (1 - frac), m=p.m * (1 - frac), J=p.J * (1 - frac),
        b_joint=p.b_joint * 2, mu_joint=p.mu_joint * 2,
        b_cart=p.b_cart * 2, mu_cart=p.mu_cart * 2,
    )


def validate(cfg: SimConfig, p: PhysParams, hw: HardwareParams, frac: float) -> None:
    """Raise ValueError if the integrator or the delay line would distort these parameters.

    `frac` is the per-trial uncertainty that `sample` will be called with.
    """
    z = PHYS_DT * stiffness(worst_case(p, frac))
    if z > STIFFNESS_LIMIT:
        raise ValueError(
            f"friction too stiff for RK4: PHYS_DT * stiffness = {z:.3f} at the worst sample "
            f"(friction x2, masses x{1 - frac:g}) exceeds STIFFNESS_LIMIT = {STIFFNESS_LIMIT} "
            f"with PHYS_DT = {PHYS_DT}; links this short or light would give integrator "
            f"artifacts, not physics")
    delay, jitter = int(hw.delay_steps), int(hw.jitter_steps)
    if delay < 0:
        raise ValueError(f"delay_steps must be >= 0, got {delay}")
    if jitter < 0:
        raise ValueError(f"jitter_steps must be >= 0, got {jitter}")
    if delay + jitter > D_MAX - 1:
        raise ValueError(
            f"delay_steps + jitter_steps = {delay} + {jitter} exceeds the delay line "
            f"(D_MAX - 1 = {D_MAX - 1} physics steps); the delay would be silently clipped")
