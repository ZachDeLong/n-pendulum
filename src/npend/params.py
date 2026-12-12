"""Physical parameters, hardware grades and per-trial randomization."""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

PHYS_DT = 2.5e-4
G = 9.81
D_MAX = 64
PUSH_STEPS = 80
# The fourth length continues the pattern of the first three; like them it is a starting value, not a design.
LINK_LENGTHS = (0.30, 0.25, 0.20, 0.15)
ROD_DENSITY = 0.1
TIP_MASS = 0.05

ENC_OFFSET_MAX = 8.7e-4

MU_JOINT = 1e-3            # N m, default joint Coulomb friction
# joint_friction of the low-friction hardware variant: mu_joint = 0.02 * MU_JOINT = 2e-5 N m.  Neither
# value is measured: 2e-5 N m is an unverified estimate (Claude's, from the standard bearing-friction
# formula) for a joint on small open ball bearings with a contactless encoder; seals, slip rings or
# encoder cabling on joints 2 and 3 would raise it.  Tracker results are steep in it (three links, lab,
# full realism, seed 0: 0.875 / 0.455 / 0.135 success at 0.02 / 0.05 / 0.1; docs/reference/tracker.md).
LOW_JOINT_FRICTION = 0.02
# Design B: ordinary joints (0.3 x MU_JOINT = 3e-4 N m) with a 0.3 kg point mass at the far end of the
# last link.  Design choices from a hold-only simulation study (docs/reports/stage-3a/mass-study.md),
# not measured hardware.
DESIGN_B = dict(joint_friction=0.3, last_tip_mass=0.3)
# The base rig of stage 6 (docs/reports/rulings.md, 2026-12-10): links ten times the weight of the
# starting ones (0.8, 0.75 and 0.2 kg for three links) on joints of 2e-4 N m Coulomb friction and
# 1e-3 N m s viscous friction, on a cart five times the grade's.  Link weights are those of built rigs and
# the friction is two ordinary instrument bearings with a contactless encoder and a few times
# margin (sources in the review linked from rulings.md); it is still not a measured rig.  With the
# cart, its friction and the force limit also ten times larger this rig would move exactly as the
# low-friction variant does; with another cart it does not, so it has its own libraries.
# The cart is five times the grade's (Zach, 2026-12-10: 5 kg for mid, force limit 202.5 N): on the
# grade's own 1 kg cart the links (1.75 kg) outweigh the cart and holds at 011 run it off the track
# (docs/reports/stage-6/plan.md, runs 1 and 1c).  Its friction is taken five times larger with it,
# so this rig moves exactly as links of twice the starting weight on the grade's cart would.
BASE_RIG = dict(joint_friction=0.2, link_mass=10.0, cart_mass=5.0)

# track length m, peak accel m/s^2, top speed m/s, cart mass kg, encoder bits,
# control rate Hz, delay s, parameter uncertainty, motor lag s, cart resolution m, jitter s
GRADES = {
    "hobby": dict(track=1.0, accel=20.0, v_max=2.0, m_cart=0.5, bits=12, rate=500,
                  delay=4e-3, uncertainty=0.10, motor_lag=5e-3, cart_res=2.5e-5, jitter=5e-4),
    "mid": dict(track=1.5, accel=30.0, v_max=3.0, m_cart=1.0, bits=16, rate=1000,
                delay=2e-3, uncertainty=0.05, motor_lag=2e-3, cart_res=1.5e-6, jitter=2.5e-4),
    "lab": dict(track=2.0, accel=50.0, v_max=5.0, m_cart=2.0, bits=20, rate=2000,
                delay=5e-4, uncertainty=0.02, motor_lag=1e-3, cart_res=1e-6, jitter=0.0),
}


class PhysParams(NamedTuple):
    m_cart: Array    # ()
    m: Array         # (n,) link mass, kg
    l: Array         # (n,) joint-to-joint length, m
    c: Array         # (n,) near joint to centre of mass, m
    J: Array         # (n,) inertia about centre of mass, kg m^2
    b_joint: Array   # (n,) viscous, N m s/rad
    mu_joint: Array  # (n,) Coulomb, N m
    b_cart: Array    # () viscous, N s/m
    mu_cart: Array   # () Coulomb, N


class HardwareParams(NamedTuple):
    f_max: Array         # () N
    v_max: Array         # () m/s
    tau_motor: Array     # () s
    track_half: Array    # () m
    cart_res: Array      # () m per count
    enc_res: Array       # () rad per count
    enc_offset: Array    # (n,) rad
    delay_steps: Array   # () int32, physics steps
    jitter_steps: Array  # () int32, physics steps
    push_rate: Array     # () pushes per second
    push_scale: Array    # () fraction of reference load


class SimConfig(NamedTuple):  # static, hashable
    n: int
    substeps: int  # physics steps per control tick
    control_dt: float


def _f(x) -> Array:
    return jnp.asarray(x, dtype=jnp.float64)


def link_from_rod(length: float, tip_mass: float, rod_scale: float = 1.0) -> tuple[float, float, float]:
    """Uniform rod of `length` at ROD_DENSITY * `rod_scale` plus a point mass at its far end.

    Returns (m, c, J): total mass, near joint to centre of mass, inertia about it.
    """
    m_rod = ROD_DENSITY * rod_scale * length
    m = m_rod + tip_mass
    c = (m_rod * length / 2 + tip_mass * length) / m
    J = (m_rod * length**2 / 12 + m_rod * (length / 2 - c) ** 2
         + tip_mass * (length - c) ** 2)
    return m, c, J


def _grade(grade: str) -> dict:
    if grade not in GRADES:
        raise ValueError(f"unknown grade {grade!r}; expected one of {sorted(GRADES)}")
    return GRADES[grade]


def uncertainty(grade: str) -> float:
    """Per-trial parameter uncertainty of a grade: the `frac` to pass to `sample`."""
    return _grade(grade)["uncertainty"]


def _phys_steps(seconds: float, what: str) -> int:
    """`seconds` as a whole number of physics steps; raise if it is not one."""
    k = round(seconds / PHYS_DT)
    if abs(k * PHYS_DT - seconds) > 1e-9 * max(abs(seconds), PHYS_DT):
        raise ValueError(f"{what} {seconds} s is not a whole number of physics steps "
                         f"(PHYS_DT = {PHYS_DT} s)")
    return k


def _exact(name: str, value: float) -> None:
    """Raise ValueError unless `value` is >= 0 and written exactly by `:g` (so it has a directory of
    its own: 0.0200001 would share 0.02's)."""
    if not value >= 0 or float(f"{value:g}") != value:
        raise ValueError(f"{name} {value!r} has no directory of its own: it must be "
                         f">= 0 and written exactly by :g ({value:g})")


def variant_suffix(joint_friction: float = 1.0, last_tip_mass: float = 0.0, link_mass: float = 1.0, cart_mass: float = 1.0,
                   cart_drive: float | None = None) -> str:
    """Path suffix of a hardware variant: "" for the default, else "_jf<joint_friction>" when the
    joint friction is not the default, then "_tip<last_tip_mass>" when the tip mass is not zero,
    then "_lm<link_mass>" when the link weight is not the default, then "_cm<cart_mass>" when the
    cart is not the grade's own, then "_cd<cart_drive>" when the cart's friction and force limit are
    not those of its own mass (see `nominal`).

    Raises ValueError for a value that `:g` does not write exactly (0.0200001 would share
    0.02's directory), and for a negative or NaN one.
    """
    _exact("joint_friction", joint_friction)
    _exact("last_tip_mass", last_tip_mass)
    _exact("link_mass", link_mass)
    _exact("cart_mass", cart_mass)
    if cart_drive is not None:
        _exact("cart_drive", cart_drive)
    return (("" if joint_friction == 1.0 else f"_jf{joint_friction:g}")
            + ("" if last_tip_mass == 0.0 else f"_tip{last_tip_mass:g}")
            + ("" if link_mass == 1.0 else f"_lm{link_mass:g}")
            + ("" if cart_mass == 1.0 else f"_cm{cart_mass:g}")
            + ("" if cart_drive is None or cart_drive == cart_mass else f"_cd{cart_drive:g}"))


def variant_root(joint_friction: float = 1.0, last_tip_mass: float = 0.0, link_mass: float = 1.0, cart_mass: float = 1.0,
                 cart_drive: float | None = None) -> str:
    """Where the reference libraries of a hardware variant live: "data/references" for the
    default, else "data/references" plus `variant_suffix` (e.g. "data/references_jf0.3_tip0.3")."""
    return "data/references" + variant_suffix(joint_friction, last_tip_mass, link_mass, cart_mass, cart_drive)


def nominal(n: int, grade: str, length_scale: float = 1.0, joint_friction: float = 1.0,
            last_tip_mass: float = 0.0, link_mass: float = 1.0, cart_mass: float = 1.0,
            cart_drive: float | None = None) -> tuple[SimConfig, PhysParams, HardwareParams]:
    """Nominal parameters of a grade, checked with `checks.validate` before return.

    `joint_friction` scales the joint Coulomb friction `mu_joint` (default MU_JOINT); everything
    else, joint viscous friction and cart friction included, is unchanged.  `last_tip_mass` (kg)
    is a point mass at the far end of the last link (for one link, the only link); the other
    links and every length are unchanged, and the force limit follows the new total mass.
    `link_mass` multiplies the weight of every link (rod and end mass, so mass and inertia; not
    `last_tip_mass`, which is given in kg) and the joints' viscous friction with it, so that the
    viscous friction stays the same against the link's weight; lengths, the cart and its friction
    are unchanged and the force limit follows the new total mass.
    `cart_mass` multiplies the grade's cart mass and the cart's viscous and Coulomb friction with
    it (friction of a cart on linear bearings grows with the load); the force limit follows the
    new total mass, so the peak acceleration of the grade is kept.
    `cart_drive`, when given, takes the cart's friction and the force limit at a cart `cart_drive` times
    the grade's instead of at `cart_mass`: the cart's mass changes alone, with the same motor and the
    same bearings (stage 6, run 13).  The pushes on the cart are a share of the force limit, so they
    stay as well.  None (the default) is `cart_mass`.
    """
    if n not in (1, 2, 3, 4):
        raise ValueError(f"n must be 1, 2, 3 or 4, got {n!r}")
    if not joint_friction >= 0:
        raise ValueError(f"joint_friction must be >= 0, got {joint_friction!r}")
    if not last_tip_mass >= 0:
        raise ValueError(f"last_tip_mass must be >= 0, got {last_tip_mass!r}")
    if not link_mass > 0:
        raise ValueError(f"link_mass must be > 0, got {link_mass!r}")
    if not cart_mass > 0:
        raise ValueError(f"cart_mass must be > 0, got {cart_mass!r}")
    drive = cart_mass if cart_drive is None else cart_drive
    if not drive > 0:
        raise ValueError(f"cart_drive must be > 0, got {cart_drive!r}")
    g = _grade(grade)
    m_cart = g["m_cart"] * cart_mass
    substeps = _phys_steps(1 / g["rate"], "control period")
    delay_steps = _phys_steps(g["delay"], "delay")

    ls, ms, cs, Js = [], [], [], []
    for i in range(n):
        length = LINK_LENGTHS[i] * length_scale
        tip = TIP_MASS * link_mass if i < n - 1 else last_tip_mass
        m, c, J = link_from_rod(length, tip, link_mass)
        ls.append(length)
        ms.append(m)
        cs.append(c)
        Js.append(J)

    p = PhysParams(
        m_cart=_f(m_cart),
        m=_f(ms),
        l=_f(ls),
        c=_f(cs),
        J=_f(Js),
        b_joint=jnp.full((n,), 1e-4 * link_mass, dtype=jnp.float64),
        mu_joint=jnp.full((n,), MU_JOINT * joint_friction, dtype=jnp.float64),
        b_cart=_f(1.0 * drive),
        mu_cart=_f(0.5 * drive),
    )
    hw = HardwareParams(
        f_max=_f(g["accel"] * (g["m_cart"] * drive + sum(ms))),
        v_max=_f(g["v_max"]),
        tau_motor=_f(g["motor_lag"]),
        track_half=_f(g["track"] / 2),
        cart_res=_f(g["cart_res"]),
        enc_res=_f(2 * math.pi / 2 ** g["bits"]),
        enc_offset=jnp.zeros((n,), dtype=jnp.float64),
        delay_steps=jnp.asarray(delay_steps, dtype=jnp.int32),
        jitter_steps=jnp.asarray(round(g["jitter"] / PHYS_DT), dtype=jnp.int32),
        push_rate=_f(0.5),
        push_scale=_f(0.05),
    )
    cfg = SimConfig(n=n, substeps=substeps, control_dt=substeps * PHYS_DT)

    from npend import checks  # lazy: checks imports dynamics, which imports this module
    checks.validate(cfg, p, hw, g["uncertainty"])
    return cfg, p, hw


def sample(key: Array, p: PhysParams, hw: HardwareParams, frac: float) -> tuple[PhysParams, HardwareParams]:
    """Per-trial randomization; pure, works under jit and vmap."""
    k = jax.random.split(key, 10)

    def scale(kk, x):
        return x * jax.random.uniform(kk, jnp.shape(x), jnp.float64, 1 - frac, 1 + frac)

    def fric(kk, x):
        return x * jax.random.uniform(kk, jnp.shape(x), jnp.float64, 0.5, 2.0)

    l = scale(k[2], p.l)
    ps = PhysParams(
        m_cart=scale(k[0], p.m_cart),
        m=scale(k[1], p.m),
        l=l,
        c=jnp.minimum(scale(k[3], p.c), l),
        J=scale(k[4], p.J),
        b_joint=fric(k[5], p.b_joint),
        mu_joint=fric(k[6], p.mu_joint),
        b_cart=fric(k[7], p.b_cart),
        mu_cart=fric(k[9], p.mu_cart),
    )
    off = jax.random.uniform(k[8], jnp.shape(hw.enc_offset), jnp.float64,
                             -ENC_OFFSET_MAX, ENC_OFFSET_MAX)
    return ps, hw._replace(enc_offset=off)
