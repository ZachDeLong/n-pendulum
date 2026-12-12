"""A second plant, built on MuJoCo, for checking the controller against physics it was not fitted to.

Everything else in this repository (the planner, the tracker's model, the identification) uses the
equations of `npend.dynamics`, and so does the plant they were scored on (`npend.realism`).  This plant
shares no dynamics code with them.  The rigid-body motion is MuJoCo's (joint-relative coordinates, its
own integrator), and the drive, the encoders and the disturbances are written again here in NumPy.  With
`Effects()` it is the same rig as `realism.plant_step` describes (a parity check of the two); the fields
of `Effects` add things the identification model has no term for:

  stiction        dry friction that sticks (a constraint, not the tanh curve of `dynamics.friction`) and
                  is larger at rest than in motion (a Stribeck curve), on every joint and on the cart
  belt_hz         the motor is a second mass, joined to the cart by a spring and damper (belt stretch);
                  the force acts on the motor, and the cart's encoder is on the motor shaft
  backlash_m      play in that coupling: no force is passed while the motor is inside the gap
  flex_hz         each link is two rigid halves joined by a stiff hinge at its middle (first bending mode)
  gain_err, ripple, cogging, dac_bits, deadband
                  the motor's force constant is off by a fixed factor per rig, varies with position, a
                  position-dependent force acts with no command, the command is quantized and small
                  commands give nothing
  enc_h1_deg, enc_h2_deg
                  each joint encoder's error varies with its angle (once and twice per turn)

The controller's side of the interface is the one of `npend.env`: one command per control tick in, the
quantized readings [cart, joint 1, joint 2 relative to 1, ...] out.  Nothing else leaves the plant except
through `truth` (for scoring) and `failed`.

The sizes in LEVELS are Claude's estimates for a belt-driven rig of this size, not measurements.
"""

import math
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from npend.dynamics import COULOMB_EPS_CART, COULOMB_EPS_JOINT
from npend.params import D_MAX, G, PHYS_DT, PUSH_STEPS


@dataclass(frozen=True)
class Effects:
    stiction: float = 0.0          # breakaway friction is (1 + stiction) times the Coulomb friction; needs hard_friction
    hard_friction: bool = False    # dry friction as a constraint that sticks (MuJoCo's frictionloss), not the tanh curve
    stribeck_joint: float = 0.05   # rad/s: speed over which the extra friction at rest dies away
    stribeck_cart: float = 0.01    # m/s
    belt_hz: float = 0.0           # resonance of motor against cart and links through the belt; 0: rigid drive
    belt_zeta: float = 0.05        # damping ratio of that resonance
    motor_share: float = 0.3       # share of the cart's mass that is on the motor's side of the belt
    backlash_m: float = 0.0        # total play between motor and cart, m of travel
    stiff_hz: float = 80.0         # the coupling's resonance when there is backlash but belt_hz is 0
    flex_hz: float = 0.0           # first bending frequency of each link, loaded by what it carries; 0: rigid
    flex_zeta: float = 0.02
    gain_err: float = 0.0          # per-rig error of the motor's force constant, uniform in +-gain_err
    ripple: float = 0.0            # force ripple as a share of the force, one period per ripple_pitch_m of travel
    cogging: float = 0.0           # position-dependent force with no command, as a share of f_max
    ripple_pitch_m: float = 0.032
    dac_bits: int = 0              # resolution of the force command over +-f_max; 0: not quantized
    deadband: float = 0.0          # commands smaller than this share of f_max give no force
    enc_h1_deg: float = 0.0        # joint encoder error, once per turn, amplitude in degrees
    enc_h2_deg: float = 0.0        # twice per turn

    def split_drive(self) -> bool:
        return self.belt_hz > 0 or self.backlash_m > 0

    def hard(self) -> bool:
        return self.hard_friction or self.stiction > 0


_TYPICAL = dict(stiction=dict(stiction=0.5), belt=dict(belt_hz=35.0), backlash=dict(backlash_m=1e-4),
                flex=dict(flex_hz=60.0),
                actuator=dict(gain_err=0.05, ripple=0.03, cogging=0.005, dac_bits=12, deadband=0.005),
                encoder=dict(enc_h1_deg=0.10, enc_h2_deg=0.05))
_SEVERE = dict(stiction=1.5, belt_hz=15.0, backlash_m=5e-4, flex_hz=25.0, gain_err=0.15, ripple=0.08, cogging=0.015,
               dac_bits=10, deadband=0.015, enc_h1_deg=0.30, enc_h2_deg=0.15)
# "parity" is the rig of `npend.realism` on the other engine.  Each single level adds one group at its typical
# size; "all" adds every group at once; "severe" is every group at two to three times that.
LEVELS = {"parity": Effects(), **{k: Effects(**v) for k, v in _TYPICAL.items()},
          "all": Effects(**{k: v for d in _TYPICAL.values() for k, v in d.items()}),
          "severe": Effects(**_SEVERE)}


def _np(p) -> dict:
    return {k: np.asarray(v, dtype=np.float64) for k, v in p._asdict().items()}


def split_link(m: float, l: float, c: float, J: float, w: float, ca: float, cb: float, ja: float) -> tuple:
    """A link (mass m, length l, centre of mass at c, inertia J about it) as two rigid halves that have exactly its
    mass and centre of mass when straight, and its inertia unless that would need a negative one: (m_a, c_a, J_a, m_b,
    c_b, J_b), c_b measured from the middle.  `w`, `ca`, `cb` and `ja` describe the split of the drawing's link: the
    inner half's share of the mass, the two centres of mass as shares of the length (c_b from the near joint), and the
    inner half's share of the two halves' own inertia."""
    m_a, m_b = w * m, (1 - w) * m
    scale = c / (w * ca * l + (1 - w) * cb * l)                 # keeps the centre of mass
    pa, pb = scale * ca * l, scale * cb * l
    own = max(J - m_a * (pa - c) ** 2 - m_b * (pb - c) ** 2, 0.05 * J)
    return m_a, pa, ja * own, m_b, pb - l / 2, (1 - ja) * own


def _drawing_split(m: float, l: float, c: float, J: float) -> tuple:
    """(w, ca, cb, ja) of a link taken as a uniform rod with a point mass at its far end (`params.link_from_rod`),
    recovered from its (m, l, c): the split `split_link` scales."""
    tip = max(m * (2 * c / l - 1), 0.0)                         # from m c = rod l/2 + tip l
    rod = m - tip
    m_a = rod / 2
    m_b = rod / 2 + tip
    pb = (rod / 2 * 0.75 * l + tip * l) / m_b
    j_a = m_a * (l / 2) ** 2 / 12
    j_b = rod / 2 * (l / 2) ** 2 / 12 + rod / 2 * (0.75 * l - pb) ** 2 + tip * (l - pb) ** 2
    return m_a / m, 0.25, pb / l, j_a / (j_a + j_b)


def build_xml(p_nom, p, eff: Effects) -> str:
    """MJCF of the rig with physical parameters `p`; `p_nom` (the drawing) only fixes how a flexible link is split."""
    q, qn = _np(p), _np(p_nom)
    n = q["m"].shape[0]
    hard = eff.hard()
    m_cart = float(q["m_cart"])
    m_motor = eff.motor_share * m_cart if eff.split_drive() else 0.0

    def inertial(m, c, J):
        return f'<inertial pos="0 0 {c!r}" mass="{m!r}" diaginertia="{J!r} {J!r} {1e-3 * J!r}"/>'

    def hinge(name, damping, loss, extra=""):
        fl = f' frictionloss="{loss!r}"' if hard and loss > 0 else ""
        return f'<joint name="{name}" type="hinge" axis="0 1 0" damping="{damping!r}"{fl}{extra}/>'

    beyond = np.concatenate([np.cumsum(q["m"][::-1])[::-1][1:], [0.0]])
    open_, close = [], []
    for i in range(n):
        m, l, c, J = (float(q[k][i]) for k in ("m", "l", "c", "J"))
        pos = "0 0 0" if i == 0 else f"0 0 {float(q['l'][i - 1]) / (2 if eff.flex_hz > 0 else 1)!r}"
        base = hinge(f"j{i}", float(q["b_joint"][i]), float(q["mu_joint"][i]))
        if eff.flex_hz > 0:
            m_a, c_a, J_a, m_b, c_b, J_b = split_link(m, l, c, J, *_drawing_split(
                *(float(qn[k][i]) for k in ("m", "l", "c", "J"))))
            inertia = J_b + m_b * c_b ** 2 + float(beyond[i]) * (l / 2) ** 2
            w = 2 * math.pi * eff.flex_hz
            flex = hinge(f"f{i}", 2 * eff.flex_zeta * w * inertia, 0.0, f' stiffness="{w * w * inertia!r}"')
            open_.append(f'<body name="link{i}" pos="{pos}">{base}{inertial(m_a, c_a, J_a)}'
                         f'<body name="tip{i}" pos="0 0 {l / 2!r}">{flex}{inertial(m_b, c_b, J_b)}')
            close.append("</body></body>")
        else:
            open_.append(f'<body name="link{i}" pos="{pos}">{base}{inertial(m, c, J)}')
            close.append("</body>")
    cart_fl = f' frictionloss="{float(q["mu_cart"])!r}"' if hard else ""
    motor = tendon = ""
    if m_motor:
        # the belt: a spring and damper on (motor position - cart position), slack inside the play
        m_load = m_cart - m_motor + float(q["m"].sum())
        reduced = m_motor * m_load / (m_motor + m_load)
        w = 2 * math.pi * (eff.belt_hz if eff.belt_hz > 0 else eff.stiff_hz)
        gap = eff.backlash_m / 2
        motor = (f'<body name="motor"><joint name="x_motor" type="slide" axis="1 0 0"/>'
                 f'<inertial pos="0 0 0" mass="{m_motor!r}" diaginertia="1e-6 1e-6 1e-6"/></body>')
        tendon = (f'<tendon><fixed name="belt" stiffness="{w * w * reduced!r}" damping="{2 * eff.belt_zeta * w * reduced!r}" '
                  f'springlength="{-gap!r} {gap!r}"><joint joint="x_motor" coef="1"/><joint joint="x_cart" coef="-1"/>'
                  f'</fixed></tendon>')
    return f"""<mujoco>
  <compiler angle="radian"/>
  <option timestep="{PHYS_DT!r}" gravity="0 0 {-G!r}" integrator="RK4" solver="Newton" tolerance="1e-12" iterations="100">
    <flag contact="disable"/>
  </option>
  <default><joint solreffriction="{2 * PHYS_DT!r} 1" solimpfriction="0.999 0.9999 0.001 0.5 2"/></default>
  <worldbody>
    {motor}
    <body name="cart">
      <joint name="x_cart" type="slide" axis="1 0 0" damping="{float(q['b_cart'])!r}"{cart_fl}/>
      <inertial pos="0 0 0" mass="{m_cart - m_motor!r}" diaginertia="1e-6 1e-6 1e-6"/>
      {''.join(open_)}{''.join(reversed(close))}
    </body>
  </worldbody>
  {tendon}
</mujoco>"""


class Plant:
    """One rig.  `rig_rng` draws what is fixed for the rig (force-constant error, ripple and encoder-error phases),
    `rng` what happens during a run (pushes, timing jitter).  Call `reset`, then `step` once per control tick."""

    def __init__(self, cfg, p_nom, p, hw, eff: Effects, rig_rng: np.random.Generator, rng: np.random.Generator):
        self.cfg, self.eff, self.rng = cfg, eff, rng
        n = self.n = cfg.n
        q, h = _np(p), _np(hw)
        self.model = mujoco.MjModel.from_xml_string(build_xml(p_nom, p, eff))
        self.data = mujoco.MjData(self.model)
        mo = self.model

        def qadr(name):
            j = mo.joint(name)
            return int(j.qposadr[0]), int(j.dofadr[0])

        self.cart_q, self.cart_d = qadr("x_cart")
        self.split = eff.split_drive()
        self.motor_q, self.motor_d = qadr("x_motor") if self.split else (self.cart_q, self.cart_d)
        self.joint_q, self.joint_d = (list(v) for v in zip(*(qadr(f"j{i}") for i in range(n))))
        self.flex_q, self.flex_d = ((list(v) for v in zip(*(qadr(f"f{i}") for i in range(n)))) if eff.flex_hz > 0
                                    else ([], []))
        self.push_body = [int(mo.body(f"tip{i}" if eff.flex_hz > 0 else f"link{i}").id) for i in range(n)]

        self.f_max, self.v_max, self.track_half = float(h["f_max"]), float(h["v_max"]), float(h["track_half"])
        self.cart_res, self.enc_res = float(h["cart_res"]), float(h["enc_res"])
        self.enc_offset = h["enc_offset"].copy()
        self.delay, self.jitter = int(h["delay_steps"]), int(h["jitter_steps"])
        self.alpha = 1.0 - math.exp(-PHYS_DT / float(h["tau_motor"]))
        self.push_rate, self.push_scale = float(h["push_rate"]), float(h["push_scale"])
        self.push_ref = np.concatenate([[self.f_max], q["m"] * G * q["c"]])
        self.mu_joint, self.mu_cart = q["mu_joint"].copy(), float(q["mu_cart"])

        # fixed for the rig
        self.gain = 1.0 + rig_rng.uniform(-1.0, 1.0) * eff.gain_err
        self.ripple_phase, self.cog_phase = rig_rng.uniform(0, 2 * math.pi, 2)
        self.enc_phase = rig_rng.uniform(0, 2 * math.pi, (2, n))
        self.h1, self.h2 = math.radians(eff.enc_h1_deg), math.radians(eff.enc_h2_deg)
        self.reset((0,) * n)

    # ---- state -------------------------------------------------------------------------------------------------
    def reset(self, config, cart_x: float = 0.0) -> np.ndarray:
        """At rest at the equilibrium `config` (1: link up), the drive relaxed; returns the first readings."""
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[self.cart_q] = d.qpos[self.motor_q] = cart_x
        theta = np.pi * (1.0 - np.asarray(config, dtype=np.float64))
        prev = 0.0
        for i in range(self.n):
            d.qpos[self.joint_q[i]] = theta[i] - prev
            prev = theta[i]
        mujoco.mj_forward(self.model, d)
        self.f = 0.0
        self.buf = [0.0] * D_MAX
        self.push_idx, self.push_mag, self.push_left = 0, 0.0, 0
        self.failed = False
        return self.observe()

    def truth(self) -> tuple[np.ndarray, np.ndarray]:
        """(q, qd) in the convention of `npend.dynamics`: the cart's position and every link's angle from upright,
        and their rates.  A flexible link's angle is that of the line from its near joint to its far end."""
        d = self.data
        rel, rel_v = d.qpos[self.joint_q].copy(), d.qvel[self.joint_d].copy()
        if self.flex_q:
            fl, fl_v = d.qpos[self.flex_q], d.qvel[self.flex_d]
            inner = np.cumsum(rel) + np.concatenate([[0.0], np.cumsum(fl)[:-1]])
            inner_v = np.cumsum(rel_v) + np.concatenate([[0.0], np.cumsum(fl_v)[:-1]])
            th, thd = inner + fl / 2, inner_v + fl_v / 2
        else:
            th, thd = np.cumsum(rel), np.cumsum(rel_v)
        return (np.concatenate([[d.qpos[self.cart_q]], th]), np.concatenate([[d.qvel[self.cart_d]], thd]))

    def observe(self) -> np.ndarray:
        """Encoder readings [cart, joint 1, joint 2, ...]: the cart's from the motor shaft, the joints' relative."""
        d = self.data
        phi = d.qpos[self.joint_q]
        err = self.h1 * np.sin(phi + self.enc_phase[0]) + self.h2 * np.sin(2 * phi + self.enc_phase[1])
        ang = phi + self.enc_offset + err
        x = d.qpos[self.motor_q]
        if self.cart_res > 0:
            x = round(x / self.cart_res) * self.cart_res
        if self.enc_res > 0:
            ang = np.round(ang / self.enc_res) * self.enc_res
        return np.concatenate([[x], ang])

    # ---- one control tick --------------------------------------------------------------------------------------
    def step(self, cmd: float) -> np.ndarray:
        if self.failed:
            return self.observe()
        eff, d, mo, rng = self.eff, self.data, self.model, self.rng
        cmd = float(cmd)
        if not math.isfinite(cmd):
            self.failed = True
            return self.observe()
        cmd = min(max(cmd, -self.f_max), self.f_max)
        if eff.dac_bits:
            lsb = 2 * self.f_max / 2 ** eff.dac_bits
            cmd = round(cmd / lsb) * lsb
        if abs(cmd) < eff.deadband * self.f_max:
            cmd = 0.0
        delay = min(max(self.delay + (int(rng.integers(-self.jitter, self.jitter + 1)) if self.jitter else 0), 0),
                    D_MAX - 1)
        starts = rng.random(self.cfg.substeps) < self.push_rate * PHYS_DT if self.push_rate > 0 else None
        hard = eff.hard()
        k_pitch = 2 * math.pi / eff.ripple_pitch_m
        for s in range(self.cfg.substeps):
            self.buf.insert(0, cmd)
            self.buf.pop()
            v = float(d.qvel[self.motor_d])
            hi = self.f_max * min(max(1 - max(v, 0.0) / self.v_max, 0.0), 1.0)
            lo = -self.f_max * min(max(1 - max(-v, 0.0) / self.v_max, 0.0), 1.0)
            self.f += self.alpha * (min(max(self.buf[delay], lo), hi) - self.f)

            if starts is not None and self.push_left == 0 and starts[s]:
                self.push_idx = int(rng.integers(0, self.n + 1))
                self.push_mag = rng.uniform(-1.0, 1.0) * self.push_scale * self.push_ref[self.push_idx]
                self.push_left = PUSH_STEPS

            d.qfrc_applied[:] = 0.0
            d.xfrc_applied[:] = 0.0
            x_m = float(d.qpos[self.motor_q])
            force = (self.f * self.gain * (1 + eff.ripple * math.sin(k_pitch * x_m + self.ripple_phase))
                     + eff.cogging * self.f_max * math.sin(k_pitch * x_m + self.cog_phase))
            d.qfrc_applied[self.motor_d] += force
            if hard:
                if eff.stiction > 0:
                    vc = float(d.qvel[self.cart_d])
                    mo.dof_frictionloss[self.cart_d] = self.mu_cart * (
                        1 + eff.stiction * math.exp(-(vc / eff.stribeck_cart) ** 2))
                    for i, dof in enumerate(self.joint_d):
                        mo.dof_frictionloss[dof] = self.mu_joint[i] * (
                            1 + eff.stiction * math.exp(-(float(d.qvel[dof]) / eff.stribeck_joint) ** 2))
            else:
                d.qfrc_applied[self.cart_d] -= self.mu_cart * math.tanh(float(d.qvel[self.cart_d]) / COULOMB_EPS_CART)
                for i, dof in enumerate(self.joint_d):
                    d.qfrc_applied[dof] -= self.mu_joint[i] * math.tanh(float(d.qvel[dof]) / COULOMB_EPS_JOINT)
            if self.push_left > 0:
                if self.push_idx == 0:
                    d.qfrc_applied[self.cart_d] += self.push_mag
                else:
                    d.xfrc_applied[self.push_body[self.push_idx - 1], 4] = self.push_mag
                self.push_left -= 1

            mujoco.mj_step(mo, d)

        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()) or abs(d.qpos[self.cart_q]) > self.track_half:
            self.failed = True
        return self.observe()


def effects_dict(eff: Effects) -> dict:
    return asdict(eff)
