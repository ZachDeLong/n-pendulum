"""Simulate and render the demonstration clips: one rig doing a chain of transitions, on either plant.

usage (from the repository root):
  ./dev python scripts/demo_clips.py simulate --plant npend  --out out/demo/npend.npz
  ./dev python scripts/demo_clips.py simulate --plant mujoco --out out/demo/mujoco.npz
  ./dev python scripts/demo_clips.py render out/demo/npend.npz --out out/demo/hero.mp4
  ./dev python scripts/demo_clips.py render out/demo/npend.npz out/demo/mujoco.npz --out out/demo/side_by_side.mp4
  ./dev python scripts/demo_clips.py render out/demo/npend.npz --out docs/media/demo.gif --width 720 --fps 25

`simulate` takes one rig of the stage 6 base point (three links on `mid`, `params.BASE_RIG`, seed 21: the
parameter draw of rig --rig) and does what a scored chain does (`scripts/score_calibrated_chains.py`): the
rig hangs at rest and shakes its cart for 2 s, its constants are fitted to that record, each transition of
--chain is planned again for the fit, and the tracker (integral hold, encoder offsets read at rest removed)
follows each from the plant state the last one ended in.  Three things differ from a scored chain, all so
that the clip is short: the hold after each transition lasts --hold seconds instead of 12, the plant is
reset to rest after the calibration instead of waiting for the links to settle, and one push of --push
(coordinate, size, seconds; coordinate 0 is the cart, in N, and 1 to n a link, in N m) is added --push-at
seconds into the hold after the first transition, on top of the plant's own random pushes.  With
--plant mujoco the rig is the validation plant (`npend.validation.plant`, level --level) from the
calibration on.  The state at every control tick, the encoder readings of the calibration and what
happened when are saved to --out; the file says whether every transition ended inside the 5 degree band.

`render` draws one such file, or two side by side, as an MP4 or a GIF (by the extension of --out).
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")   # before anything imports JAX

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

SEED, RIGS, GRADE, IDENTIFY, N = 21, 60, "mid", 2.0, 3
CHAIN = ("000", "111", "010", "101", "110", "000")


def _config(text: str) -> tuple:
    return tuple(int(c) for c in text)


# ---- simulate ------------------------------------------------------------------------------------------------

class _Npend:
    """`npend.realism.plant_step` behind the interface of the validation plant."""

    def __init__(self, cfg, p_i, hw_i, key):
        import jax

        from npend.realism import plant_step
        self.cfg, self.p, self.hw, self.key = cfg, p_i, hw_i, key
        self.track_half = float(hw_i.track_half)
        self._step = jax.jit(lambda s, cmd: plant_step(cfg, p_i, hw_i, s, cmd))

    def reset(self, config):
        from npend.env import reset
        from npend.realism import observe
        self.s = reset(self.cfg, self.key, config)
        return np.asarray(observe(self.hw, self.s.x))

    def step(self, cmd: float):
        self.s, y = self._step(self.s, cmd)
        return np.asarray(y)

    @property
    def failed(self) -> bool:
        return bool(self.s.failed)

    def truth(self):
        x = np.asarray(self.s.x)
        return x[:self.cfg.n + 1], x[self.cfg.n + 1:]

    def push(self, idx: int, size: float, steps: int):
        import jax.numpy as jnp
        self.s = self.s._replace(push=jnp.zeros(self.cfg.n + 1).at[idx].set(size), push_left=jnp.asarray(steps, jnp.int32))


class _Mujoco:
    def __init__(self, plant):
        self.plant, self.track_half = plant, plant.track_half

    def reset(self, config):
        return self.plant.reset(config)

    def step(self, cmd: float):
        return self.plant.step(cmd)

    @property
    def failed(self) -> bool:
        return bool(self.plant.failed)

    def truth(self):
        return self.plant.truth()

    def push(self, idx: int, size: float, steps: int):
        self.plant.push_idx, self.plant.push_mag, self.plant.push_left = idx, size, steps


def simulate(args):
    import dataclasses

    import jax
    import jax.numpy as jnp

    from npend.control import identify as ident
    from npend.control.evaluate import BAND, _conditions, trial_params
    from npend.control.tracker import design, init_state, make_policy
    from npend.params import BASE_RIG, PHYS_DT, uncertainty, variant_root
    from npend.planner.library import load
    from npend.planner.model import from_nominal
    from npend.planner.rig import replan

    jax.config.update("jax_enable_x64", True)
    chain = [_config(c) for c in args.chain]
    jf, lm, cm = BASE_RIG["joint_friction"], BASE_RIG["link_mass"], BASE_RIG["cart_mass"]
    cfg, p, hw = _conditions(N, GRADE, jf, "full", 0.0, lm, cm)
    frac = uncertainty(GRADE)
    model = from_nominal(N, GRADE, joint_friction=jf, link_mass=lm, cart_mass=cm)
    lib = load(N, GRADE, variant_root(jf, 0.0, lm, cm), model=model)
    keys = jax.random.split(jax.random.key(SEED), RIGS)
    p_i, hw_i = trial_params("full", keys[args.rig], p, hw, frac)
    dt = float(cfg.control_dt)

    # the calibration run, on the plant the clip is of
    if args.plant == "npend":
        rec = ident.calibration_run(cfg, p, p_i, hw_i, jax.random.fold_in(keys[args.rig], 1), IDENTIFY)
        plant = _Npend(cfg, p_i, hw_i, keys[args.rig])
    else:
        from npend.validation.plant import LEVELS, Plant
        from npend.validation.run import calibration_run
        eff = dataclasses.replace(LEVELS[args.level], **dict((k, float(v)) for k, _, v in (s.partition("=") for s in args.set)))

        def mj(stream):
            return Plant(cfg, p, p_i, hw_i, eff, np.random.default_rng([SEED, args.rig, 0]),
                         np.random.default_rng([SEED, args.rig, 1, stream]))
        rec = calibration_run(mj(0), cfg, p, hw_i, IDENTIFY)
        plant = _Mujoco(mj(1))
    if rec.failed:
        raise SystemExit("the calibration left the track")
    fit = ident.make_identify(cfg, p, hw, frac, IDENTIFY)(rec)
    p_d = fit.p
    print(f"rig {args.rig} on {args.plant}: fitted, cost {fit.cost0:.3g} -> {fit.cost:.3g}", flush=True)

    off = np.concatenate([[0.0], np.asarray(fit.offsets)])
    y = plant.reset(chain[0])
    xs, events, ok_all = [np.concatenate(plant.truth())], [], True
    hold_ticks = round(args.hold / dt)
    for leg, (a, b) in enumerate(zip(chain, chain[1:])):
        ref, note = replan(model, lib, p_d, [a, b])
        if ref is None:
            raise SystemExit(f"{a}->{b} was not replanned: {note}")
        d = design(N, GRADE, ref, hw=hw, p=p_d, integral=True, offsets=fit.offsets)
        policy = jax.jit(make_policy(N, GRADE, d, hw=hw, p=p_d))
        ps = init_state(d)
        K = d.n_ticks
        target = np.asarray(ref.x[-1, 1:N + 1])
        # whole turns between where the links are read and where the reference starts, taken off the readings
        theta = np.cumsum((y - off)[1:])
        turns = 2 * np.pi * np.round((theta - np.asarray(ref.x[0, 1:N + 1])) / (2 * np.pi))
        y_turns = np.concatenate([[0.0], turns[:1], np.diff(turns)])
        last = leg == len(chain) - 2
        ticks = K + (round(args.last_hold / dt) if last else hold_ticks)
        push_tick = K + round(args.push_at / dt) if leg == 0 and args.push is not None else None
        if push_tick is not None:
            ticks += round(args.push_extra / dt)
        t0 = len(xs) - 1
        for t in range(ticks):
            if t == push_tick:
                plant.push(int(args.push[0]), args.push[1], round(args.push[2] / PHYS_DT))
                events.append(dict(kind="push", tick=len(xs) - 1, coordinate=int(args.push[0]), size=args.push[1],
                                   seconds=args.push[2]))
            ps, cmd = policy(ps, jnp.asarray(y - y_turns), t)
            y = plant.step(float(cmd))
            xs.append(np.concatenate(plant.truth()))
            if plant.failed:
                break
        q = xs[-1][:N + 1]
        err = float(np.degrees(np.abs((q[1:] - turns) - target).max()))
        ok = not plant.failed and err <= np.degrees(BAND)
        ok_all &= ok
        events.append(dict(kind="transition", start="".join(map(str, a)), target="".join(map(str, b)), tick=t0,
                           reference_ticks=K, end_tick=len(xs) - 1, end_error_deg=err, ok=bool(ok), replan=note))
        print(f"  {events[-1]['start']} -> {events[-1]['target']}: {'ok' if ok else 'FAILED'}, links {err:.2f} deg from the "
              f"target at the end of the hold, cart at {q[0]:+.3f} m", flush=True)
        if plant.failed:
            break
    x = np.asarray(xs)
    info = dict(plant=args.plant, level=args.level if args.plant == "mujoco" else None, effects=list(args.set),
                rig=args.rig, seed=SEED, grade=GRADE, chain=list(args.chain), hold_s=args.hold, ok=bool(ok_all),
                control_dt=dt, track_half=float(hw_i.track_half), lengths=[float(v) for v in p_i.l], events=events,
                identify_s=IDENTIFY)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, x=x, calibration_y=np.asarray(rec.y), info=json.dumps(info))
    print(f"wrote {args.out}: {(len(x) - 1) * dt:.1f} s, {'every transition ended inside the band' if ok_all else 'A TRANSITION FAILED'}")


# ---- render --------------------------------------------------------------------------------------------------

BG, PANEL, INK, DIM, FAINT = "#0d1220", "#141b2d", "#e8ecf5", "#8b95ad", "#2a3348"
LINKS = ("#4cc9f0", "#ff5d8f", "#ffd166")       # link 1 (on the cart), 2, 3
ACCENT = "#ffd166"
CUT_S = 0.6                                     # s of the cut between the calibration and the first transition
TRAIL_S = 0.45                                  # s of the tip's path that stays drawn
NAMES = {"plant": {"npend": "This repository's simulator (JAX)", "mujoco": "Independent simulator (MuJoCo)"}}


def _load(path: str) -> dict:
    with np.load(path) as z:
        info = json.loads(str(z["info"]))
        x, cal = z["x"], z["calibration_y"]
    n = len(info["lengths"])
    cal_q = np.concatenate([cal[:, :1], np.cumsum(cal[:, 1:], axis=1)], axis=1)   # readings: joint angles are relative
    return dict(info=info, q=x[:, :n + 1], cal_q=cal_q, l=np.asarray(info["lengths"]))


def _steps(info: dict) -> list:
    """The clip's steps as (title, detail, start config or None, target config or None, start s, end s), on the clip's
    clock: the calibration, the cut, then the chain."""
    dt, t0 = info["control_dt"], info["identify_s"] + CUT_S
    steps = [("Calibrate", f"shakes its cart for {info['identify_s']:g} s, then fits\nits own masses, lengths and friction",
              None, None, 0.0, t0)]
    pushes = [e for e in info["events"] if e["kind"] == "push"]
    legs = [e for e in info["events"] if e["kind"] == "transition"]
    for k, e in enumerate(legs):
        a, b = e["start"], e["target"]
        name = "Swing up" if set(a) == {"0"} and set(b) == {"1"} else "Swing down" if set(b) == {"0"} else "Switch pose"
        start, end = t0 + e["tick"] * dt, t0 + e["end_tick"] * dt
        for pu in pushes:
            if e["tick"] < pu["tick"] <= e["end_tick"]:
                at = t0 + pu["tick"] * dt - 0.4
                steps.append((name, "replanned for the fitted rig, then tracked", a, b, start, at))
                what = (f"{abs(pu['size']):g} N on the cart" if pu["coordinate"] == 0
                        else f"{abs(pu['size']):g} N m on link {pu['coordinate']}")
                steps.append(("Push", f"{what} for {pu['seconds']:g} s;\nthe hold recovers", b, b, at, end))
                break
        else:
            steps.append((name, "replanned for the fitted rig, then tracked", a, b, start, end))
    return steps


def _glyph(ax, x, y, config, size, scale):
    """A configuration as one triangle per link, from the cart outward: pointing up or down, in the link's colour."""
    for i, c in enumerate(config):
        ax.plot([x + (i - (len(config) - 1) / 2) * size * 1.25], [y], "^" if c == "1" else "v", color=LINKS[i % 3], ms=size * scale * 0.72,
                mec="none")


class _Rig:
    """One rig drawn in an axes in metres."""

    def __init__(self, ax, l, track_half, px_per_m):
        from matplotlib.collections import LineCollection
        from matplotlib.patches import FancyBboxPatch
        self.ax, self.l, self.k = ax, l, px_per_m / 330.0
        k = self.k
        ax.plot([-track_half, track_half], [0, 0], color=FAINT, lw=5 * k, solid_capstyle="round", zorder=1)
        for s in (-track_half, track_half):
            ax.plot([s, s], [-0.045, 0.045], color="#465070", lw=5 * k, solid_capstyle="round", zorder=1)
        self.trail = LineCollection([], linewidths=2.2 * k, zorder=2, capstyle="round")
        ax.add_collection(self.trail)
        self.cart = FancyBboxPatch((0, 0), 0.17, 0.085, boxstyle="round,pad=0,rounding_size=0.018", fc="#c9d1e3", ec="none",
                                   zorder=3)
        ax.add_patch(self.cart)
        # the links get narrower outward, so links folded back on each other all stay visible
        self.links = [ax.plot([], [], color=c, lw=(11.5, 7.5, 4.0)[i % 3] * k, solid_capstyle="round", zorder=4 + i)[0]
                      for i, c in zip(range(len(l)), LINKS)]
        (self.joints,) = ax.plot([], [], "o", color=BG, mec=INK, mew=1.3 * k, ms=4.2 * k, zorder=9)
        self.arrow = ax.annotate("", xy=(0, 0), xytext=(0, 0), zorder=10,
                                 arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=3 * k, mutation_scale=22 * k))
        self.arrow.set_visible(False)

    def points(self, q):
        xs = np.concatenate([[q[0]], q[0] + np.cumsum(self.l * np.sin(q[1:]))])
        ys = np.concatenate([[0.0], np.cumsum(self.l * np.cos(q[1:]))])
        return xs, ys

    def draw(self, q, trail_q, alpha=1.0, push=None):
        from matplotlib.colors import to_rgba
        xs, ys = self.points(q)
        self.cart.set_x(xs[0] - 0.085)
        self.cart.set_y(-0.0425)
        self.cart.set_alpha(alpha)
        for i, ln in enumerate(self.links):
            ln.set_data(xs[i:i + 2], ys[i:i + 2])
            ln.set_alpha(alpha)
        self.joints.set_data(xs[:-1], ys[:-1])
        self.joints.set_alpha(alpha)
        if len(trail_q) > 1:
            tip = np.array([[p[-1] for p in self.points(r)] for r in trail_q])
            segs = np.stack([tip[:-1], tip[1:]], axis=1)
            fade = np.linspace(0.0, 0.8, len(segs)) ** 1.5 * alpha
            self.trail.set_segments(segs)
            self.trail.set_colors([to_rgba(LINKS[(len(self.l) - 1) % 3], a) for a in fade])
        else:
            self.trail.set_segments([])
        self.arrow.set_visible(push is not None)
        if push is not None:
            sign, strength = push
            x_tip = xs[0] - sign * 0.10
            self.arrow.set_position((x_tip - sign * 0.24, 0.0))
            self.arrow.xy = (x_tip, 0.0)
            self.arrow.set_alpha(strength)
            self.arrow.arrow_patch.set_alpha(strength)


def render(args):
    import subprocess

    import imageio_ffmpeg
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import FancyBboxPatch

    have = {f.name for f in font_manager.fontManager.ttflist}
    family = [f for f in ("Inter", "DejaVu Sans") if f in have] or ["sans-serif"]
    runs = [_load(f) for f in args.files]
    if len(runs) > 2:
        raise SystemExit("render takes one file or two")
    info = runs[0]["info"]
    steps = _steps(info)
    if len(runs) == 2 and [s[2:] for s in _steps(runs[1]["info"])] != [s[2:] for s in steps]:
        raise SystemExit("the two files are not of the same chain and timing")
    dt, cal_s, half = info["control_dt"], info["identify_s"], info["track_half"]
    total = steps[-1][5]
    pushes = [e for e in info["events"] if e["kind"] == "push"]
    W = args.width - args.width % 2
    H = round(W * 9 / 16) - round(W * 9 / 16) % 2
    u = W / 1280.0                                  # every size below is in pixels of a 1280 x 720 frame
    dpi = 100
    two = len(runs) == 2

    with matplotlib.rc_context({"font.family": family, "text.color": INK, "savefig.facecolor": BG}):
        fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor=BG)
        ui = fig.add_axes([0, 0, 1, 1], zorder=5)   # the frame in pixels of 1280 x 720, y up
        ui.set_xlim(0, 1280)
        ui.set_ylim(0, 720)
        ui.axis("off")
        ui.patch.set_alpha(0)

        def text(x, y, s, size, color=INK, weight="regular", ha="left", va="baseline", **kw):
            return ui.text(x, y, s, fontsize=size * u * 72 / dpi, color=color, fontweight=weight, ha=ha, va=va,
                           linespacing=1.35, **kw)

        def rig_axes(x0, y0, w, h):
            ax = fig.add_axes([x0 / 1280, y0 / 720, w / 1280, h / 720], facecolor=BG)
            span = 1.78                              # m shown top to bottom
            ax.set_ylim(-span / 2, span / 2)
            ax.set_xlim(-span / 2 * w / h, span / 2 * w / h)
            ax.set_aspect("equal")
            ax.axis("off")
            return _Rig(ax, runs[0]["l"], half, h / span * u)

        row, chips = [], []
        if not two:
            rigs = [rig_axes(0, 0, 820, 720)]
            ui.add_patch(FancyBboxPatch((820, 0), 460, 720, boxstyle="square,pad=0", fc=PANEL, ec="none"))
            text(852, 664, "Triple pendulum on a cart", 27, weight="bold")
            text(852, 636, "It moves between its up and down poses using only", 14.5, DIM)
            text(852, 615, "the cart. Each motion is planned again for the rig as", 14.5, DIM)
            text(852, 594, "fitted, then tracked from encoder readings.", 14.5, DIM)
            ui.plot([858], [553], "^", color=DIM, ms=9 * u, mec="none")
            text(870, 548, "link up", 12.5, DIM)
            ui.plot([938], [552], "v", color=DIM, ms=9 * u, mec="none")
            text(950, 548, "link down, listed from the cart outward", 12.5, DIM)
            top, pitch = 496, 68
            for k, (title, detail, a, b, *_span) in enumerate(steps):
                y = top - k * pitch
                chip = FancyBboxPatch((838, y - 30), 424, 64, boxstyle="round,pad=0,rounding_size=10", fc="#1f2942", ec="none",
                                      visible=False)
                ui.add_patch(chip)
                parts = [text(858, y + 6, f"{k + 1}", 15, DIM, "bold"), text(884, y + 6, title, 18, weight="bold"),
                         text(884, y - 17, detail.split(";")[0] + ", and the hold recovers" if a else
                              f"shakes for {cal_s:g} s, then fits its own constants", 12.5, DIM)]
                before = len(ui.lines)
                if a and a != b:
                    _glyph(ui, 1090, y + 3, a, 17, u)
                    parts.append(text(1156, y - 5, "\u2192", 20, DIM, ha="center"))
                    _glyph(ui, 1222, y + 3, b, 17, u)
                    parts += ui.lines[before:]
                    parts[2].set_text("")
                    parts[1].set_y(y - 4)
                    parts[0].set_y(y - 4)
                row.append(parts)
                chips.append(chip)
            text(852, 30, "Real time. One simulated rig: links of 0.8, 0.75 and 0.2 kg,", 12.5, DIM)
            text(852, 12, "5 kg cart, encoders only. github.com/ZachDeLong/n-pendulum", 12.5, DIM)
            pill_x, pill_y, clock_x = 28, 668, 792
        else:
            rigs = [rig_axes(0, 100, 640, 500), rig_axes(640, 100, 640, 500)]
            ui.plot([640, 640], [112, 640], color=FAINT, lw=1.5 * u)
            text(28, 680, "Same controller, two simulators", 25, weight="bold")
            for k, r in enumerate(runs):
                text(320 + 640 * k, 626, NAMES["plant"][r["info"]["plant"]], 17, weight="bold", ha="center")
                text(320 + 640 * k, 606, ("the equations the planner and the fit are built on" if r["info"]["plant"] == "npend"
                                          else "shares no dynamics code with the controller; "
                                          + ("no effects added" if r["info"]["level"] == "parity" and not r["info"]["effects"]
                                             else "effects: " + " ".join([r["info"]["level"]] + r["info"]["effects"]))),
                     13, DIM, ha="center")
            ui.add_patch(FancyBboxPatch((0, 0), 1280, 96, boxstyle="square,pad=0", fc=PANEL, ec="none"))
            cw = 1232 / len(steps)
            for k, (title, detail, a, b, *_span) in enumerate(steps):
                x = 24 + k * cw
                chip = FancyBboxPatch((x + 4, 12), cw - 8, 72, boxstyle="round,pad=0,rounding_size=10", fc="#1f2942", ec="none",
                                      visible=False)
                ui.add_patch(chip)
                parts = [text(x + cw / 2, 58, title, 15.5, weight="bold", ha="center")]
                before = len(ui.lines)
                if a and a != b:
                    _glyph(ui, x + cw / 2 - 46, 33, a, 12.5, u)
                    parts.append(text(x + cw / 2, 27, "\u2192", 15, DIM, ha="center"))
                    _glyph(ui, x + cw / 2 + 46, 33, b, 12.5, u)
                else:
                    parts.append(text(x + cw / 2, 28, detail.split(";")[0].split(",")[0] if a else f"{cal_s:g} s shake, then a fit",
                                      12, DIM, ha="center"))
                parts += ui.lines[before:]
                row.append(parts)
                chips.append(chip)
            pill_x, pill_y, clock_x = 964, 670, 1252
            text(28, 658, "Each side calibrates and plans on its own simulator, so the motions differ slightly. Real time, encoders only.", 13.5, DIM)

        ui.add_patch(FancyBboxPatch((pill_x, pill_y), 252 if not two else 0.1, 30, boxstyle="round,pad=0,rounding_size=15",
                                    fc="none", ec=ACCENT, lw=1.4 * u, visible=not two))
        if not two:
            text(pill_x + 126, pill_y + 9.5, "SIMULATION, NOT HARDWARE", 12.5, ACCENT, "bold", ha="center")
        else:
            ui.add_patch(FancyBboxPatch((clock_x - 252, 668), 252, 30, boxstyle="round,pad=0,rounding_size=15", fc="none", ec=ACCENT,
                                        lw=1.4 * u))
            text(clock_x - 126, 677.5, "SIMULATION, NOT HARDWARE", 12.5, ACCENT, "bold", ha="center")
        clock = text(clock_x if not two else 28, 28 if not two else 112, "", 15, DIM, ha="right" if not two else "left",
                     family=[f for f in ("JetBrains Mono", "DejaVu Sans Mono") if f in have] or ["monospace"])
        note = [text((410 if not two else 320 + 640 * k), (604 if not two else 566), "", 14.5, DIM, ha="center") for k in range(len(runs))]

        n_frames = int(total * args.fps) + 1
        trail_n = max(int(TRAIL_S * args.fps), 2)

        def state(run, t):
            """(q, alpha, in the chain) of a run at clip time t."""
            if t < cal_s:
                return run["cal_q"][min(round(t / dt), len(run["cal_q"]) - 1)], 1.0, False
            if t < cal_s + CUT_S:
                s = (t - cal_s) / CUT_S
                return (run["cal_q"][-1], 1 - 2 * s, False) if s < 0.5 else (run["q"][0], 2 * s - 1, True)
            return run["q"][min(round((t - cal_s - CUT_S) / dt), len(run["q"]) - 1)], 1.0, True

        def frame(f):
            t = f / args.fps
            now = max(k for k, s in enumerate(steps) if s[4] <= t + 1e-9)
            for k, (parts, chip) in enumerate(zip(row, chips)):
                chip.set_visible(k == now)
                for a in parts:
                    a.set_alpha(1.0 if k == now else 0.42 if k < now else 0.7)
            push = None
            for pu in pushes:
                since = t - (cal_s + CUT_S + pu["tick"] * dt)
                if -0.05 <= since < 0.9:
                    push = (np.sign(pu["size"]), 1.0 if since < 0.45 else max(0.0, 1 - (since - 0.45) / 0.45))
            for run, rig, nt in zip(runs, rigs, note):
                q, alpha, chain = state(run, t)
                trail = [state(run, (f - j) / args.fps) for j in range(trail_n, -1, -1) if f - j >= 0]
                rig.draw(q, [s[0] for s in trail if s[2] == chain], max(alpha, 0.0), push)
                nt.set_text("" if t < cal_s - 0.1 or t > cal_s + CUT_S + 1.4 else "a real rig waits here for the links to settle; the clip cuts")
                nt.set_alpha(float(np.clip(min((t - cal_s + 0.1) / 0.2, (cal_s + CUT_S + 1.4 - t) / 0.4), 0, 1)))
            clock.set_text(f"{t:5.1f} s")
            fig.canvas.draw()
            return np.asarray(fig.canvas.buffer_rgba())[..., :3]

        if args.still is not None:
            from PIL import Image
            Image.fromarray(frame(round(args.still * args.fps))).save(args.out)
            plt.close(fig)
            return
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        gif = args.out.lower().endswith(".gif")
        mp4 = args.out + ".tmp.mp4" if gif else args.out
        writer = imageio_ffmpeg.write_frames(mp4, (W, H), fps=args.fps, codec="libx264", pix_fmt_out="yuv420p",
                                             output_params=["-crf", "12" if gif else "18", "-preset", "medium",
                                                            "-movflags", "+faststart"], macro_block_size=2)
        writer.send(None)
        for f in range(n_frames):
            writer.send(np.ascontiguousarray(frame(f)))
        writer.close()
        plt.close(fig)
    if gif:
        pal = "split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", mp4, "-vf", pal, args.out], check=True)
        os.remove(mp4)
    print(f"wrote {args.out}: {n_frames / args.fps:.1f} s, {W} x {H}, {os.path.getsize(args.out) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--plant", required=True, choices=["npend", "mujoco"])
    s.add_argument("--level", default="parity", help="with --plant mujoco: the effects (npend.validation.plant.LEVELS)")
    s.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="with --plant mujoco: fields of the level's effects")
    s.add_argument("--rig", type=int, default=0, help=f"which of the {RIGS} rigs of seed {SEED}")
    s.add_argument("--chain", nargs="+", default=list(CHAIN))
    s.add_argument("--hold", type=float, default=1.5, help="s held after each transition")
    s.add_argument("--last-hold", type=float, default=1.5, help="s held after the last transition")
    s.add_argument("--push", type=float, nargs=3, default=None, metavar=("COORDINATE", "SIZE", "SECONDS"))
    s.add_argument("--push-at", type=float, default=1.5, help="s into the first hold")
    s.add_argument("--push-extra", type=float, default=2.5, help="s added to the first hold when there is a push")
    s.add_argument("--out", required=True)
    r = sub.add_parser("render")
    r.add_argument("files", nargs="+")
    r.add_argument("--out", required=True)
    r.add_argument("--width", type=int, default=1280)
    r.add_argument("--fps", type=int, default=60)
    r.add_argument("--still", type=float, default=None, help="write the frame at this many seconds as an image instead")
    args = ap.parse_args()
    if args.cmd == "simulate":
        simulate(args)
    else:
        render(args)


if __name__ == "__main__":
    main()
