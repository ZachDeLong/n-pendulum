"""Simulate and render the demonstration clips: one rig doing a chain of transitions, on either plant.

usage (from the repository root):
  ./dev python scripts/demo_clips.py simulate --plant npend  --out out/demo/npend.npz
  ./dev python scripts/demo_clips.py simulate --plant mujoco --out out/demo/mujoco.npz
  ./dev python scripts/demo_clips.py render out/demo/npend.npz --out out/demo/hero.mp4
  ./dev python scripts/demo_clips.py render out/demo/npend.npz out/demo/mujoco.npz --out out/demo/side_by_side.mp4
  ./dev python scripts/demo_clips.py render out/demo/npend.npz --out docs/media/demo.gif --width 800 --fps 25
  ./dev python scripts/demo_clips.py simulate --plant npend --rig 1 --no-calibration --out out/demo/rig1_uncalibrated.npz
  ./dev python scripts/demo_clips.py simulate --plant npend --rig 1 --out out/demo/rig1_calibrated.npz
  ./dev python scripts/demo_clips.py render out/demo/rig1_uncalibrated.npz out/demo/rig1_calibrated.npz --out out/demo/calibration.mp4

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
calibration on.  The state and the force command at every control tick, the encoder readings and commands of the calibration and what
happened when are saved to --out; the file says whether every transition ended inside the 5 degree band.

With --no-calibration the rig does not calibrate: the controller is the one built for the drawing
(the library's motions and the tracker of `npend.control.evaluate.run_trials`), on the same rig, start and
random pushes.  A chain stops at the cart leaving the track; the file records when and why.

`render` draws one such file, or two together, as an MP4 or a GIF (by the extension of --out): the rig as a
schematic beside plots of each link's angle from upright, the cart's position and the force command.  Two files of which one is uncalibrated are drawn as a comparison, each with its own plots
and the failure marked.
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
    if args.no_calibration:
        if args.plant != "npend":
            raise SystemExit("--no-calibration is for --plant npend")
        plant = _Npend(cfg, p_i, hw_i, keys[args.rig])
        rest = plant.reset(chain[0])
        cal_ticks = round(IDENTIFY / dt)
        rec = ident.Record(np.repeat(rest[None], cal_ticks + 1, axis=0), np.zeros(cal_ticks), False)   # it hangs and waits
    elif args.plant == "npend":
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
    if args.no_calibration:
        p_d, offsets = p, None
        print(f"rig {args.rig} on {args.plant}: no calibration, the drawing's constants", flush=True)
    else:
        fit = ident.make_identify(cfg, p, hw, frac, IDENTIFY)(rec)
        p_d, offsets = fit.p, fit.offsets
        print(f"rig {args.rig} on {args.plant}: fitted, cost {fit.cost0:.3g} -> {fit.cost:.3g}", flush=True)

    off = np.concatenate([[0.0], np.zeros(N) if offsets is None else np.asarray(offsets)])
    y = plant.reset(chain[0])
    xs, us, events, ok_all, failure = [np.concatenate(plant.truth())], [], [], True, None
    hold_ticks = round(args.hold / dt)
    for leg, (a, b) in enumerate(zip(chain, chain[1:])):
        if args.no_calibration:
            ref, note = lib.reference(a, b), "library motion"
        else:
            ref, note = replan(model, lib, p_d, [a, b])
        if ref is None:
            raise SystemExit(f"{a}->{b} was not replanned: {note}")
        d = design(N, GRADE, ref, hw=hw, p=p_d, integral=not args.no_calibration, offsets=offsets)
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
            us.append(float(cmd))
            xs.append(np.concatenate(plant.truth()))
            if plant.failed:
                failure = failure or dict(tick=len(xs) - 1, why="the cart reached the end of the track")
                xs += [xs[-1]] * (ticks - 1 - t)               # the plant is frozen; the clip keeps its length
                us += [float("nan")] * (ticks - 1 - t)
                break
        q = xs[-1][:N + 1]
        err = float(np.degrees(np.abs((q[1:] - turns) - target).max()))
        ok = not plant.failed and err <= np.degrees(BAND)
        ok_all &= ok
        events.append(dict(kind="transition", start="".join(map(str, a)), target="".join(map(str, b)), tick=t0,
                           reference_ticks=K, end_tick=len(xs) - 1, end_error_deg=err, ok=bool(ok), replan=note))
        print(f"  {events[-1]['start']} -> {events[-1]['target']}: {'ok' if ok else 'FAILED'}, links {err:.2f} deg from the "
              f"target at the end of the hold, cart at {q[0]:+.3f} m", flush=True)
        if not ok:
            failure = failure or dict(tick=len(xs) - 1, why="the links are outside the 5 degree band at the end of the hold")
    x = np.asarray(xs)
    info = dict(plant=args.plant, level=args.level if args.plant == "mujoco" else None, effects=list(args.set),
                rig=args.rig, seed=SEED, grade=GRADE, chain=list(args.chain), hold_s=args.hold, ok=bool(ok_all),
                control_dt=dt, track_half=float(hw_i.track_half), lengths=[float(v) for v in p_i.l], events=events,
                identify_s=IDENTIFY, f_max=float(hw_i.f_max), calibrated=not args.no_calibration, failure=failure)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, x=x, u=np.asarray(us), calibration_y=np.asarray(rec.y), calibration_u=np.asarray(rec.u),
                        info=json.dumps(info))
    print(f"wrote {args.out}: {(len(x) - 1) * dt:.1f} s, {'every transition ended inside the band' if ok_all else 'A TRANSITION FAILED'}")


# ---- render --------------------------------------------------------------------------------------------------

INK, GREY, LIGHT, BAND, FAIL = "#111111", "#6b6b6b", "#c9c9c9", "#ececec", "#b3261e"
LINKS = ("#1f5fa8", "#c0392b", "#2e8b57")       # link 1 (on the cart), 2, 3: the same colours in the drawing and the plots
CUT_S = 0.6                                     # s of the cut between the calibration and the first transition
TRAIL_S = 0.45                                  # s of the tip's path that stays drawn
PLANT_NAMES = {"npend": "this repository's simulator", "mujoco": "MuJoCo (independent)"}
STYLES = ("-", (0, (4, 2)))                     # line styles of the first and second file in a plot


def _load(path: str) -> dict:
    """A run on the clip's clock: the calibration, a cut of CUT_S (no data), then the chain."""
    with np.load(path) as z:
        info = json.loads(str(z["info"]))
        x, u, cal, cal_u = z["x"], z["u"], z["calibration_y"], z["calibration_u"]
    n, dt = len(info["lengths"]), info["control_dt"]
    cal_q = np.concatenate([cal[:, :1], np.cumsum(cal[:, 1:], axis=1)], axis=1)   # readings: joint angles are relative
    t0 = info["identify_s"] + CUT_S
    gap = np.full((1, n + 1), np.nan)
    fail = info.get("failure")
    if fail is not None:                                      # after a failure the plant is frozen: nothing more to plot
        x, u = x.copy(), u.copy()
        x_plot = x.copy()
        x_plot[fail["tick"] + 1:] = np.nan
        u[fail["tick"]:] = np.nan
    else:
        x_plot = x
    return dict(fail_s=None if fail is None else t0 + fail["tick"] * dt, info=info, q=x[:, :n + 1], cal_q=cal_q, l=np.asarray(info["lengths"]),
                t=np.concatenate([np.arange(len(cal_q)) * dt, [info["identify_s"] + CUT_S / 2], t0 + np.arange(len(x)) * dt]),
                q_all=np.concatenate([cal_q, gap, x_plot[:, :n + 1]]),
                u_all=np.concatenate([cal_u, [cal_u[-1]], [np.nan], u, [u[-1]]]))


def _steps(info: dict) -> list:
    """The clip's steps as (label, start config or None, target config or None, start s, end s), on the clip's clock:
    the calibration with the cut, then the chain; a push splits the hold it falls in."""
    dt, t0 = info["control_dt"], info["identify_s"] + CUT_S
    steps = [("calibration", None, None, 0.0, t0)]
    pushes = [e for e in info["events"] if e["kind"] == "push"]
    for e in (e for e in info["events"] if e["kind"] == "transition"):
        a, b = e["start"], e["target"]
        start, end = t0 + e["tick"] * dt, t0 + e["end_tick"] * dt
        for pu in pushes:
            if e["tick"] < pu["tick"] <= e["end_tick"]:
                at = t0 + pu["tick"] * dt
                steps += [(f"{a} → {b}", a, b, start, at), ("push", b, b, at, end)]
                break
        else:
            steps.append((f"{a} → {b}", a, b, start, end))
    return steps


def _from_upright(theta):
    """Degrees between a link and straight up: 0 up, 180 hanging."""
    return np.degrees(np.abs((np.asarray(theta) + np.pi) % (2 * np.pi) - np.pi))


class _Rig:
    """One rig drawn as a schematic in an axes in metres."""

    def __init__(self, ax, l, track_half, k, style="-"):
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Rectangle
        self.ax, self.l = ax, l
        ax.plot([-track_half, track_half], [0, 0], color=INK, lw=1.0 * k, zorder=1)
        for s in (-1, 1):                                     # end stops, hatched like a fixed wall
            ax.plot([s * track_half] * 2, [-0.05, 0.05], color=INK, lw=1.4 * k, zorder=1)
            for h in np.linspace(-0.04, 0.05, 5):
                ax.plot([s * track_half, s * (track_half + 0.025)], [h, h - 0.025], color=INK, lw=0.7 * k, zorder=1)
        self.trail = LineCollection([], linewidths=1.0 * k, zorder=2)
        ax.add_collection(self.trail)
        self.cart = Rectangle((0, 0), 0.16, 0.08, fc="white", ec=INK, lw=1.4 * k, zorder=3)
        ax.add_patch(self.cart)
        # the links get narrower outward, so links folded back on each other all stay visible
        self.links = [ax.plot([], [], color=c, lw=(5.4, 3.6, 2.0)[i % 3] * k, solid_capstyle="round", zorder=4 + i)[0]
                      for i, c in zip(range(len(l)), LINKS)]
        (self.joints,) = ax.plot([], [], "o", color="white", mec=INK, mew=1.0 * k, ms=4.6 * k, zorder=9)
        self.arrow = ax.annotate("", xy=(0, 0), xytext=(0, 0), zorder=10,
                                 arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6 * k, mutation_scale=13 * k))
        self.arrow_text = ax.text(0, 0, "", ha="center", va="bottom", fontsize=10.5 * k, color=INK, zorder=10)

    def points(self, q):
        xs = np.concatenate([[q[0]], q[0] + np.cumsum(self.l * np.sin(q[1:]))])
        ys = np.concatenate([[0.0], np.cumsum(self.l * np.cos(q[1:]))])
        return xs, ys

    def draw(self, q, trail_q, alpha=1.0, push=None):
        xs, ys = self.points(q)
        self.cart.set_xy((xs[0] - 0.08, -0.04))
        self.cart.set_alpha(alpha)
        for i, ln in enumerate(self.links):
            ln.set_data(xs[i:i + 2], ys[i:i + 2])
            ln.set_alpha(alpha)
        self.joints.set_data(xs[:-1], ys[:-1])
        self.joints.set_alpha(alpha)
        if len(trail_q) > 1:
            tip = np.array([[p[-1] for p in self.points(r)] for r in trail_q])
            self.trail.set_segments(np.stack([tip[:-1], tip[1:]], axis=1))
            self.trail.set_colors([(0.42, 0.42, 0.42, a * alpha) for a in np.linspace(0.0, 0.8, len(tip) - 1)])
        else:
            self.trail.set_segments([])
        self.arrow.set_visible(push is not None)
        self.arrow_text.set_visible(push is not None)
        if push is not None:
            sign, text = push
            x_tip = xs[0] - sign * 0.095
            self.arrow.set_position((x_tip - sign * 0.2, 0.0))
            self.arrow.xy = (x_tip, 0.0)
            self.arrow_text.set_position((x_tip - sign * 0.14, 0.035))
            self.arrow_text.set_text(text)


def render(args):
    import subprocess

    import imageio_ffmpeg
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [_load(f) for f in args.files]
    if len(runs) > 2:
        raise SystemExit("render takes one file or two")
    if len(runs) == 2 and (runs[1]["info"]["chain"] != runs[0]["info"]["chain"] or len(runs[1]["q"]) != len(runs[0]["q"])):
        raise SystemExit("the two files are not of the same chain and timing")
    compare = len(runs) == 2 and not all(r["info"].get("calibrated", True) for r in runs)      # with and without the calibration
    # the steps and the push are read from the first run that was calibrated: a run that failed early never got its push
    info = next((r["info"] for r in runs if r["info"].get("calibrated", True)), runs[0]["info"])
    steps = _steps(info)
    dt, cal_s, half, f_max = info["control_dt"], info["identify_s"], info["track_half"], info["f_max"]
    n = len(info["lengths"])
    total = steps[-1][4]
    pushes = [e for e in info["events"] if e["kind"] == "push"]
    W = args.width - args.width % 2
    H = round(W * 9 / 16) - round(W * 9 / 16) % 2
    u = W / 1280.0                                  # every size below is for a 1280 x 720 frame
    dpi = 100 * u
    two = len(runs) == 2
    rc = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 12, "axes.linewidth": 0.8,
          "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
          "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.8, "ytick.major.width": 0.8,
          "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "axes.labelsize": 12}

    with matplotlib.rc_context(rc):
        fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi, facecolor="white")

        def box(x0, y0, w, h, **kw):                # an axes placed in pixels of the 1280 x 720 frame, y up
            return fig.add_axes([x0 / 1280, y0 / 720, w / 1280, h / 720], **kw)

        def rig_axes(x0, y0, w, h, span, k):
            ax = box(x0, y0, w, h)
            ax.set_ylim(-span / 2, span / 2)
            ax.set_xlim(-span / 2 * w / h, span / 2 * w / h)
            ax.set_aspect("equal")
            ax.axis("off")
            return _Rig(ax, runs[0]["l"], half, k)

        if not two:
            fig.text(40 / 1280, 672 / 720, "Triple pendulum on a cart: transitions between equilibria", fontsize=19)
            fig.text(40 / 1280, 646 / 720, "Simulation, not hardware. One rig; 2 s calibration, then every motion replanned for the fitted "
                     "model and tracked from encoder readings.", fontsize=12.5, color=GREY)
            rigs = [rig_axes(20, 70, 590, 550, 1.80, 1.35)]
            plots = [box(700, 452, 540, 150), box(700, 262, 540, 150), box(700, 72, 540, 150)]
            status = fig.text(315 / 1280, 44 / 720, "", fontsize=15, ha="center")
        elif compare:
            fig.text(40 / 1280, 676 / 720, f"The same rig with and without the {cal_s:g} s calibration", fontsize=19)
            fig.text(40 / 1280, 651 / 720, "Simulation, not hardware. Same rig, same start, same random pushes. Without the calibration the controller "
                     "is built for the drawing's constants.", fontsize=12.5, color=GREY)
            rigs = [rig_axes(20 + 620 * k, 318, 620, 286, 1.72, 0.85) for k in range(2)]
            for k, r in enumerate(runs):
                name = f"after {cal_s:g} s of calibration" if r["info"].get("calibrated", True) else "without calibration"
                fig.text((330 + 620 * k) / 1280, 616 / 720, f"({'ab'[k]}) {name}", fontsize=14, ha="center")
            groups = [([box(98 + 620 * k, y, 500, 70) for y in (214, 130, 46)], [r]) for k, r in enumerate(runs)]
            status = fig.text(0.5, 298 / 720, "", fontsize=14, ha="center")
        else:
            fig.text(40 / 1280, 676 / 720, "The same controller on two simulators", fontsize=19)
            fig.text(40 / 1280, 651 / 720, "Simulation, not hardware. Each side is calibrated and planned on its own simulator; no effects are added "
                     "on the MuJoCo side.", fontsize=12.5, color=GREY)
            rigs = [rig_axes(20 + 620 * k, 246, 620, 380, 1.72, 1.0) for k in range(2)]
            for k, r in enumerate(runs):
                fig.text((330 + 620 * k) / 1280, 616 / 720, f"({'ab'[k]}) {PLANT_NAMES[r['info']['plant']]}", fontsize=14, ha="center")
            plots = [box(92 + 405 * k, 58, 315, 138) for k in range(3)]
            status = fig.text(0.5, 236 / 720, "", fontsize=15, ha="center")

        if not compare:
            groups = [(plots, runs)]
        verdict = [fig.text((330 + 620 * k) / 1280, 596 / 720, "", fontsize=13, ha="center", color=FAIL) for k in range(len(runs))]

        # the plots: everything that does not move is drawn once
        bounds = [s[3] for s in steps[1:]]
        marks = []                                             # (time, artist) shown from that time on
        for g, (plots, _) in enumerate(groups):
          ax_a, ax_x, ax_u = plots
          for ax in plots:
              ax.set_xlim(0, total)
              ax.axvspan(cal_s, cal_s + CUT_S, color=BAND, lw=0)
              for b in bounds:
                  ax.axvline(b, color=LIGHT, lw=0.6, zorder=0)
              for pu in pushes:
                  ax.axvline(cal_s + CUT_S + pu["tick"] * dt, color=INK, lw=0.8, ls=(0, (1, 2)), zorder=1)
              ax.spines[["top", "right"]].set_visible(False)
          ax_a.set_ylim(-12, 192)
          ax_a.set_yticks([0, 90, 180])
          ax_a.set_ylabel("angle from upright (deg)")
          for i in range(n):                                     # each link's target, a step between up and hanging
              ts, vs = [], []
              for _, a, b, start, end in steps[1:]:
                  ts += [start, end]
                  vs += [0.0 if b[i] == "1" else 180.0] * 2
              ax_a.plot(ts, np.asarray(vs) + (i - 1) * 2.5, color=LINKS[i], lw=0.8, ls=(0, (1, 1.5)), alpha=0.75)
          ax_x.set_ylim(-half * 1.12, half * 1.12)
          ax_x.set_ylabel("cart position (m)")
          ax_u.set_ylim(-f_max * 1.12, f_max * 1.12)
          ax_u.set_ylabel("force command (N)")
          for ax, lim in ((ax_x, half), (ax_u, f_max)):
              ax.axhline(0, color=LIGHT, lw=0.6, zorder=0)
              for s in (-lim, lim):
                  ax.axhline(s, color=GREY, lw=0.8, ls=(0, (4, 3)))
          ax_x.text(total, half, "track end ", fontsize=9.5, color=GREY, ha="right", va="top")
          ax_u.text(total, f_max, "limit ", fontsize=9.5, color=GREY, ha="right", va="top")
          if compare:
              for ax in plots[:2]:
                  ax.tick_params(labelbottom=False)
              ax_u.set_xlabel("time (s)", labelpad=1)
              ax_a.set_ylabel("angle from\nupright (deg)", fontsize=10.5)
              ax_x.set_ylabel("cart\nposition (m)", fontsize=10.5)
              ax_u.set_ylabel("force\ncommand (N)", fontsize=10.5)
              ax_u.set_yticks([-200, 0, 200])
              for ax in plots:
                  ax.yaxis.set_label_coords(-0.095, 0.5)
                  if g:
                      ax.set_ylabel("")
              fail_s = groups[g][1][0]["fail_s"]
              if fail_s is not None:
                  marks += [(fail_s, ax.axvline(fail_s, color=FAIL, lw=1.1, zorder=3, visible=False)) for ax in plots]
                  marks.append((fail_s, ax_a.text(fail_s + 0.25, 96, "failed", color=FAIL, fontsize=11, va="center", visible=False)))
        plots = [ax for g in groups for ax in g[0]]
        if compare:
            for i in range(n):
                fig.text((1100 + 46 * i) / 1280, 294 / 720, rf"$\theta_{i + 1}$", color=LINKS[i], fontsize=12.5)
        if compare:
            pass
        elif not two:
            ax_a.tick_params(labelbottom=False)
            ax_x.tick_params(labelbottom=False)
            ax_u.set_xlabel("time (s)")
            top = ax_a.get_ylim()[1]
            for label, a, b, start, end in steps:
                ax_a.text((start + end) / 2 if a else cal_s / 2, top * 1.04, {"calibration": "calib."}.get(label, label.replace(" → ", "→")),
                          fontsize=9.5, ha="center", va="bottom", color=INK if a else GREY)
            for i in range(n):
                fig.text((1040 + 70 * i) / 1280, 428 / 720, rf"$\theta_{i + 1}$", color=LINKS[i], fontsize=13)
                fig.lines.append(plt.Line2D([(1016 + 70 * i) / 1280, (1036 + 70 * i) / 1280], [433 / 720] * 2, color=LINKS[i], lw=1.6,
                                            transform=fig.transFigure))
        else:
            for ax in plots:
                ax.set_xlabel("time (s)")
            for i in range(n):
                fig.text((120 + 62 * i) / 1280, 204 / 720, rf"$\theta_{i + 1}$", color=LINKS[i], fontsize=12.5)
            for k in range(2):
                x0 = 1010 + 110 * k
                fig.lines.append(plt.Line2D([x0 / 1280, (x0 + 34) / 1280], [210 / 720] * 2, color=INK, lw=1.3, ls=STYLES[k],
                                            transform=fig.transFigure))
                fig.text((x0 + 40) / 1280, 205 / 720, f"({'ab'[k]})", fontsize=12)
        if not compare:
            for ax in plots:
                ax.yaxis.set_label_coords(-0.115 if not two else -0.17, 0.5)

        traces = []                                            # (line, time, values) drawn up to the cursor
        for (ax_a, ax_x, ax_u), members in groups:
          for k, r in enumerate(members):
            lw = 1.3 if not two else 1.15
            for i in range(n):
                traces.append((ax_a.plot([], [], color=LINKS[i], lw=lw, ls=STYLES[k])[0], r["t"], _from_upright(r["q_all"][:, i + 1])))
            traces.append((ax_x.plot([], [], color=INK, lw=lw, ls=STYLES[k])[0], r["t"], r["q_all"][:, 0]))
            traces.append((ax_u.plot([], [], color=INK, lw=lw * 0.5, ls=STYLES[k])[0], r["t"][:len(r["u_all"])], r["u_all"]))
            if len(members) == 1 and r["fail_s"] is not None:
                traces[-1][0].set_clip_on(True)
        cursors = [ax.axvline(0, color=INK, lw=0.7, alpha=0.55) for ax in plots]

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
            label, a, b, start, end = steps[max(k for k, s in enumerate(steps) if s[3] <= t + 1e-9)]
            if a is None:
                what = ((f"(b) calibrates: its cart shakes for {cal_s:g} s; (a) waits" if compare else f"calibration: the cart shakes for {cal_s:g} s") if t < cal_s
                        else "cut: a real rig waits here for the links to settle")
            elif label == "push":
                pu = pushes[0]
                what = f"hold {b} after a push of {abs(pu['size']):g} N for {pu['seconds']:g} s"
            else:
                e = next(e for e in info["events"] if e["kind"] == "transition" and e["start"] == a and e["target"] == b
                         and cal_s + CUT_S + e["tick"] * dt <= t + 1e-9 <= cal_s + CUT_S + e["end_tick"] * dt + 2e-9)
                moving = t < cal_s + CUT_S + (e["tick"] + e["reference_ticks"]) * dt
                what = f"transition {label}" if moving else f"hold {b}"
            status.set_text(f"$t$ = {t:4.1f} s      {what}")
            push = None
            for pu in pushes:
                if -0.02 <= t - (cal_s + CUT_S + pu["tick"] * dt) < 0.7:
                    push = (np.sign(pu["size"]), f"{abs(pu['size']):g} N")
            for run, rig, note in zip(runs, rigs, verdict):
                q, alpha, chain = state(run, t)
                trail = [state(run, (f - j) / args.fps) for j in range(trail_n, -1, -1) if f - j >= 0]
                failed = run["fail_s"] is not None and t >= run["fail_s"]
                if failed:
                    note.set_text(f"failed at $t$ = {run['fail_s']:.1f} s: {run['info']['failure']['why']}")
                    rig.draw(q, [], 0.45, None)
                else:
                    note.set_text("")
                    rig.draw(q, [s[0] for s in trail if s[2] == chain], max(alpha, 0.0), push)
            for line, ts, vs in traces:
                m = int(np.searchsorted(ts, t, side="right"))
                line.set_data(ts[:m], vs[:m])
            for c in cursors:
                c.set_xdata([t, t])
            for at, artist in marks:
                artist.set_visible(t >= at)
            fig.canvas.draw()
            return np.asarray(fig.canvas.buffer_rgba())[..., :3]

        if frame(0).shape[:2] != (H, W):
            raise SystemExit(f"--width {args.width} does not give a whole frame; try a multiple of 160")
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
        pal = "split[a][b];[a]palettegen=max_colors=48:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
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
    s.add_argument("--no-calibration", action="store_true",
                   help="the controller as built for the drawing: no calibration, the library's motions, the tracker of "
                        "`npend.control.evaluate.run_trials` (no integral in the hold, no encoder offsets removed)")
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
