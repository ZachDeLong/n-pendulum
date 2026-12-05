"""Turn a state trajectory into an MP4: track with end stops, cart and links.

Importing this module changes no matplotlib state; `render_mp4` selects the Agg backend
when called.
"""

import os

import numpy as np

CART_W, CART_H = 0.16, 0.08


def _points(x_row: np.ndarray, l: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Joint positions (cart, then each link's far end), y up, theta = 0 straight up."""
    n = len(l)
    th = x_row[1:n + 1]
    xs = np.concatenate([[x_row[0]], x_row[0] + np.cumsum(l * np.sin(th))])
    ys = np.concatenate([[0.0], np.cumsum(l * np.cos(th))])
    return xs, ys


def render_mp4(p, x, path: str, control_dt: float, track_half: float,
               fps: int = 60, ghost=None) -> None:
    import imageio_ffmpeg
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation

    x = np.asarray(x, dtype=float)
    l = np.asarray(p.l, dtype=float)
    control_dt, track_half = float(control_dt), float(track_half)
    g = None if ghost is None else np.asarray(ghost, dtype=float)

    n_ticks = x.shape[0] - 1
    n_frames = int(np.floor(n_ticks * control_dt * fps + 1e-9)) + 1
    ticks = np.minimum(np.round(np.arange(n_frames) / fps / control_dt).astype(int), n_ticks)

    reach = float(l.sum()) + 0.15
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=100)
    ax.set_xlim(-track_half - 0.2, track_half + 0.2)
    ax.set_ylim(-reach, reach)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("height (m)")
    ax.plot([-track_half, track_half], [0, 0], color="0.4", lw=2, zorder=1)
    for s in (-track_half, track_half):
        ax.plot([s, s], [-0.06, 0.06], color="0.2", lw=4, zorder=1)

    def artists(color, alpha, z):
        cart = plt.Rectangle((0, 0), CART_W, CART_H, color=color, alpha=alpha, zorder=z)
        ax.add_patch(cart)
        (links,) = ax.plot([], [], "-o", color=color, alpha=alpha, lw=3, ms=5, zorder=z + 1)
        return cart, links

    def update_one(art, row):
        cart, links = art
        xs, ys = _points(row, l)
        cart.set_xy((xs[0] - CART_W / 2, -CART_H / 2))
        links.set_data(xs, ys)

    ghost_art = artists("tab:gray", 0.3, 2) if g is not None else None
    main_art = artists("tab:blue", 1.0, 4)
    title = ax.set_title("")

    def update(k):
        t = ticks[k]
        if ghost_art is not None:
            update_one(ghost_art, g[min(t, g.shape[0] - 1)])
        update_one(main_art, x[t])
        title.set_text(f"t = {k / fps:.2f} s")
        return ()

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    try:
        with matplotlib.rc_context({"animation.ffmpeg_path": imageio_ffmpeg.get_ffmpeg_exe()}):
            anim.save(path, writer=FFMpegWriter(fps=fps))
    finally:
        plt.close(fig)
