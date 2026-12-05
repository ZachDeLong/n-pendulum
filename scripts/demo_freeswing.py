"""Free-swing demo: start nearly upright, apply no force, render the fall to MP4."""

import argparse

import jax

import npend  # noqa: F401  (enables float64)
from npend.env import ZERO_POLICY, reset, rollout
from npend.params import nominal
from npend.render import render_mp4


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--grade", default="hobby")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--out", default=None, help="default: out/freeswing_n<n>.mp4")
    a = ap.parse_args()
    out = a.out or f"out/freeswing_n{a.n}.mp4"

    cfg, p, hw = nominal(a.n, a.grade)
    s0 = reset(cfg, jax.random.key(0), (1,) * a.n, angle_offset=0.01)
    n_ticks = round(a.seconds / float(cfg.control_dt))
    tr, _, _ = rollout(cfg, p, hw, s0, ZERO_POLICY, None, n_ticks)
    render_mp4(p, tr.x, out, float(cfg.control_dt), float(hw.track_half))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
