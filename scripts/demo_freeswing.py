"""Free-swing demo: start nearly upright, apply no force, render the fall to MP4."""

import argparse

import jax
import jax.numpy as jnp

import npend  # noqa: F401  (enables float64)
from npend.dynamics import equilibrium
from npend.env import ZERO_POLICY, rollout
from npend.params import nominal
from npend.realism import plant_init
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
    q0 = equilibrium((1,) * a.n).at[1:].add(0.01)
    s0 = plant_init(cfg, jnp.concatenate([q0, jnp.zeros(a.n + 1)]), jax.random.key(0))
    n_ticks = round(a.seconds / float(cfg.control_dt))
    tr = rollout(cfg, p, hw, s0, ZERO_POLICY, None, n_ticks)
    render_mp4(p, tr.x, out, float(cfg.control_dt), float(hw.track_half))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
