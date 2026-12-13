"""Recreate the paired swing-up in probe 17 without any saved fits or trial logs."""

import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import numpy as np

from npend.control import identify
from npend.control.evaluate import BAND, HOLD_S, SETTLE_S, _conditions, trial_params
from npend.control.tracker import design, init_state, make_policy
from npend.env import reset, rollout
from npend.params import uncertainty, variant_root
from npend.planner.library import load
from npend.planner.model import from_nominal
from npend.planner.rig import replan

N, GRADE, FRICTION = 3, "lab", 0.02
SEED, TRIALS, INDEX = 1, 120, 6
START, GOAL = (0, 0, 0), (1, 1, 1)
CAL_S, FPS = 2.0, 60


def main():
    cfg, nominal, hw = _conditions(N, GRADE, FRICTION, "full", 0.0)
    model = from_nominal(N, GRADE, joint_friction=FRICTION, last_tip_mass=0.0)
    library = load(N, GRADE, variant_root(FRICTION, 0.0), model=model)
    key = jax.random.split(jax.random.key(SEED), TRIALS)[INDEX]
    spread = uncertainty(GRADE)
    rig, hardware = trial_params("full", key, nominal, hw, spread)
    record = identify.calibration_run(cfg, nominal, rig, hardware, jax.random.fold_in(key, 1), CAL_S)
    if record.failed:
        raise RuntimeError("Calibration failed")
    fit = identify.make_identify(cfg, nominal, hw, spread, CAL_S)(record)
    planned, status = replan(model, library, fit.p, [START, GOAL])
    if planned is None:
        raise RuntimeError(status)

    # Both controllers see the same rig, starting at rest with the same disturbance key.
    initial = reset(cfg, key, START)
    dt = cfg.control_dt

    def simulate(params, ref):
        tracker = design(N, GRADE, ref, hw=hw, p=params)
        policy = make_policy(N, GRADE, tracker, hw=hw, p=params)
        hold_start = len(ref.f) + round(SETTLE_S / dt)
        steps = hold_start + round(HOLD_S / dt)
        trace = jax.jit(lambda state: rollout(
            cfg, rig, hardware, state, policy, init_state(tracker), steps
        )[0])(initial)
        x = np.asarray(trace.x)[:, :N + 1]
        failures = np.flatnonzero(trace.failed)
        # x[0] precedes the first tick. Score every tick before downsampling for display.
        stop = int(failures[0]) + 1 if failures.size else steps
        error = np.abs(x[hold_start + 1:, 1:] - ref.x[-1, 1:N + 1]).max()
        indices = np.rint(np.arange(int(stop * dt * FPS) + 1) / (FPS * dt)).astype(int)
        return dict(motionSeconds=len(ref.f) * dt, failedAt=stop * dt if failures.size else None,
                    success=bool(not failures.size and error <= BAND),
                    holdErrorDeg=None if failures.size else round(float(np.degrees(error)), 3),
                    frames=x[indices].round(5).tolist())

    result = dict(seed=SEED, trial=INDEX, fps=FPS, lengths=np.asarray(rig.l).round(6).tolist(),
                  halfTrack=float(hardware.track_half), settleSeconds=SETTLE_S, holdSeconds=HOLD_S,
                  nominal=simulate(nominal, library.reference(START, GOAL)),
                  calibrated=simulate(fit.p, planned))
    path = Path("out/swingup.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    for name in ("nominal", "calibrated"):
        print(name, {k: v for k, v in result[name].items() if k != "frames"})
    print(path)


if __name__ == "__main__":
    main()
