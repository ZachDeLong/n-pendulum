"""Score a trained tracking policy with the trials of `control.evaluate`: the same keys, hardware
draws, start, settle and hold windows and success rule as `run_reference_trials`, with the policy
(its mean action, no exploration noise) in place of a tracker.  The plant runs at the control
rate; the policy decides every `decim` ticks and its action is held in between, as in training.
"""

import jax
import jax.numpy as jnp
import numpy as np

from npend.control.evaluate import BAND, HOLD_S, SETTLE_S, TRIALS, TrialStats, trial_params
from npend.env import reset, rollout_reduce
from npend.params import uncertainty
from npend.planner.library import Reference
from npend.rl import ppo
from npend.rl.track_env import HIST, TrackEnv


def make_policy(env: TrackEnv, decim: int, params, norm: ppo.Norm, act=ppo.act_mean, draw=None):
    """(policy, pstate0) for `env.rollout`: policy(pstate, y, tick) -> (pstate, force command).
    `act(params, norm, obs)` is the algorithm's action without exploration noise (PPO's by default).
    `draw` = (p_i, hw_i), the trial's drawn hardware, is passed on only to an environment that is `privileged`."""
    if env.trial_policy is not None:
        return env.trial_policy(lambda obs: act(params, norm, obs), draw if env.privileged else None)
    _, _, hw = env.conditions
    n = hw.enc_offset.shape[0]

    def policy(ps, y, t):
        hist, acts, held = ps
        e = env.reading_error(y, t)
        hist_new = jnp.where(t == 0, jnp.tile(e, (HIST, 1)), jnp.concatenate([e[None], hist[:-1]]))
        a = jnp.clip(act(params, norm, env.observation(t, hist_new, acts)), -1.0, 1.0).astype(jnp.float64)
        decide = t % decim == 0
        hist = jnp.where(decide, hist_new, hist)
        held = jnp.where(decide, a, held)
        acts = jnp.where(decide, jnp.stack([a, acts[0]]), acts)
        return (hist, acts, held), env.command(t, held)

    return policy, (jnp.zeros((HIST, n + 1)), jnp.zeros(2), jnp.zeros(()))


def make_trials(env: TrackEnv, decim: int, ref: Reference, grade: str, realism: str = "full", act=ppo.act_mean):
    """fn(params, norm, trials=TRIALS, seed=0) -> TrialStats: runs of `ref` under the policy, scored as
    `control.evaluate.run_reference_trials` scores a tracker (compiled once per trial count).  `env` must
    have been made for `ref`, `grade` and `decim`."""
    cfg, p, hw = env.conditions
    n, dt, K = cfg.n, cfg.control_dt, len(ref.f)
    S, H = round(SETTLE_S / dt), round(HOLD_S / dt)
    frac = uncertainty(grade)
    target = jnp.asarray(ref.x[-1, 1:n + 1], jnp.float64)

    def one(params, norm, key, s0_i):
        p_i, hw_i = trial_params(realism, key, p, hw, frac)
        policy, ps0 = make_policy(env, decim, params, norm, act, (p_i, hw_i))

        def reduce(acc, t, s, ps, cmd):
            failed, hold, last_out, peak, fail_t, hold_cart = acc
            err = jnp.abs(s.x[1:n + 1] - target).max()
            in_hold = t >= K + S
            return (failed | s.failed,
                    jnp.where(in_hold, jnp.maximum(hold, err), hold),
                    jnp.where((t >= K) & (err > BAND), t, last_out),
                    jnp.maximum(peak, jnp.abs(s.x[0]) / hw_i.track_half),
                    jnp.where(s.failed & ~failed, t, fail_t),
                    jnp.where(in_hold, jnp.maximum(hold_cart, jnp.abs(s.x[0])), hold_cart))

        acc0 = (jnp.zeros((), bool), jnp.zeros(()), jnp.full((), -1, jnp.int32), jnp.zeros(()),
                jnp.full((), -1, jnp.int32), jnp.zeros(()))
        acc, s_end, _ = rollout_reduce(cfg, p_i, hw_i, s0_i, policy, ps0, K + S + H, acc0, reduce)
        return acc + (s_end.x[0], s_end.x[n + 1])

    batched = jax.jit(jax.vmap(one, in_axes=(None, None, 0, 0)))

    def run(params, norm: ppo.Norm, trials: int = TRIALS, seed: int = 0) -> TrialStats:
        keys = jax.random.split(jax.random.key(seed), trials)
        s0 = jax.vmap(lambda k: reset(cfg, k, tuple(ref.start)))(keys)
        out = batched(params, norm, keys, s0)
        failed, hold, last_out, peak, fail_t, hold_cart, end_cart, end_v = (np.asarray(a) for a in out)
        last_tick = K + S + H - 1
        settle = np.where(last_out < K, 0.0, (last_out - K + 1) * dt)
        settle = np.where(failed | (last_out == last_tick), np.inf, settle)
        return TrialStats(success=~failed & (hold <= BAND), failed=failed, hold_err=hold, settle_s=settle,
                          track_use=peak, fail_s=np.where(failed, (fail_t + 1) * dt, np.inf),
                          ref_s=np.full(failed.shape, K * dt), hold_cart=hold_cart, end_cart=end_cart,
                          end_cart_speed=end_v)

    return run


def run_policy_trials(env: TrackEnv, decim: int, ref: Reference, grade: str, params, norm: ppo.Norm,
                      trials: int = TRIALS, seed: int = 0, realism: str = "full", act=ppo.act_mean) -> TrialStats:
    """One call of `make_trials`' function (compiles each time: keep the function for repeated scoring)."""
    return make_trials(env, decim, ref, grade, realism, act)(params, norm, trials, seed)
